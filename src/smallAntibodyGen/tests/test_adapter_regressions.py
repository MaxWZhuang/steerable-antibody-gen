"""Adapter contracts on deterministic CPU fixtures. No pretrained weights or assay data."""
import copy
import hashlib
import math
import struct
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import numpy as np
import pytest
import torch
from torch import nn

from smallAntibodyGen.experiments import her2_nf_storage as storage
from smallAntibodyGen.experiments import her2_policy as pig
from smallAntibodyGen.experiments.her2_routes_conditions import ConditionSpec
from smallAntibodyGen.models import ablang2_policy as ab
from smallAntibodyGen.models import dplm_policy as dp


def test_hash_accepts_scalar_bf16_and_preserves_the_legacy_fp32_byte_contract():
    state = {"z": torch.tensor([1.5, -2.0]), "a": torch.tensor(0.5, dtype=torch.bfloat16)}
    expected = hashlib.sha256(b"a\0torch.bfloat16\0" + struct.pack("=H", 0x3F00)
                              + b"z" + struct.pack("=2f", 1.5, -2.0)).hexdigest()
    assert storage.state_dict_digest(state) == expected
    assert storage.state_dict_digest({"z": state["z"]}) == hashlib.sha256(
        b"z" + struct.pack("=2f", 1.5, -2.0)).hexdigest()
    assert storage.state_dict_digest({"a": state["a"]}) != storage.state_dict_digest(
        {"a": state["a"].view(torch.float16)})


def test_failed_replacement_preserves_previous_checkpoint(tmp_path, monkeypatch):
    class Policy:
        model = nn.Linear(2, 1).bfloat16()

    path = tmp_path / "checkpoint.pt"
    pig.save_checkpoint(path, Policy(), {"epoch": 1})
    original = path.read_bytes()

    def interrupted(_payload, target):
        target.write_bytes(b"partial file")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError, match="disk full"):
        pig.save_checkpoint(path, Policy(), {"epoch": 2})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("same", [False, True])
def test_simultaneous_immutable_checkpoint_writes_verify_the_winner(tmp_path, monkeypatch, same):
    from types import SimpleNamespace

    path = tmp_path / "immutable.pt"
    barrier = threading.Barrier(2)
    stage = storage.atomic_torch_save

    def simultaneous(*args, **kwargs):
        # Both writers must pass the initial absence check before either publishes.
        barrier.wait(timeout=10)
        return stage(*args, **kwargs)

    monkeypatch.setattr(storage, "atomic_torch_save", simultaneous)

    def write(value):
        policy = SimpleNamespace(model=nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            policy.model.weight.fill_(value)
        try:
            storage.save_checkpoint(path, policy, {"value": value})
        except ValueError as exc:
            assert "digest" in str(exc)
            return None
        return value

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(write, [1., 1. if same else 2.]))
    winner = torch.load(path, weights_only=True)
    assert outcomes.count(None) == (0 if same else 1)
    assert winner["state"]["weight"].item() == winner["value"]
    assert all(result is None or result == winner["value"] for result in outcomes)
    assert list(tmp_path.iterdir()) == [path]


def test_length_one_cached_logit_is_last_prefix_logit_and_preserves_mixed_modes():
    from test_her2_policy import build_policy
    base = build_policy()
    policy = pig.CorePolicy(base.model, base.prefix_ids, base.canonical_ids, core_length=1)
    policy.model.train()
    next(policy.model.children()).eval()
    modes = [m.training for m in policy.model.modules()]
    index = np.array([[1], [3]])
    predicted = policy.score(index)["sum_log_probability"]
    reference = policy.model(policy.prefix_ids).logits[0, -1, policy.canonical_ids].log_softmax(-1)
    np.testing.assert_allclose(predicted, reference.detach().numpy()[[1, 3]], atol=1e-6)
    assert [m.training for m in policy.model.modules()] == modes
    for score in (policy.score, policy.noncanonical_mass):
        with pytest.raises(ValueError, match="negative index"):
            score(np.array([[-1]]))
        assert [m.training for m in policy.model.modules()] == modes
    with pytest.raises(ValueError, match="Batch size"):
        policy.sample(2, seed=0, batch_size=0)


def test_unexpandable_cache_scores_and_samples_using_full_prefix_context(monkeypatch):
    from test_her2_policy import build_policy
    base = build_policy()
    policy = pig.CorePolicy(base.model, base.prefix_ids, base.canonical_ids, core_length=3)
    original = policy.model.forward
    index, logp = policy.sample(7, seed=19)
    full = policy.position_log_probs(index, cached=False).detach().sum(1).numpy()

    def legacy_cache(*args, **kwargs):
        outputs = original(*args, **kwargs)
        if kwargs.get("use_cache"):
            outputs.past_key_values = ()
        return outputs

    monkeypatch.setattr(policy.model, "forward", legacy_cache)
    draws, recorded = policy.sample(7, seed=19)
    np.testing.assert_array_equal(draws, index)
    np.testing.assert_allclose(recorded, logp, atol=2e-6)
    np.testing.assert_allclose(policy.score(draws)["sum_log_probability"], full, atol=2e-6)


class _TokenIdentity(nn.Module):
    """A transparent native-module boundary; each token's state is its integer id."""
    def __init__(self):
        super().__init__()
        self.AbRep = nn.Module()
        self.AbRep.encoder_blocks = nn.ModuleList([nn.Identity()])

    def forward(self, tokens):
        return self.AbRep.encoder_blocks[0](tokens.float().unsqueeze(-1))


def test_ablang_padding_and_hook_ownership_survive_parity_and_copy():
    model = ab.ConditionedAbLang2(ab.NativeAbLang2(_TokenIdentity(), {"hidden_embed_size": 1}, {}),
                                  ConditionSpec(assays=("example",)))
    tokens = torch.tensor([[2, 4, ab.ABLANG_PAD_ID]])
    indices = torch.zeros((1, 3), dtype=torch.long)
    with torch.no_grad():
        model.condition_family.weight.fill_(3.)
    assert model(tokens, condition_indices=indices).flatten().tolist() == [5, 7, 21]
    assert model.representation(tokens, condition_indices=indices).item() == 6
    assert model.representation(tokens, attention_mask=[[1, 0, 1]]).item() == 2
    assert model.native_parity(tokens, condition_indices=indices)["max_abs_difference"] == 3
    original_slots = set(vars(model._hooked_block))
    for _ in range(3):
        model.native_parity(tokens)
    assert set(vars(model._hooked_block)) == original_slots
    other_hook = model._hooked_block.register_forward_pre_hook(lambda _m, _a: None)
    clone = model.frozen_reference()
    assert len(clone._hooked_block._forward_pre_hooks) == 2
    assert clone(tokens, condition_indices=indices).flatten().tolist() == [5, 7, 21]
    clone.disable_conditioning()
    assert len(clone._hooked_block._forward_pre_hooks) == 1
    other_hook.remove()
    model.disable_conditioning()
    model.native_parity(tokens)
    assert model._handle is None
    assert copy.deepcopy(model)._handle is None


def test_native_import_preserves_external_ablang_and_rolls_back_failed_private_import(tmp_path, monkeypatch):
    directory = tmp_path / "ablang2" / "models" / "ablang2"
    directory.mkdir(parents=True)
    (directory / "__init__.py").write_text("raise RuntimeError('initializer executed')")
    (directory / "ablang.py").write_text("from .encoderblock import AbLang")
    (directory / "encoderblock.py").write_text("class AbLang: pass")
    private_before = {key for key in sys.modules if key.startswith("_smallantibodygen_ablang2_")}
    existing = ModuleType("ablang2")
    monkeypatch.setitem(sys.modules, "ablang2", existing)
    with pytest.raises(ModuleNotFoundError):
        ab.load_native_modules(tmp_path)
    assert {key for key in sys.modules if key.startswith("_smallantibodygen_ablang2_")} == private_before
    (directory / "tokenizers.py").write_text("VALUE = 91")
    found = ab.load_native_modules(tmp_path)
    assert found["modules"]["tokenizers"].VALUE == 91
    assert sys.modules["ablang2"] is existing
    for key in tuple(sys.modules):
        if key.startswith("_smallantibodygen_ablang2_") and key not in private_before:
            del sys.modules[key]


def test_all_mask_embedding_matches_the_zero_residue_embedding_and_backpropagates():
    from test_dplm_policy import tiny_config
    bare = dp.NativeDPLM.random_init(tiny_config(), seed=13, std=.2)
    wrapper = dp.ConditionedDPLM(bare)
    tokens = torch.tensor([[dp.DPLM_MASK_ID, dp.DPLM_MASK_ID, dp.DPLM_PAD_ID]])
    # A forward with two zero residue embeddings is the identity case before the encoder.
    reference = copy.deepcopy(bare.model)
    with torch.no_grad():
        reference.esm.embeddings.word_embeddings.weight[dp.DPLM_MASK_ID].zero_()
    reference.config = type(reference.config)(**{**vars(reference.config), "token_dropout": False})
    actual = wrapper.forward_native_ids(tokens)["last_hidden_state"]
    torch.testing.assert_close(actual, reference(tokens)["last_hidden_state"], atol=0, rtol=0)
    actual.square().mean().backward()
    gradient = bare.model.esm.embeddings.word_embeddings.weight.grad
    assert torch.isfinite(gradient).all()
    with pytest.raises(ValueError, match="disabled"):
        wrapper.logits_native_ids(tokens, condition_indices=[[0, 0, 0]])


def test_bf16_rotary_requires_actual_dtype_and_exact_analytical_rounding():
    from test_dplm_policy import tiny_config
    config = tiny_config()
    expected = dp.rotary_inv_freq(config.head_dim, config.rope_theta).bfloat16()
    keys = dp.legacy_inv_freq_keys(config)
    values, record = dp.validated_rotary_inv_freq(dict.fromkeys(keys, expected), config)
    assert torch.equal(values, expected.float()) and record["encoding"] == "bf16-rounded-analytical"
    with pytest.raises(ValueError, match="disagrees"):
        dp.validated_rotary_inv_freq(dict.fromkeys(keys, expected * 2), config)


def test_amp_linear_passes_stored_weight_to_the_kernel_and_computes_the_expected_product(monkeypatch):
    layer = dp.DPLMLinear(2, 1, bias=False, dtype=torch.float16)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[2., -3.]]))
    native_linear = dp.F.linear
    operands = []

    def inspect(input_, weight, bias=None):
        operands.append((weight.data_ptr(), weight.dtype))
        return native_linear(input_, weight, bias)

    monkeypatch.setattr(dp.F, "linear", inspect)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = layer(torch.tensor([[5., 4.]]))
    assert operands == [(layer.weight.data_ptr(), torch.float16)]
    assert result.dtype == torch.bfloat16 and result.item() == -2


def test_lora_merge_preserves_function_and_leaves_source_and_reference_base_untouched():
    from test_dplm_policy import make_model, LORA
    model = make_model(lora=LORA, storage_dtype=torch.float16).eval()
    with torch.no_grad():
        for layer in model.native.lora_modules().values():
            layer.lora_B.fill_(.02)
    reference = model.frozen_reference()
    tokens = torch.tensor([[dp.DPLM_CLS_ID, 4, 5, dp.DPLM_EOS_ID]])
    expected = model.logits_native_ids(tokens).detach().clone()
    merged = model.merge_lora()
    assert not merged.native.lora_modules()
    torch.testing.assert_close(merged.logits_native_ids(tokens), expected, atol=2e-5, rtol=2e-5)
    with torch.no_grad():
        merged.native.esm.embeddings.word_embeddings.weight.zero_()
    torch.testing.assert_close(reference.logits_native_ids(tokens), expected, atol=0, rtol=0)
    torch.testing.assert_close(model.logits_native_ids(tokens), expected, atol=0, rtol=0)


def test_inference_only_decoder_changes_leave_resume_strict():
    from test_dplm_policy import make_model
    state, meta = make_model().checkpoint_state()
    other = make_model(diffusion={"decode_steps": 3})
    with pytest.raises(ValueError, match="Diffusion"):
        other.load_checkpoint_state(state, meta)
    other.load_checkpoint_state(state, meta, for_inference=True)
    changed_training = make_model(diffusion={"weighting": "linear"})
    with pytest.raises(ValueError, match="Diffusion"):
        changed_training.load_checkpoint_state(state, meta, for_inference=True)


@pytest.mark.parametrize("confidence,temperature,expected_token,expected_probability", [
    ("upstream", 1., 5, 9/11), ("model", 1., 5, 1/3), ("model", .1, 4, 2/3),
])
def test_decoding_distinguishes_proposal_noise_from_clean_model_confidence(
        monkeypatch, confidence, temperature, expected_token, expected_probability):
    tokens = torch.tensor([[dp.DPLM_MASK_ID]])
    logits = torch.zeros((1, 1, dp.DPLM_VOCAB_SIZE))
    logits[..., 4] = math.log(2)
    noise = torch.zeros_like(logits)
    noise[..., 5] = math.log(9)
    monkeypatch.setattr(dp, "_gumbel", lambda *args: noise)
    observed = []
    real_step = dp._reparam_step

    def record(*args, **kwargs):
        observed.append(float(args[3].exp().item()))
        return real_step(*args, **kwargs)

    monkeypatch.setattr(dp, "_reparam_step", record)
    result = dp.iterative_reparam_decode(lambda _: logits, tokens, torch.zeros_like(tokens).bool(),
                                         steps=1, strategy="reparam-uncond-deterministic-linear",
                                         canonical_ids=torch.tensor([4, 5]), temperature=temperature,
                                         confidence=confidence)
    assert result.native_tokens.item() == expected_token
    assert observed == pytest.approx([expected_probability])
    assert result.document()["remasking_confidence"] == confidence
