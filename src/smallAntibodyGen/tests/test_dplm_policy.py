"""The native DPLM trunk, LoRA, conditions, diffusion and decoding -- on tiny REAL torch models.

Everything here runs on CPU in fp32 against a two-layer, 32-wide trunk with the released
state-dict key names. What that does and does not establish, stated so the file cannot be
read as more than it is:

* the trunk's arithmetic is cross-checked against the INSTALLED ``transformers`` ESM
  implementation on identical random weights and identical tensors (eval mode, no network).
  That is evidence about the semantics of the re-implementation. It is **not** a numerical
  claim about the pretrained checkpoints: no pretrained weights are used anywhere here;
* the strict loader is exercised against a synthetic checkpoint written in the released
  layout (legacy ``inv_freq`` keys, the unused contact head), not against the real file;
* the "low-level roundtrip" tests prove save/load semantics of the code, not the quality of
  any trained model.

No test in this file asserts on source text.
"""
from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_dplm_pins as pins_lib
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments import her2_support_paths as paths
from smallAntibodyGen.experiments.her2_routes_conditions import ConditionSpec
from smallAntibodyGen.models import dplm_policy as dplm

LEGACY = dplm.LEGACY_TOKEN_LAYOUT          # the layout of the public AbLang-id boundary: what these tests were written against

HEAVY = "ACDEFGHIKLMNPQRSTVWY"
LIGHT = "YWVTSRQPNMLKIHGFEDCA"
CANONICAL_NATIVE = set(dplm.DPLM_CANONICAL_IDS)


def tiny_config(**overrides):
    base = dict(hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                intermediate_size=64, max_position_embeddings=64, hidden_dropout_prob=0.0)
    base.update(overrides)
    return dplm.DPLMConfig(**base)


SPEC = ConditionSpec(assays=("a1", "a2"))


def make_model(*, lora=None, checkpointing=False, seed=1, std=0.3, diffusion=None,
               storage_dtype=torch.float32, config=None, token_layout=LEGACY):
    config = config or tiny_config()
    native = dplm.NativeDPLM.random_init(config, seed=seed, std=std, storage_dtype=storage_dtype)
    torch.manual_seed(seed)
    return dplm.ConditionedDPLM(native, SPEC, token_layout=token_layout, lora=lora, activation_checkpointing=checkpointing,
                                diffusion=diffusion)


def construct(heavy=HEAVY, light=LIGHT, sites=((serial.HEAVY, 3), (serial.HEAVY, 4),
                                               (serial.HEAVY, 5)), record="a"):
    return serial.Construct(heavy=heavy, light=light, sites=tuple(sites), source="synthetic",
                            record_id=record)


def public_batch(constructs=None, *, masked=None):
    """Public (AbLang-id) tokens and query slots for equal-length constructs."""
    constructs = constructs or [construct(record="a"), construct(record="b")]
    rows, slots = [], []
    for item in constructs:
        serialization = serial.ablang_serialization(item, masked_sites=masked or item.sites,
                                                    order=item.sites)
        rows.append(serialization.tokens)
        slots.append(serialization.query_slots)
    return torch.tensor(rows, dtype=torch.long), torch.tensor(slots, dtype=torch.long)


CONDITIONS = torch.tensor([[0, 0, 0], [1, 2, 1]], dtype=torch.long)


def randomise_tables(model, std=0.1, seed=5):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for table in model._tables():
            table.weight.copy_(torch.randn(table.weight.shape, generator=generator) * std)


# ---------------------------------------------------------------------------
# vocabulary, canonical table, boundary
# ---------------------------------------------------------------------------

def test_vocabulary_table_reproduces_the_pinned_vocab_bytes():
    """The 33-token table, joined as the released file is, has the hub's git blob id.

    ``6b946952...`` is the blob id the hub API lists for BOTH variants' ``vocab.txt`` and 93
    bytes is its size (61 characters + 32 newlines: LF-separated, no trailing newline).
    """
    text = "\n".join(dplm.DPLM_VOCAB)
    assert len(dplm.DPLM_VOCAB) == dplm.DPLM_VOCAB_SIZE == 33
    assert len(text.encode("ascii")) == 93
    assert dplm.parse_vocab(text) == dplm.DPLM_VOCAB
    import hashlib
    blob = hashlib.sha1(b"blob 93\0" + text.encode("ascii")).hexdigest()
    assert blob == "6b946952cc35537226f07fd70957ee2f848880d2"
    assert dplm.DPLM_VOCAB[dplm.DPLM_CLS_ID] == "<cls>"
    assert dplm.DPLM_VOCAB[dplm.DPLM_PAD_ID] == "<pad>"
    assert dplm.DPLM_VOCAB[dplm.DPLM_EOS_ID] == "<eos>"
    assert dplm.DPLM_VOCAB[dplm.DPLM_X_ID] == "X"
    assert dplm.DPLM_VOCAB[dplm.DPLM_MASK_ID] == "<mask>"


def test_the_explicit_canonical_table_is_the_vocabulary_in_canonical_order():
    from smallAntibodyGen.experiments.her2_data import CANONICAL
    assert len(dplm.DPLM_CANONICAL_IDS) == 20 == len(set(dplm.DPLM_CANONICAL_IDS))
    assert "".join(dplm.DPLM_VOCAB[i] for i in dplm.DPLM_CANONICAL_IDS) == CANONICAL
    # B U Z O . - X and the specials are never canonical
    for token in ("B", "U", "Z", "O", ".", "-", "X", "<mask>", "<pad>", "<cls>", "<eos>",
                  "<unk>", "<null_1>"):
        assert dplm.DPLM_VOCAB.index(token) not in CANONICAL_NATIVE


def test_the_boundary_translation_agrees_with_an_independent_native_construction():
    paired = construct()
    heavy_only = construct(light="", sites=((serial.HEAVY, 2),))
    for item in (paired, heavy_only):
        for masked in ((), item.sites):
            public = serial.ablang_token_ids(item, masked_sites=masked)
            native = dplm.dplm_token_ids(item, token_layout=LEGACY, masked_sites=masked)
            assert tuple(dplm.ablang_to_dplm(public).tolist()) == native


def test_paired_layout_and_positions_equal_the_public_positions():
    item = construct()
    tokens = dplm.dplm_token_ids(item, token_layout=LEGACY)
    h, l = len(item.heavy), len(item.light)
    assert tokens[0] == dplm.DPLM_CLS_ID
    assert tokens[1 + h:3 + h] == (dplm.DPLM_EOS_ID, dplm.DPLM_EOS_ID)
    assert tokens[3 + h] == dplm.DPLM_CLS_ID and tokens[-1] == dplm.DPLM_EOS_ID
    assert len(tokens) == h + l + 5
    solo = construct(light="", sites=((serial.HEAVY, 2),))
    tail = dplm.dplm_token_ids(solo, token_layout=LEGACY)
    assert tail[-2:] == (dplm.DPLM_EOS_ID, dplm.DPLM_EOS_ID) and len(tail) == len(solo.heavy) + 3
    for source in (item, solo, construct(sites=((serial.HEAVY, 0), (serial.LIGHT, 4)))):
        assert dplm.dplm_positions(source, token_layout=LEGACY) == serial.ablang_positions(source)
    serialization = dplm.dplm_serialization(item, token_layout=LEGACY, masked_sites=item.sites, order=item.sites)
    assert all(serialization.tokens[slot] == dplm.DPLM_MASK_ID
               for slot in serialization.query_slots)
    with pytest.raises(ValueError, match="masked"):
        dplm.dplm_serialization(item, token_layout=LEGACY, masked_sites=(), order=item.sites)


def test_a_padded_batch_translates_to_native_pad_never_to_mask():
    pad = serial.ABLANG_PAD_ID
    assert pad == 21 and dplm.DPLM_PAD_ID == 1 and dplm.DPLM_MASK_ID == 32
    public = torch.tensor([[0, 14, 15, 22, 25, pad, pad], [0, 14, 23, 22, 25, 0, 22]])
    native = dplm.ablang_to_dplm(public)
    assert native[0, -2:].tolist() == [dplm.DPLM_PAD_ID] * 2
    assert not bool((native[0] == dplm.DPLM_MASK_ID).any())
    assert native[1, 2].item() == dplm.DPLM_MASK_ID
    # AbLang M is public id 1; a native pad of 1 must not have been what padding became
    assert dplm.DPLM_RESIDUE_IDS["A"] != dplm.DPLM_PAD_ID


def test_ids_with_no_native_meaning_are_refused():
    with pytest.raises(ValueError, match="no native DPLM meaning"):
        dplm.ablang_to_dplm(torch.tensor([[0, serial.ABLANG_UNKNOWN_ID, 22]]))
    with pytest.raises(ValueError, match="must lie in"):
        dplm.ablang_to_dplm(torch.tensor([[0, 26, 22]]))
    with pytest.raises(ValueError, match="must lie in"):
        dplm.ablang_to_dplm(torch.tensor([[0, -1, 22]]))


def test_position_budget_is_validated_and_nothing_is_truncated():
    model = make_model(config=tiny_config(max_position_embeddings=16))
    long_row = torch.tensor([[0] + [14] * 20 + [22]])
    with pytest.raises(ValueError, match="exceeds the model's 16 positions"):
        model.canonical_log_probs(long_row, torch.tensor([[1]]))


# ---------------------------------------------------------------------------
# the trunk against the installed transformers ESM
# ---------------------------------------------------------------------------

def _hf_reference(config, *, std=0.3, seed=3):
    transformers = pytest.importorskip("transformers")
    hf_config = transformers.EsmConfig(
        vocab_size=33, hidden_size=config.hidden_size,
        num_hidden_layers=config.num_hidden_layers,
        num_attention_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size,
        max_position_embeddings=config.max_position_embeddings,
        position_embedding_type="rotary", token_dropout=True, mask_token_id=32,
        pad_token_id=1, emb_layer_norm_before=False, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, layer_norm_eps=config.layer_norm_eps)
    torch.manual_seed(seed)
    reference = transformers.EsmForMaskedLM(hf_config).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.normal_(0.0, std)
        reference.lm_head.decoder.weight.copy_(reference.esm.embeddings.word_embeddings.weight)
    return reference


def test_tiny_trunk_matches_the_installed_transformers_esm_in_eval_mode():
    """Same random weights, same tensors, eval mode, no network: logits agree.

    Covers pre-scaled queries before rotary, both LayerNorms, ESM's GELU, the token-dropout
    rescale (the batch contains ``<mask>`` and, in one row, padding) and the tied head.
    """
    config = tiny_config()
    reference = _hf_reference(config)
    state = {key: value.detach().clone() for key, value in reference.state_dict().items()}
    state["lm_head.decoder.weight"] = state["esm.embeddings.word_embeddings.weight"].clone()
    ours = dplm.DPLMEncoder(config).eval()
    mine = ours.state_dict()
    assert set(mine) <= set(state), sorted(set(mine) - set(state))
    ours.load_state_dict({key: state[key] for key in mine}, strict=True)
    ids = torch.tensor([[0, 5, 6, 32, 7, 2, 2, 0, 8, 32, 9, 2],
                        [0, 5, 32, 7, 2, 2, 0, 8, 9, 2, 1, 1]])
    plain = torch.tensor([[0, 5, 6, 10, 7, 2, 2, 0, 8, 11, 9, 2],
                          [0, 5, 12, 7, 2, 2, 0, 8, 9, 2, 1, 1]])
    for batch in (ids, plain):
        attention = batch.ne(1)
        with torch.no_grad():
            theirs = reference(input_ids=batch, attention_mask=attention.long()).logits
            got = ours(batch)["logits"]
        assert float(got.abs().max()) > 0.05, "logits too small for the comparison to mean anything"
        assert torch.allclose(got[attention], theirs[attention], atol=1e-4, rtol=1e-4), (
            float((got[attention] - theirs[attention]).abs().max()))


def test_padding_does_not_change_a_row_and_rotary_positions_are_per_row():
    model = make_model()
    row = torch.tensor([[0, 14, 15, 23, 22, 25, 0, 14, 22]])
    padded = torch.tensor([[0, 14, 15, 23, 22, 25, 0, 14, 22, 21, 21, 21]])
    slots = torch.tensor([[3]])
    with torch.no_grad():
        alone = model.canonical_log_probs(row, slots)
        together = model.canonical_log_probs(padded, slots)
    assert torch.allclose(alone, together, atol=1e-5)


def test_the_expected_inventory_is_the_constructed_models_state_dict():
    config = tiny_config()
    model = dplm.DPLMEncoder(config)
    shapes = dplm.expected_state_shapes(config)
    actual = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    assert actual == shapes
    assert model.lm_head.decoder.weight is model.esm.embeddings.word_embeddings.weight


# ---------------------------------------------------------------------------
# the strict inventory and the loader
# ---------------------------------------------------------------------------

def released_layout(config, *, std=0.3, seed=2):
    """A raw checkpoint in the released layout: learned keys + legacy buffers + contact head."""
    model = dplm.DPLMEncoder(config)
    torch.manual_seed(seed)
    model.initialize_weights(std)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    inv = dplm.rotary_inv_freq(config.head_dim, config.rope_theta)
    for key in dplm.legacy_inv_freq_keys(config):
        state[key] = inv.clone()
    for key, shape in dplm.contact_head_shapes(config).items():
        state[key] = torch.randn(shape)
    # the released HF checkpoints also keep an unused learned absolute-position table
    state[dplm.POSITION_EMBEDDINGS_KEY] = torch.randn(config.max_position_embeddings,
                                                      config.hidden_size)
    return model, state


def test_the_released_layout_splits_into_the_learned_keys_and_validated_drops():
    config = tiny_config()
    model, state = released_layout(config)
    clean, record = dplm.split_checkpoint_state(state, config)
    assert set(clean) == set(dplm.expected_state_shapes(config))
    assert dplm.POSITION_EMBEDDINGS_KEY not in clean
    assert record["dropped"]["position_embeddings"]["shape"] == [
        config.max_position_embeddings, config.hidden_size]
    assert record["tied_output_equals_embedding"] is True
    assert "legacy_inv_freq" not in record["dropped"]
    assert record["preserved"]["rotary_inv_freq"]["keys"] == config.num_hidden_layers
    assert record["preserved"]["rotary_inv_freq"]["encoding"] == "fp16-rounded-analytical" \
        or record["preserved"]["rotary_inv_freq"]["max_relative_error_vs_analytical"] < 1e-6
    assert set(record["dropped"]["contact_head"]["keys"]) == set(dplm.contact_head_shapes(config))


@pytest.mark.parametrize("damage, message", [
    ("missing", "missing 1 expected key"),
    ("unexpected", "outside the expected inventory"),
    ("prefix_unexpected", "outside the expected inventory"),
    ("wrong_shape", "has shape"),
    ("untied", "tied output projection differs"),
    ("bad_inv_freq", "disagrees with the analytical rotary frequencies"),
    ("bad_inv_freq_shape", "has shape"),
    ("bad_contact_shape", "has shape"),
    ("partial_contact", "contact head is partial"),
    ("bad_position_ids", "is not arange"),
    ("not_tensor", "flat mapping of tensors"),
    ("bad_position_embeddings_shape", "has shape"),
    ("near_miss_position_key", "outside the expected inventory"),
])
def test_the_strict_inventory_refuses(damage, message):
    config = tiny_config()
    _model, state = released_layout(config)
    if damage == "missing":
        del state["esm.encoder.layer.1.output.dense.bias"]
    elif damage == "unexpected":
        state["esm.encoder.layer.0.attention.self.surprise"] = torch.zeros(1)
    elif damage == "prefix_unexpected":
        state["esm.pooler.dense.weight"] = torch.zeros(32, 32)
    elif damage == "wrong_shape":
        state["esm.encoder.layer.0.intermediate.dense.weight"] = torch.zeros(65, 32)
    elif damage == "untied":
        state["lm_head.decoder.weight"] = state["lm_head.decoder.weight"] + 1.0
    elif damage == "bad_inv_freq":
        key = dplm.legacy_inv_freq_keys(config)[0]
        state[key] = state[key] * 1.01
    elif damage == "bad_inv_freq_shape":
        state[dplm.legacy_inv_freq_keys(config)[0]] = torch.ones(3)
    elif damage == "bad_contact_shape":
        state["esm.contact_head.regression.weight"] = torch.zeros(1, 3)
    elif damage == "partial_contact":
        del state["esm.contact_head.regression.bias"]
    elif damage == "bad_position_ids":
        state["esm.embeddings.position_ids"] = torch.arange(64).expand(1, -1) + 1
    elif damage == "not_tensor":
        state["esm.encoder.emb_layer_norm_after.bias"] = [0.0]
    elif damage == "bad_position_embeddings_shape":
        state[dplm.POSITION_EMBEDDINGS_KEY] = torch.zeros(3, config.hidden_size)
    elif damage == "near_miss_position_key":
        state["esm.embeddings.position_embeddings.bias"] = torch.zeros(config.hidden_size)
    with pytest.raises(ValueError, match=message):
        dplm.split_checkpoint_state(state, config)


def test_position_ids_that_equal_arange_are_accepted_then_dropped():
    config = tiny_config()
    _model, state = released_layout(config)
    state["esm.embeddings.position_ids"] = torch.arange(64).expand(1, -1).clone()
    clean, record = dplm.split_checkpoint_state(state, config)
    assert "esm.embeddings.position_ids" not in clean
    assert "position_ids" in record["dropped"]


def fp16_layout(config):
    """The released layout whose per-layer inv_freq are the fp16-rounded analytical values."""
    model, state = released_layout(config)
    rounded = dplm.rotary_inv_freq(config.head_dim, config.rope_theta).half().float()
    for key in dplm.legacy_inv_freq_keys(config):
        state[key] = rounded.clone()
    return model, state, rounded


def test_fp16_rounded_frequencies_are_validated_and_preserved_not_recomputed(tmp_path):
    config = tiny_config()
    source, state, rounded = fp16_layout(config)
    analytical = dplm.rotary_inv_freq(config.head_dim, config.rope_theta)
    assert not torch.equal(rounded, analytical), "the fixture must be a real quantization"
    _clean, record = dplm.split_checkpoint_state(state, config)
    assert record["preserved"]["rotary_inv_freq"]["encoding"] == "fp16-rounded-analytical"
    directory, pins = write_variant(tmp_path, config, state)
    native = dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm")
    assert torch.equal(native.model.rotary_inv_freq, rounded)
    assert "rotary_inv_freq" not in native.model.state_dict()
    assert native.model.rotary_inv_freq.dtype == torch.float32
    # survives a storage-dtype cast and a frozen-reference copy bit for bit
    assert torch.equal(copy.deepcopy(native.model).rotary_inv_freq, rounded)
    assert torch.equal(copy.deepcopy(native.model).to(torch.float16).rotary_inv_freq, rounded)
    long_ids = torch.tensor([[0] + [5, 6, 7, 8, 9, 10, 11, 12, 13, 14] * 5 + [2]])  # 52 tokens
    plain = dplm.DPLMEncoder(config).eval()
    plain.load_state_dict(source.state_dict(), strict=True)
    with torch.no_grad():
        saved_logits = native.model(long_ids)["logits"]
        analytic_logits = plain(long_ids)["logits"]
    assert float((saved_logits - analytic_logits).abs().max()) > 1e-6, "quantization is invisible"


def test_saved_quantized_frequencies_reach_the_forward_and_match_hf_with_the_same_values():
    config = tiny_config()
    reference = _hf_reference(config)
    rounded = dplm.rotary_inv_freq(config.head_dim, config.rope_theta).half().float()
    hf_buffers = [buffer for name, buffer in reference.named_buffers() if name.endswith("inv_freq")]
    if not hf_buffers:
        pytest.skip("the installed transformers ESM keeps no inv_freq buffer to overwrite")
    for buffer in hf_buffers:
        assert buffer.shape == rounded.shape
        buffer.copy_(rounded)
    state = {key: value.detach().clone() for key, value in reference.state_dict().items()}
    state["lm_head.decoder.weight"] = state["esm.embeddings.word_embeddings.weight"].clone()
    ours = dplm.DPLMEncoder(config).eval()
    ours.load_state_dict({key: state[key] for key in ours.state_dict()}, strict=True)
    ours.set_rotary_inv_freq(rounded)
    ids = torch.tensor([[0] + [5, 6, 32, 7, 8, 9, 10, 11, 12, 13] * 5 + [2]])
    attention = ids.ne(1)
    with torch.no_grad():
        theirs = reference(input_ids=ids, attention_mask=attention.long()).logits
        got = ours(ids)["logits"]
        analytic = dplm.DPLMEncoder(config).eval()
        analytic.load_state_dict(ours.state_dict(), strict=True)
        default = analytic(ids)["logits"]
    assert torch.allclose(got, theirs, atol=1e-4, rtol=1e-4)
    assert float((default - theirs).abs().max()) > float((got - theirs).abs().max())


@pytest.mark.parametrize("damage, message", [
    ("partial", "of 2 per-layer inv_freq buffers"),
    ("layers_disagree", "disagrees with the other layers"),
    ("bf16_rounded", "disagrees with the analytical rotary frequencies"),
])
def test_bad_or_partial_saved_frequencies_are_refused(damage, message):
    config = tiny_config()
    _source, state, rounded = fp16_layout(config)
    keys = dplm.legacy_inv_freq_keys(config)
    if damage == "partial":
        del state[keys[1]]
    elif damage == "layers_disagree":
        # a different valid encoding in one layer: analytical vs fp16-rounded
        state[keys[1]] = dplm.rotary_inv_freq(config.head_dim, config.rope_theta)
    elif damage == "bf16_rounded":
        analytical = dplm.rotary_inv_freq(config.head_dim, config.rope_theta)
        for key in keys:
            state[key] = analytical.to(torch.bfloat16).float()
    with pytest.raises(ValueError, match=message):
        dplm.split_checkpoint_state(state, config)


def config_document(config, **overrides):
    document = {
        "_name_or_path": "tiny", "architectures": ["EsmForDPLM"],
        "attention_probs_dropout_prob": 0.0, "classifier_dropout": None,
        "dplm_type": "dplm_esm", "emb_layer_norm_before": False, "esmfold_config": None,
        "hidden_act": "gelu", "hidden_dropout_prob": config.hidden_dropout_prob,
        "hidden_size": config.hidden_size, "initializer_range": 0.02,
        "intermediate_size": config.intermediate_size, "is_folding_model": False,
        "layer_norm_eps": config.layer_norm_eps, "mask_token_id": 32,
        "max_position_embeddings": config.max_position_embeddings, "model_type": "esm",
        "num_attention_heads": config.num_attention_heads,
        "num_hidden_layers": config.num_hidden_layers, "pad_token_id": 1,
        "position_embedding_type": "rotary", "token_dropout": True, "torch_dtype": "float32",
        "transformers_version": "4.39.2", "use_cache": True, "vocab_list": None,
        "vocab_size": 33}
    document.update(overrides)
    return document


def write_variant(root, config, state, *, vocab_tokens=None, document=None,
                  architecture_hidden=None, variant="tiny_dplm"):
    """Write config/vocab/weights under ``root/models/tiny`` and return matching pins."""
    directory = root / "models" / "tiny"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps(document or config_document(config)), encoding="utf-8")
    (directory / "vocab.txt").write_text("\n".join(vocab_tokens or dplm.DPLM_VOCAB),
                                         encoding="ascii")
    torch.save(state, directory / "pytorch_model.bin")
    files = {}
    for name in pins_lib.FILES:
        target = directory / name
        block = {"bytes": target.stat().st_size, "sha256": paths.sha256_file(target)}
        if name == "vocab.txt":
            block["git_blob_sha1"] = pins_lib.git_blob_sha1(target)
        files[name] = block
    architecture = {"hidden_size": architecture_hidden or config.hidden_size,
                    "num_hidden_layers": config.num_hidden_layers,
                    "num_attention_heads": config.num_attention_heads,
                    "intermediate_size": config.intermediate_size, "vocab_size": 33,
                    "max_position_embeddings": config.max_position_embeddings,
                    "layer_norm_eps": config.layer_norm_eps, "rope_theta": 10000.0}
    pins = {"schema": pins_lib.PINS_SCHEMA, "variants": {variant: {
        "repo": "local/tiny", "revision": "0" * 40, "logical_dir": "models/tiny",
        "files": files, "architecture": architecture}}}
    return directory, pins


def test_a_pinned_checkpoint_loads_strictly_and_reproduces_the_source_logits(tmp_path):
    config = tiny_config()
    source, state = released_layout(config)
    directory, pins = write_variant(tmp_path, config, state)
    native = dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm")
    assert native.load_record["strict"] and native.load_record["weights_only"]
    assert native.load_record["inventory"]["preserved"]["rotary_inv_freq"]["keys"] == 2
    assert native.identity["revision"] == "0" * 40
    assert native.identity["pins_sha256"] == pins_lib.pins_digest(pins)
    assert native.model.lm_head.decoder.weight is native.model.esm.embeddings.word_embeddings.weight
    assert not native.model.training
    ids = torch.tensor([[0, 5, 6, 32, 7, 2, 2, 0, 8, 9, 2]])
    with torch.no_grad():
        assert torch.equal(native.model(ids)["logits"], source.eval()(ids)["logits"])
    # nothing was left random: the loaded weights ARE the file's
    for key, value in native.model.state_dict().items():
        assert torch.equal(value, source.state_dict()[key])


def test_fp16_storage_computes_in_fp32_and_keeps_its_dtype(tmp_path):
    config = tiny_config()
    source, state = released_layout(config)
    directory, pins = write_variant(tmp_path, config, state)
    native = dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm",
                                   storage_dtype=torch.float16)
    assert {p.dtype for p in native.model.parameters()} == {torch.float16}
    rounded = dplm.DPLMEncoder(config)
    rounded.load_state_dict({k: v.half().float() for k, v in source.state_dict().items()})
    ids = torch.tensor([[0, 5, 6, 32, 7, 2, 2, 0, 8, 9, 2]])
    with torch.no_grad():
        got = native.model(ids)["logits"]
        assert got.dtype == torch.float32
        assert torch.allclose(got, rounded.eval()(ids)["logits"], atol=1e-5)


@pytest.mark.parametrize("damage", ["config_bytes", "weights_bytes", "missing_weights",
                                    "null_digest", "vocab_order", "config_disagrees_with_pins",
                                    "unexpected_key", "missing_key"])
def test_the_loader_fails_closed(tmp_path, damage):
    config = tiny_config()
    _source, state = released_layout(config)
    if damage == "unexpected_key":
        state["esm.mystery"] = torch.zeros(2)
    if damage == "missing_key":
        del state["lm_head.bias"]
    vocab = None
    if damage == "vocab_order":
        vocab = list(dplm.DPLM_VOCAB)
        vocab[4], vocab[5] = vocab[5], vocab[4]
    hidden = 48 if damage == "config_disagrees_with_pins" else None
    directory, pins = write_variant(tmp_path, config, state, vocab_tokens=vocab,
                                    architecture_hidden=hidden)
    entry = pins["variants"]["tiny_dplm"]
    if damage == "config_bytes":
        (directory / "config.json").write_text("{}", encoding="utf-8")
    elif damage == "weights_bytes":
        with (directory / "pytorch_model.bin").open("r+b") as stream:
            stream.seek(-8, 2)
            stream.write(b"\xff" * 8)
    elif damage == "missing_weights":
        (directory / "pytorch_model.bin").unlink()
    elif damage == "null_digest":
        entry["files"]["pytorch_model.bin"]["sha256"] = None
    with pytest.raises(ValueError):
        dplm.load_pinned_dplm(directory, pins=pins, variant="tiny_dplm")


def test_the_pins_file_refuses_a_placeholder_and_a_short_revision():
    pins = json.loads(json.dumps({"schema": pins_lib.PINS_SCHEMA, "variants": {"v": {
        "repo": "r", "revision": "0" * 40, "logical_dir": "models/v", "architecture": {},
        "files": {name: {"bytes": 10, "sha256": "0" * 64} for name in pins_lib.FILES}}}}))
    pins_lib.validate_pins(pins)
    broken = copy.deepcopy(pins)
    broken["variants"]["v"]["files"]["config.json"]["sha256"] = None
    with pytest.raises(ValueError, match="pins no digest"):
        pins_lib.validate_pins(broken)
    broken = copy.deepcopy(pins)
    broken["variants"]["v"]["revision"] = "abc"
    with pytest.raises(ValueError, match="full commit id"):
        pins_lib.validate_pins(broken)


# ---------------------------------------------------------------------------
# conditions
# ---------------------------------------------------------------------------

def test_zero_condition_tables_are_a_bit_identical_no_op():
    model = make_model()
    tokens, _ = public_batch()
    parity = model.native_parity(tokens)
    assert parity["tables_zero_initialised"] and parity["bit_identical"]
    assert parity["max_abs_difference"] == 0.0


def test_perturbed_condition_tables_move_the_logits_and_receive_gradients():
    model = make_model()
    tokens, slots = public_batch()
    with torch.no_grad():
        before = model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS).clone()
    randomise_tables(model)
    with torch.no_grad():
        after = model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)
    assert float((after - before).abs().max()) > 1e-4
    # a row's condition is per row: the two rows differ only in their conditions
    same = model.canonical_log_probs(tokens[:1].repeat(2, 1), slots[:1].repeat(2, 1),
                                     condition_indices=CONDITIONS)
    assert float((same[0] - same[1]).abs().max()) > 1e-5


def test_condition_gradients_are_nonzero_from_zero_initialisation():
    model = make_model()
    tokens, slots = public_batch()
    loss = -model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)[..., 0].sum()
    loss.backward()
    for name, table in (("family", model.condition_family), ("bin", model.condition_bin),
                        ("assay", model.condition_assay)):
        assert table.weight.grad is not None
        assert float(table.weight.grad.abs().sum()) > 0.0, f"the {name} table got no gradient"


def test_conditions_are_refused_when_disabled_and_a_bad_shape_is_refused():
    model = make_model()
    tokens, slots = public_batch()
    with pytest.raises(ValueError, match=r"\(B, 3\)"):
        model.canonical_log_probs(tokens, slots, condition_indices=torch.zeros(2, 2))
    model.use_conditions = False
    with pytest.raises(ValueError, match="conditioning is disabled"):
        model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)
    model.canonical_log_probs(tokens, slots)              # no conditions requested: fine


def test_representation_pools_real_tokens_only_and_checks_the_mask():
    model = make_model()
    row = torch.tensor([[0, 14, 15, 23, 22, 25, 0, 14, 22]])
    padded = torch.tensor([[0, 14, 15, 23, 22, 25, 0, 14, 22, 21, 21]])
    with torch.no_grad():
        one = model.representation(row)
        two = model.representation(padded, attention_mask=padded.ne(21))
    assert one.shape == (1, 32) and torch.allclose(one, two, atol=1e-5)
    with pytest.raises(ValueError, match="disagrees with the padding"):
        model.representation(padded, attention_mask=torch.ones_like(padded))


# ---------------------------------------------------------------------------
# LoRA
# ---------------------------------------------------------------------------

LORA = {"rank": 4, "alpha": 8, "dropout": 0.0}


def test_lora_wraps_the_six_exact_targets_of_every_layer_exactly_once():
    model = make_model(lora=LORA)
    layers = model.config.num_hidden_layers
    wrapped = set(model.native.lora_modules())
    expected = {f"esm.encoder.layer.{i}.{target}" for i in range(layers)
                for target in dplm.LORA_TARGETS}
    assert wrapped == expected and len(model.lora_names) == 6 * layers == len(expected)
    # nothing else carries an adapter: not the LM head, not a LayerNorm, not the embedding
    for name, module in model.native.named_modules():
        if isinstance(module, dplm.DPLMLinear) and name not in expected:
            assert module.lora_A is None, name
    with pytest.raises(ValueError, match="already carries"):
        model.native.get_submodule("esm.encoder.layer.0.attention.self.query").attach_lora(
            rank=4, alpha=8, dropout=0.0)


def test_lora_rank_is_configurable_and_counted():
    small = make_model(lora={"rank": 2, "alpha": 4, "dropout": 0.0}).parameter_report()
    large = make_model(lora={"rank": 8, "alpha": 16, "dropout": 0.0}).parameter_report()
    assert large["lora"] == 4 * small["lora"] and small["lora"] > 0
    assert small["lora_rank"] == 2 and large["lora_rank"] == 8
    assert small["trainable"] == small["lora"] + small["condition_tables"]
    assert small["frozen"] == small["base"]


def test_a_fresh_adapter_is_an_exact_no_op_and_a_trained_one_is_not():
    model = make_model(lora=LORA)
    tokens, slots = public_batch()
    parity = model.lora_noop_parity(tokens, condition_indices=CONDITIONS)
    assert parity["lora_B_all_zero"] and parity["max_abs_difference"] == 0.0
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.normal_(0.0, 0.2)
    moved = model.lora_noop_parity(tokens, condition_indices=CONDITIONS)
    assert moved["max_abs_difference"] > 1e-4 and not moved["meaningful"]


def test_lora_freezes_the_base_and_updates_only_adapters_and_conditions():
    model = make_model(lora=LORA)
    tokens, slots = public_batch()
    base_names = set(model.base_state_keys())
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable == set(model.adapter_state_keys())
    assert not (trainable & base_names)
    snapshot = {key: value.detach().clone() for key, value in model.state_dict().items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    model.train()
    for _ in range(3):
        optimizer.zero_grad()
        loss = -model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)[
            ..., 0].sum()
        loss.backward()
        optimizer.step()
    after = model.state_dict()
    for key in base_names:
        assert torch.equal(snapshot[key], after[key]), f"frozen base tensor {key} moved"
    moved_adapters = [k for k in model.adapter_state_keys() if "lora_B" in k
                      and not torch.equal(snapshot[k], after[k])]
    assert len(moved_adapters) == len(model.lora_names)
    assert not torch.equal(snapshot["condition_bin.weight"], after["condition_bin.weight"])


def test_fp16_base_with_fp32_adapters_trains_and_keeps_its_precision():
    model = make_model(lora=LORA, storage_dtype=torch.float16)
    policy = model.dtype_policy()
    assert policy["frozen_or_base_storage"] == ["torch.float16"]
    assert policy["trainable"] == ["torch.float32"] and policy["compute"] == "torch.float32"
    tokens, slots = public_batch()
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.normal_(0.0, 0.2)
    loss = -model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)[..., 0].sum()
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(g.dtype == torch.float32 and bool(torch.isfinite(g).all())
                         for g in grads)
    assert any(float(g.abs().sum()) > 0 for g in grads)
    assert model.dtype_policy() == policy
    model.to("cpu")
    assert model.dtype_policy() == policy, ".to(device) must not change any parameter dtype"


def test_activation_checkpointing_gives_the_same_gradients_as_the_plain_pass():
    plain = make_model(lora=LORA, checkpointing=False)
    checked = make_model(lora=LORA, checkpointing=True)
    randomise_tables(plain)
    with torch.no_grad():
        for module in plain.native.lora_modules().values():
            module.lora_B.normal_(0.0, 0.2)
    checked.load_state_dict(plain.state_dict())
    tokens, slots = public_batch()
    grads = []
    for model in (plain, checked):
        model.train()
        model.zero_grad(set_to_none=True)
        loss = -model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)[
            ..., 0].sum()
        loss.backward()
        grads.append({n: p.grad.detach().clone() for n, p in model.named_parameters()
                      if p.requires_grad})
    assert set(grads[0]) == set(grads[1]) and grads[0]
    for name in grads[0]:
        assert torch.allclose(grads[0][name], grads[1][name], atol=1e-6, rtol=1e-5), name
    a_grad = [g for n, g in grads[1].items() if "lora_A" in n]
    assert any(float(g.abs().sum()) > 0 for g in a_grad), "checkpointing lost the adapter gradient"


def _scoring_model(use_lora):
    lora = dict(LORA, dropout=0.1) if use_lora else None
    model = make_model(lora=lora, checkpointing=True,
                       config=tiny_config(hidden_dropout_prob=0.1))
    randomise_tables(model)
    if use_lora:
        with torch.no_grad():
            for module in model.native.lora_modules().values():
                module.lora_B.normal_(0.0, 0.1)
    return model.train()


def _repeated_scoring_loss(score, tokens, slots, indices, *, seed=321):
    """Three scorings of edited inputs, then one loss. ``score`` is the path under test."""
    torch.manual_seed(seed)
    terms = []
    for step in range(3):
        current = tokens.clone()
        current[:, 1] = 1 + step
        terms.append(score(current, slots, indices)[:, :, step].sum())
    return torch.stack(terms).log_softmax(0)[1].neg()


def _reference_score(model):
    """Oracle: the same scoring without the outer checkpoint (layer checkpoints retained)."""
    return lambda tokens, slots, indices: model._score_native(
        model._public(tokens), torch.as_tensor(slots, dtype=torch.long), indices)


def _trainable_grads(model):
    return {n: p.grad.detach().clone() for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None}


@pytest.mark.parametrize("use_lora", [False, True])
def test_whole_scoring_recompute_matches_the_uncheckpointed_reference(use_lora):
    model = _scoring_model(use_lora)
    tokens, slots = public_batch()
    runs = []
    for score in (_reference_score(model),
                  lambda t, s, c: model.canonical_log_probs(t, s, condition_indices=c)):
        model.zero_grad(set_to_none=True)
        loss = _repeated_scoring_loss(score, tokens, slots, CONDITIONS)
        loss.backward()
        runs.append((loss.detach(), _trainable_grads(model)))
    (ref_loss, ref_grads), (loss, grads) = runs
    assert torch.allclose(ref_loss, loss, atol=1e-6, rtol=1e-6)
    assert ref_grads.keys() == grads.keys()
    assert any(n.startswith("condition_") for n in grads), "table gradients were lost"
    assert any(float(g.abs().sum()) > 0 for n, g in grads.items() if n.startswith("condition_"))
    if use_lora:
        assert any("lora_B" in n and float(g.abs().sum()) > 0 for n, g in grads.items())
    for name in ref_grads:
        assert torch.allclose(ref_grads[name], grads[name], atol=2e-5, rtol=2e-5), name


@pytest.mark.parametrize("use_lora", [False, True])
def test_recompute_survives_caller_buffer_mutation_between_scoring_and_backward(use_lora):
    model = _scoring_model(use_lora)
    tokens, slots = public_batch()
    tokens_np, slots_np, indices_np = tokens.numpy().copy(), slots.numpy().copy(), \
        CONDITIONS.numpy().copy()
    model.zero_grad(set_to_none=True)
    torch.manual_seed(9)
    terms = []
    for step in range(3):
        current = tokens_np.copy()
        current[:, 1] = 1 + step
        terms.append(model.canonical_log_probs(
            current, slots_np, condition_indices=indices_np)[:, :, step].sum())
        current[:] = tokens_np[:, ::-1]          # the caller reuses its buffers afterwards
    loss = torch.stack(terms).log_softmax(0)[1].neg()
    slots_np[:] = slots_np[:, ::-1]
    indices_np[:] = indices_np[::-1]
    loss.backward()
    grads = _trainable_grads(model)

    model.zero_grad(set_to_none=True)
    torch.manual_seed(9)
    reference = _repeated_scoring_loss(
        _reference_score(model), tokens, slots, CONDITIONS, seed=9)
    reference.backward()
    expected = _trainable_grads(model)
    assert torch.allclose(loss.detach(), reference.detach(), atol=1e-6, rtol=1e-6)
    assert grads.keys() == expected.keys()
    for name in expected:
        assert torch.allclose(expected[name], grads[name], atol=2e-5, rtol=2e-5), name
    # the mutated buffers would have given a different answer, so the copy is what saved it
    assert not np.array_equal(slots_np, slots.numpy()) \
        or not np.array_equal(indices_np, CONDITIONS.numpy())


@pytest.mark.parametrize("use_lora", [False, True])
def test_whole_scoring_recompute_reduces_retained_non_parameter_storage(use_lora):
    model = _scoring_model(use_lora)
    tokens, slots = public_batch()
    parameters = {p.untyped_storage().data_ptr() for p in model.parameters()}
    retained = []
    for score in (_reference_score(model),
                  lambda t, s, c: model.canonical_log_probs(t, s, condition_indices=c)):
        seen = {}

        def pack(tensor):
            storage = tensor.untyped_storage()
            if storage.data_ptr() not in parameters:
                seen[storage.data_ptr()] = storage.nbytes()
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            loss = _repeated_scoring_loss(score, tokens, slots, CONDITIONS)
        loss.backward()
        retained.append(sum(seen.values()))
    before, after = retained
    assert after < before / 2, (before, after)


def test_eval_and_no_grad_scoring_do_not_use_the_recompute_boundary(monkeypatch):
    model = _scoring_model(False)
    tokens, slots = public_batch()

    def refuse(*args, **kwargs):
        raise AssertionError("the scoring checkpoint must apply only when training with grad")

    monkeypatch.setattr(dplm.torch.utils.checkpoint, "checkpoint", refuse)
    model.eval()
    with_grad = model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)
    with torch.no_grad():
        no_grad = model.canonical_log_probs(tokens, slots, condition_indices=CONDITIONS)
    assert torch.equal(with_grad, no_grad)
    model.train()
    with torch.no_grad():                       # training mode but no grad: still no boundary
        assert model.canonical_log_probs(
            tokens, slots, condition_indices=CONDITIONS).shape == with_grad.shape


# ---------------------------------------------------------------------------
# diffusion corruption
# ---------------------------------------------------------------------------

def test_q_sample_masks_at_the_declared_rate_and_never_touches_specials_or_immutable():
    rows, length, timesteps = 2000, 50, 500
    x0 = torch.full((rows, length), dplm.DPLM_RESIDUE_IDS["A"], dtype=torch.long)
    x0[:, 0] = dplm.DPLM_CLS_ID
    x0[:, 24] = dplm.DPLM_EOS_ID
    x0[:1000, 45:] = dplm.DPLM_PAD_ID
    immutable = torch.zeros(rows, length, dtype=torch.bool)
    immutable[:, 10:20] = True
    maskable = dplm.non_special_mask(x0, immutable=immutable)
    assert not bool(maskable[:, 0].any()) and not bool(maskable[:, 10:20].any())
    assert not bool(maskable[:1000, 45:].any())
    generator = torch.Generator().manual_seed(0)
    uniform = torch.rand(rows, length, generator=generator)
    t = torch.full((rows,), 100, dtype=torch.long)
    out = dplm.q_sample(x0, t, maskable, uniform, num_timesteps=timesteps)
    mask = out["mask_mask"]
    assert not bool((mask & ~maskable).any())
    assert bool((out["x_t"][mask] == dplm.DPLM_MASK_ID).all())
    assert bool(torch.equal(out["x_t"][~mask], x0[~mask]))
    fraction = float(mask[maskable].float().mean())
    assert fraction == pytest.approx(100 / 500, abs=0.01)
    everything = dplm.q_sample(x0, torch.full((rows,), timesteps), maskable, uniform,
                               num_timesteps=timesteps)
    assert bool((everything["mask_mask"] == maskable).all())


def test_diffusion_weights_match_the_upstream_definitions():
    t = torch.tensor([1, 250, 500])
    assert torch.equal(dplm.diffusion_weights(t, num_timesteps=500, weighting="constant"),
                       torch.ones(3))
    linear = dplm.diffusion_weights(t, num_timesteps=500, weighting="linear")
    assert linear.tolist() == pytest.approx([1.0, 251 / 500, 1 / 500])
    with pytest.raises(ValueError):
        dplm.diffusion_weights(t, num_timesteps=500, weighting="cosine")


def unmasked_public_rows():
    items = [construct(record="a"), construct(record="b", heavy=HEAVY[::-1])]
    return torch.tensor([serial.ablang_token_ids(item, masked_sites=()) for item in items])


def test_diffusion_loss_is_finite_reproducible_and_reaches_the_trunk():
    settings = {"num_timesteps": 4, "weighting": "constant", "decode_steps": 3}
    model = make_model(diffusion=settings)
    tokens = unmasked_public_rows()
    loss, diagnostics = model.diffusion_loss(tokens, rng=np.random.default_rng(7),
                                             condition_indices=CONDITIONS)
    again, _ = model.diffusion_loss(tokens, rng=np.random.default_rng(7),
                                    condition_indices=CONDITIONS)
    other, _ = model.diffusion_loss(tokens, rng=np.random.default_rng(8),
                                    condition_indices=CONDITIONS)
    assert torch.isfinite(loss) and float(loss) > 0
    assert float(loss) == float(again), "the same generator state must corrupt identically"
    assert float(loss) != float(other)
    assert diagnostics["active_targets"] > 0 and diagnostics["num_timesteps"] == 4
    loss.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
               for p in model.native.parameters())
    assert float(model.condition_bin.weight.grad.abs().sum()) > 0


@pytest.mark.parametrize("weighting,row_weights", [("constant", (1., 1.)), ("linear", (1., .5))])
def test_diffusion_objective_has_the_declared_population_weights_and_gradient(monkeypatch, weighting, row_weights):
    """Fix corruption draws and logits at the network boundary; verify the real objective.

    Rows have one versus two targets and different timestep weights. Huge
    noncanonical logits must never enter the 20-residue normalizer. The oracle
    uses specified true-residue probabilities, not the diffusion-loss helper.
    The companion test above exercises the real trunk/backpropagation path.
    """
    model = make_model(diffusion={"num_timesteps": 4, "weighting": weighting, "decode_steps": 3})
    tokens = unmasked_public_rows()
    batch, width = tokens.shape
    canonical_ids = [dplm.DPLM_VOCAB.index(aa) for aa in "ACDEFGHIKLMNPQRSTVWY"]
    values = torch.full((batch, width, len(dplm.DPLM_VOCAB)), 100., dtype=torch.float64)
    values[..., canonical_ids] = math.log(1 / 20)
    # Position zero is CLS; the first two actual residues are A,C or Y,W.
    targets = [(0, 1, "A", .5), (1, 1, "Y", .25), (1, 2, "W", .1)]
    for row, position, residue, probability in targets:
        values[row, position, canonical_ids] = math.log((1 - probability) / 19)
        values[row, position, dplm.DPLM_VOCAB.index(residue)] = math.log(probability)
    logits = values.requires_grad_()
    expected_native = torch.tensor([
        dplm.dplm_token_ids(construct(record="a"), token_layout=LEGACY),
        dplm.dplm_token_ids(construct(record="b", heavy=HEAVY[::-1]), token_layout=LEGACY),
    ])
    expected_corrupted = expected_native.clone()
    for row, position, _, _ in targets:
        expected_corrupted[row, position] = dplm.DPLM_MASK_ID

    class FixedDraws:
        def integers(self, low, high, size):
            assert (low, high, size) == (1, 5, 2)
            return np.array([1, 3])

        def random(self, shape):
            assert shape == (batch, width)
            draws = np.full(shape, .99)
            draws[:, 0] = 0.0  # Even a selected special token must stay immutable.
            draws[0, 1], draws[1, 1], draws[1, 2] = .1, .3, .7
            return draws

    def fixed_network(corrupted, *, condition_indices):
        torch.testing.assert_close(corrupted, expected_corrupted, rtol=0, atol=0)
        torch.testing.assert_close(condition_indices, CONDITIONS, rtol=0, atol=0)
        return logits

    monkeypatch.setattr(model, "logits_native_ids", fixed_network)
    loss, diagnostics = model.diffusion_loss(tokens, rng=FixedDraws(), condition_indices=CONDITIONS)
    expected_loss = -sum(row_weights[row] * math.log(p) for row, _, _, p in targets) / 3
    assert loss.item() == pytest.approx(expected_loss, rel=1e-6)
    assert diagnostics["active_targets"] == 3
    loss.backward()
    expected_gradient = torch.zeros_like(logits)
    for row, position, residue, p in targets:
        expected_gradient[row, position, canonical_ids] = row_weights[row] * (1 - p) / (19 * 3)
        expected_gradient[row, position, dplm.DPLM_VOCAB.index(residue)] = row_weights[row] * (p - 1) / 3
    torch.testing.assert_close(logits.grad, expected_gradient, rtol=1e-6, atol=1e-8)


def test_diffusion_loss_refuses_an_input_that_already_holds_mask():
    model = make_model()
    tokens, _ = public_batch()
    with pytest.raises(ValueError, match="already holds <mask>"):
        model.diffusion_loss(tokens, rng=np.random.default_rng(0))


# ---------------------------------------------------------------------------
# iterative reparameterized decoding
# ---------------------------------------------------------------------------

def test_decoding_is_canonical_only_with_an_immutable_scaffold_and_counts_its_forwards():
    model = make_model(diffusion={"num_timesteps": 8, "weighting": "constant",
                                  "decode_steps": 6})
    tokens, slots = public_batch()
    generator = torch.Generator().manual_seed(11)
    result = model.iterative_decode(tokens, slots, condition_indices=CONDITIONS,
                                    generator=generator, keep_history=True)
    native_in = dplm.ablang_to_dplm(tokens)
    rows = torch.arange(2)[:, None].expand_as(slots)
    scaffold = torch.ones_like(native_in, dtype=torch.bool)
    scaffold[rows, slots] = False
    assert torch.equal(result.native_tokens[scaffold], native_in[scaffold])
    decoded = result.native_tokens[rows, slots]
    assert set(decoded.flatten().tolist()) <= CANONICAL_NATIVE
    assert (result.canonical >= 0).all() and (result.canonical < 20).all()
    assert result.forward_calls == 6 == result.steps == len(result.history)
    for snapshot in result.history:
        assert torch.equal(snapshot[scaffold], native_in[scaffold])
        design = snapshot[~scaffold]
        assert set(design.tolist()) <= CANONICAL_NATIVE | {dplm.DPLM_MASK_ID}
    document = result.document()
    assert document["trajectory_logprob"] is None
    assert "normalized log probability" in document["trajectory_logprob_note"]
    again = model.iterative_decode(tokens, slots, condition_indices=CONDITIONS,
                                   generator=torch.Generator().manual_seed(11))
    assert torch.equal(again.native_tokens, result.native_tokens)


def test_decoding_restores_the_callers_train_mode_and_uses_no_dropout():
    model = make_model(config=tiny_config(hidden_dropout_prob=0.3))
    tokens, slots = public_batch()
    model.train()
    first = model.iterative_decode(tokens, slots, generator=torch.Generator().manual_seed(1),
                                   steps=3)
    assert model.training, "decoding must restore the caller's mode"
    second = model.iterative_decode(tokens, slots, generator=torch.Generator().manual_seed(1),
                                    steps=3)
    assert torch.equal(first.native_tokens, second.native_tokens)


def _mode_map(model):
    """Every module's own ``training`` flag, by name: the state a decode must leave unchanged."""
    return {name: module.training for name, module in model.named_modules()}


def _adapter_flags(model):
    return {name: module.lora_enabled for name, module in model.native.lora_modules().items()}


def _decode_once(model, tokens, slots, *, seed=1):
    return model.iterative_decode(tokens, slots, condition_indices=CONDITIONS,
                                  generator=torch.Generator().manual_seed(seed), steps=3)


@pytest.mark.parametrize("root_training", [True, False])
def test_decoding_restores_every_modules_own_mode_and_not_the_roots(root_training):
    """A mixed model (root and a child in opposite modes) must come back exactly as it was.

    ``self.train(root_flag)`` would write the root's flag into every descendant, so the child
    held in the other mode would silently change. The decode itself still runs with dropout off:
    the tokens equal those of a model that was in eval mode throughout.
    """
    config = tiny_config(hidden_dropout_prob=0.3)
    reference = make_model(lora=LORA, config=config)
    reference.eval()
    tokens, slots = public_batch()
    expected = _decode_once(reference, tokens, slots)

    model = make_model(lora=LORA, config=config)
    model.train(root_training)
    model.native.train(not root_training)
    before, adapters = _mode_map(model), _adapter_flags(model)
    assert before[""] is root_training and before["native"] is (not root_training)
    assert len(set(before.values())) == 2, "the fixture really is a mixed-mode model"
    result = _decode_once(model, tokens, slots)
    assert _mode_map(model) == before
    assert _adapter_flags(model) == adapters
    assert torch.equal(result.native_tokens, expected.native_tokens), (
        "the decode must run with dropout off whatever mode the caller left")


@pytest.mark.parametrize("root_training", [True, False])
def test_decoding_restores_every_modules_own_mode_when_the_decode_raises(root_training,
                                                                         monkeypatch):
    model = make_model(lora=LORA, config=tiny_config(hidden_dropout_prob=0.3))
    tokens, slots = public_batch()
    model.train(root_training)
    model.native.train(not root_training)
    before = _mode_map(model)
    inside = {}

    def boom(*args, **kwargs):
        inside.update(_mode_map(model))
        raise RuntimeError("the sampler failed")
    monkeypatch.setattr(dplm, "iterative_reparam_decode", boom)
    with pytest.raises(RuntimeError, match="the sampler failed"):
        _decode_once(model, tokens, slots)
    assert inside and not any(inside.values()), "the decode ran with every module in eval mode"
    assert _mode_map(model) == before


def test_decoding_restores_a_single_module_that_the_caller_left_in_a_different_mode():
    model = make_model(lora=LORA)
    tokens, slots = public_batch()
    model.eval()
    target = next(iter(model.native.lora_modules().values())).lora_dropout
    target.train()
    before = _mode_map(model)
    assert sum(before.values()) == 1
    _decode_once(model, tokens, slots)
    assert _mode_map(model) == before


def test_lora_disabled_restores_each_modules_own_flag_on_every_exit():
    model = make_model(lora=LORA)
    modules = model.native.lora_modules()
    names = sorted(modules)
    assert len(names) >= 2
    modules[names[0]].lora_enabled = False       # one adapter deliberately off before entry
    before = _adapter_flags(model)
    assert set(before.values()) == {True, False}

    def all_off():
        return not any(_adapter_flags(model).values())

    with model.lora_disabled():
        assert all_off()
    assert _adapter_flags(model) == before, "a normal exit must not re-enable the module that was off"

    with pytest.raises(RuntimeError, match="boom"):
        with model.lora_disabled():
            assert all_off()
            raise RuntimeError("boom")
    assert _adapter_flags(model) == before

    with model.lora_disabled():
        with model.lora_disabled():
            assert all_off()
        assert all_off(), "an inner exit must leave the outer context disabled"
    assert _adapter_flags(model) == before

    with model.lora_disabled():
        with pytest.raises(RuntimeError, match="inner"):
            with model.lora_disabled():
                raise RuntimeError("inner")
        assert all_off(), "an inner exception must leave the outer context disabled"
    assert _adapter_flags(model) == before


def test_a_nested_lora_disabled_keeps_the_logits_unadapted_until_the_outer_exit():
    model = make_model(lora=LORA)
    model.eval()
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.normal_(0.0, 0.2)
    tokens, _slots = public_batch()
    native = model._public(tokens)
    with torch.no_grad():
        adapted = model.logits_native_ids(native, condition_indices=CONDITIONS)
        with model.lora_disabled():
            base = model.logits_native_ids(native, condition_indices=CONDITIONS)
            with model.lora_disabled():
                pass
            after_inner = model.logits_native_ids(native, condition_indices=CONDITIONS)
        restored = model.logits_native_ids(native, condition_indices=CONDITIONS)
    assert not torch.equal(adapted, base), "the fixture's adapters must actually matter"
    assert torch.equal(base, after_inner)
    assert torch.equal(adapted, restored)


@pytest.mark.parametrize("strategy", ["reparam-uncond-deterministic-linear",
                                      "reparam-cond-deterministic-cosine",
                                      "reparam-uncond-stochastic1.0-linear",
                                      "reparam-cond-stochastic2.0-cosine"])
def test_hostile_logits_cannot_produce_a_non_canonical_token_or_move_the_scaffold(strategy):
    """Logits that overwhelmingly prefer X, B, U, Z, O, '.', '-', <unk>, <mask> and every special."""
    generator = torch.Generator().manual_seed(3)
    tokens = torch.tensor([[0, 5, 6, 32, 32, 32, 7, 2, 2, 0, 8, 9, 2],
                           [0, 5, 6, 32, 32, 32, 7, 2, 2, 0, 8, 9, 2]])
    immutable = torch.ones_like(tokens, dtype=torch.bool)
    immutable[:, 3:6] = False
    hostile = [0, 1, 2, 3, 24, 25, 26, 27, 28, 29, 30, 31, 32]

    def logits_fn(current):
        logits = torch.randn(current.shape[0], current.shape[1], 33, generator=generator)
        logits[..., hostile] += 60.0
        return logits
    result = dplm.iterative_reparam_decode(
        logits_fn, tokens, immutable, steps=5, strategy=strategy,
        generator=torch.Generator().manual_seed(9),
        canonical_ids=torch.tensor(dplm.DPLM_CANONICAL_IDS), keep_history=True)
    assert torch.equal(result.native_tokens[immutable], tokens[immutable])
    assert set(result.native_tokens[:, 3:6].flatten().tolist()) <= CANONICAL_NATIVE
    assert result.forward_calls == 5


def test_a_design_slot_that_is_not_mask_is_refused_and_bad_strategies_are_refused():
    model = make_model()
    tokens, slots = public_batch()
    revealed = tokens.clone()
    revealed[0, slots[0, 0]] = serial.ABLANG_RESIDUE_IDS["A"]
    with pytest.raises(ValueError, match="must hold <mask>"):
        model.iterative_decode(revealed, slots)
    with pytest.raises(ValueError, match="Unsupported decoding strategy"):
        dplm.iterative_reparam_decode(
            lambda t: torch.zeros(t.shape[0], t.shape[1], 33), dplm.ablang_to_dplm(tokens),
            torch.zeros_like(tokens, dtype=torch.bool), steps=2, strategy="argmax",
            canonical_ids=torch.tensor(dplm.DPLM_CANONICAL_IDS))
    with pytest.raises(ValueError):
        dplm.DiffusionSettings(decoding_strategy="reparam-uncond-deterministic-quadratic")


def test_decode_result_places_residues_at_the_declared_sites():
    model = make_model(diffusion={"num_timesteps": 8, "weighting": "constant",
                                  "decode_steps": 4})
    item = construct(sites=((serial.HEAVY, 3), (serial.HEAVY, 4), (serial.LIGHT, 2)))
    tokens, slots = public_batch([item, item])
    result = model.iterative_decode(tokens, slots, generator=torch.Generator().manual_seed(2))
    decoded = result.canonical.tolist()
    assert len(decoded[0]) == 3
    native = result.native_tokens
    for row in range(2):
        for column, slot in enumerate(slots[row].tolist()):
            assert dplm.NATIVE_TO_CANONICAL[int(native[row, slot])] == decoded[row][column]


# ---------------------------------------------------------------------------
# model checkpoint contracts
# ---------------------------------------------------------------------------


def test_an_adapter_checkpoint_is_refused_for_a_different_base_or_settings_or_keys():
    model = make_model(lora=LORA)
    state, meta = model.checkpoint_state()
    other_base = make_model(lora=LORA, seed=99)
    assert other_base.base_identity != model.base_identity
    with pytest.raises(ValueError, match="different base"):
        other_base.load_checkpoint_state(state, meta)
    other_rank = make_model(lora={"rank": 8, "alpha": 8, "dropout": 0.0})
    with pytest.raises(ValueError, match="LoRA settings differ"):
        other_rank.load_checkpoint_state(state, meta)
    target = make_model(lora=LORA)
    missing = dict(state)
    missing.pop(next(iter(missing)))
    with pytest.raises(ValueError, match="keys differ"):
        target.load_checkpoint_state(missing, meta)
    extra = dict(state, **{"native.esm.encoder.layer.0.attention.self.query.weight":
                           torch.zeros(32, 32)})
    with pytest.raises(ValueError, match="keys differ"):
        target.load_checkpoint_state(extra, meta)
    with pytest.raises(ValueError, match="different diffusion|Diffusion settings differ"):
        make_model(lora=LORA, diffusion={"num_timesteps": 7}).load_checkpoint_state(state, meta)
    # The writer now emits /2 (it records the condition vocabulary); /1 stays readable, see
    # test_adapter_regressions' legacy cases.
    with pytest.raises(ValueError, match="is 'dplm-adapter-only/2' and this model is"):
        make_model().load_checkpoint_state(state, meta)
    with pytest.raises(ValueError, match="no model_format"):
        target.load_checkpoint_state(state, None)
    with pytest.raises(ValueError, match="strictly"):
        target.load_checkpoint_state(state, meta, strict=False)


def test_full_finetune_checkpoint_round_trips_the_whole_state_strictly():
    model = make_model()
    randomise_tables(model)
    state, meta = model.checkpoint_state()
    assert meta["format"] == dplm.FORMAT_FULL and meta["lora"] is None
    assert set(state) == set(model.state_dict())
    fresh = make_model(seed=1)
    with torch.no_grad():
        for parameter in fresh.native.parameters():
            parameter.add_(1.0)
    fresh.load_checkpoint_state(state, meta)
    for key, value in model.state_dict().items():
        assert torch.equal(value, fresh.state_dict()[key]), key
    assert fresh.native.lm_head.decoder.weight is fresh.native.esm.embeddings.word_embeddings.weight
    broken = dict(state)
    broken.pop("condition_bin.weight")
    with pytest.raises(ValueError, match="keys differ"):
        fresh.load_checkpoint_state(broken, meta)


def test_full_checkpoint_with_conflicting_tied_copies_is_refused_before_any_mutation():
    model = make_model()
    state, meta = model.checkpoint_state()
    state = {key: value.clone() for key, value in state.items()}
    state["native.lm_head.decoder.weight"] += 1.0
    fresh = make_model(seed=1)
    before = {key: value.clone() for key, value in fresh.state_dict().items()}
    with pytest.raises(ValueError, match="tied output projection differs"):
        fresh.load_checkpoint_state(state, meta)
    for key, value in fresh.state_dict().items():
        assert torch.equal(value, before[key]), f"{key} moved during a refused load"
    wrong_shape = {key: value.clone() for key, value in model.checkpoint_state()[0].items()}
    wrong_shape["condition_bin.weight"] = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="has shape"):
        fresh.load_checkpoint_state(wrong_shape, meta)


def test_an_adapter_over_a_different_base_precision_is_refused():
    model = make_model(lora=LORA)
    state, meta = model.checkpoint_state()
    other = make_model(lora=LORA)
    other.base_identity = dict(other.base_identity, storage_dtype="torch.float16")
    with pytest.raises(ValueError, match="different base"):
        other.load_checkpoint_state(state, meta)


def test_frozen_reference_shares_lora_base_storage_but_not_adapters_or_parameters():
    model = make_model(lora=LORA)
    reference = model.frozen_reference()
    mine = dict(model.native.named_parameters())
    theirs = dict(reference.native.named_parameters())
    base_keys = [k for k, p in mine.items() if not p.requires_grad]
    assert base_keys
    for key in base_keys:
        assert theirs[key] is not mine[key], "the wrapper must be its own Parameter"
        assert theirs[key].data_ptr() == mine[key].data_ptr(), f"{key} storage was duplicated"
        assert not theirs[key].requires_grad
    for key, parameter in mine.items():
        if parameter.requires_grad:
            assert theirs[key].data_ptr() != parameter.data_ptr(), f"{key} adapter is shared"
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.add_(1.0)
        model.condition_bin.weight.add_(1.0)
    assert not torch.equal(reference.condition_bin.weight, model.condition_bin.weight)
    assert all(bool(torch.all(m.lora_B == 0)) for m in reference.native.lora_modules().values())


def test_full_tune_reference_has_independent_weights():
    model = make_model()
    reference = model.frozen_reference()
    with torch.no_grad():
        model.native.esm.embeddings.word_embeddings.weight.add_(1.0)
    assert not torch.equal(reference.native.esm.embeddings.word_embeddings.weight,
                           model.native.esm.embeddings.word_embeddings.weight)


def test_frozen_reference_is_independent_and_matches_under_nonzero_tables():
    model = make_model(lora=LORA)
    randomise_tables(model)
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.normal_(0.0, 0.2)
    reference = model.frozen_reference()
    tokens, _ = public_batch()
    parity = model.reference_parity(reference, tokens, condition_indices=CONDITIONS)
    assert parity["meaningful"] and parity["max_abs_difference"] == 0.0
    assert not any(p.requires_grad for p in reference.parameters())
    assert reference.native is not model.native
    with torch.no_grad():
        model.condition_bin.weight.add_(1.0)
    assert not torch.equal(reference.condition_bin.weight, model.condition_bin.weight)
    report = model.parameter_report()
    assert report["total"] == report["base"] + report["condition_tables"] + report["lora"]
    assert model.assert_device_consistency()["device"] == "cpu"


# ---------------------------------------------------------------------------
# FIX-02: the meaning of a named request survives a checkpoint reload.
# ---------------------------------------------------------------------------

from smallAntibodyGen.experiments.her2_routes_conditions import Condition  # noqa: E402

REQUEST_A = Condition(family="affinity", bin="high", assay="a1")
REQUEST_B = Condition(family="affinity", bin="high", assay="a2")


def conditioned(spec, *, lora=None, seed=1, token_layout=LEGACY):
    """A freshly constructed receiver (or source): same base weights, the given condition spec."""
    native = dplm.NativeDPLM.random_init(tiny_config(), seed=seed, std=0.3)
    torch.manual_seed(seed)
    return dplm.ConditionedDPLM(native, spec, token_layout=token_layout, lora=lora)


def request_vector(model, request):
    indices = torch.tensor([model.condition_spec.encode(request)])
    return model.condition_vector(indices).detach().clone()


def snapshot(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def assert_untouched(model, before):
    for key, value in model.state_dict().items():
        assert torch.equal(value, before[key]), f"{key} changed during a refused load"


def legacy_of(meta):
    """What a /1 writer produced: the same fields, no recorded vocabulary or dropout."""
    old = {key: value for key, value in meta.items() if key not in ("condition_vocabulary", "condition_dropout")}
    old["format"] = {dplm.FORMAT_FULL: dplm.FORMAT_FULL_V1,
                     dplm.FORMAT_ADAPTER: dplm.FORMAT_ADAPTER_V1}[meta["format"]]
    return old


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
def test_both_checkpoint_formats_reproduce_named_requests_in_an_independent_receiver(lora):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    a, b = request_vector(source, REQUEST_A), request_vector(source, REQUEST_B)
    assert a.abs().max() > 0 and not torch.equal(a, b), "the two requests must be distinguishable"
    state, meta = source.checkpoint_state()
    assert meta["format"] == (dplm.FORMAT_ADAPTER if lora else dplm.FORMAT_FULL)
    assert meta["condition_vocabulary"] == {
        "conditioned": True, "families": ["display", "affinity", "enrichment"],
        "bins": ["low", "mid", "high", "null"], "assays": ["a1", "a2", "null"]}
    # The receiver lists the same assays in a different input order. That canonicalises to the
    # same actual mapping, so it must still load (and then mean the same thing).
    receiver = conditioned(ConditionSpec(assays=("a2", "a1")), lora=lora)
    assert receiver.condition_spec.assay_order == source.condition_spec.assay_order
    assert torch.equal(request_vector(receiver, REQUEST_A), torch.zeros_like(a)), "fresh tables are zero"
    receiver.load_checkpoint_state(state, meta)
    assert torch.equal(request_vector(receiver, REQUEST_A), a)
    assert torch.equal(request_vector(receiver, REQUEST_B), b)
    # ...and the model's own output answers the request, not just the table lookup.
    tokens = torch.tensor([[2, 5, 6, 7, 3]])
    slots = torch.tensor([[1, 2]])
    indices = torch.tensor([source.condition_spec.encode(REQUEST_A)])
    assert torch.equal(source.canonical_log_probs(tokens, slots, condition_indices=indices),
                       receiver.canonical_log_probs(tokens, slots, condition_indices=indices))


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
@pytest.mark.parametrize("receiver_spec", [
    pytest.param(ConditionSpec(assays=("a1", "zz")), id="same-size-substitution"),
    pytest.param(ConditionSpec(assays=("a2", "a3")), id="assay-shifted-to-another-row"),
    pytest.param(ConditionSpec(assays=("a1", "a2"), families=("affinity", "display", "enrichment")),
                 id="changed-family-order"),
])
def test_a_vocabulary_that_would_remap_a_request_is_refused_before_the_receiver_changes(receiver_spec, lora):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    receiver = conditioned(receiver_spec, lora=lora)
    assert receiver.condition_spec.sizes == source.condition_spec.sizes or "families" in str(receiver_spec)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match="Condition vocabulary mismatch"):
        receiver.load_checkpoint_state(state, meta)
    assert_untouched(receiver, before)


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
def test_conditioned_and_unconditioned_models_cannot_exchange_checkpoints(lora):
    cond, bare = conditioned(SPEC, lora=lora), conditioned(None, lora=lora)
    randomise_tables(cond)
    assert bare.condition_vocabulary() == {"conditioned": False, "families": [], "bins": [], "assays": []}
    cond_state, cond_meta = cond.checkpoint_state()
    bare_state, bare_meta = bare.checkpoint_state()
    assert bare_meta["condition_vocabulary"]["conditioned"] is False
    for receiver, state, meta, phrase in [(bare, cond_state, cond_meta, "conditioned model and this one is unconditioned"),
                                          (conditioned(SPEC, lora=lora), bare_state, bare_meta,
                                           "unconditioned model and this one is conditioned")]:
        before = snapshot(receiver)
        with pytest.raises(ValueError, match=phrase):
            receiver.load_checkpoint_state(state, meta)
        assert_untouched(receiver, before)
    # An unconditioned model still round-trips through its own format.
    conditioned(None, lora=lora).load_checkpoint_state(bare_state, bare_meta)


def test_dropout_binds_an_exact_resume_but_inference_may_disable_it_without_changing_any_row():
    trained = ConditionSpec(assays=("a1", "a2"), bin_dropout=0.1, assay_dropout=0.25)
    source = conditioned(trained)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    assert meta["condition_dropout"] == {"bin_dropout": 0.1, "assay_dropout": 0.25}
    quiet = ConditionSpec(assays=("a1", "a2"), bin_dropout=0.0, assay_dropout=0.0)
    receiver = conditioned(quiet)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match="Condition-dropout settings differ"):
        receiver.load_checkpoint_state(state, meta)  # a resume must keep the training configuration
    assert_untouched(receiver, before)
    receiver.load_checkpoint_state(state, meta, for_inference=True)
    assert torch.equal(request_vector(receiver, REQUEST_A), request_vector(source, REQUEST_A))
    assert torch.equal(request_vector(receiver, REQUEST_B), request_vector(source, REQUEST_B))
    # Dropout never excuses a vocabulary change.
    wrong = conditioned(ConditionSpec(assays=("a1", "zz"), bin_dropout=0.0, assay_dropout=0.0))
    with pytest.raises(ValueError, match="Condition vocabulary mismatch"):
        wrong.load_checkpoint_state(state, meta, for_inference=True)


def _legacy_evidence(state, **overrides):
    """Mapping evidence written out independently of the model: literal lists, not read back from it."""
    evidence = {"schema": dplm.MAPPING_EVIDENCE_SCHEMA,
                "source": "frozen run manifest, condition_spec block",
                "checkpoint_state_sha256": dplm.state_tensors_digest(state),
                "condition_vocabulary": {"conditioned": True, "families": ["display", "affinity", "enrichment"],
                                         "bins": ["low", "mid", "high", "null"],
                                         "assays": ["a1", "a2", "null"]},
                "condition_dropout": {"bin_dropout": 0.1, "assay_dropout": 0.25}}
    return {**evidence, **overrides}


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
def test_a_legacy_conditioned_file_without_evidence_is_explicitly_unsupported(lora):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    old = legacy_of(meta)
    assert old["format"] in dplm.LEGACY_FORMATS  # the published identifier is still readable
    verdict = dplm.qualify_legacy_checkpoint(state, old)
    assert verdict["status"] == "unsupported_for_named_requests" and "no independently" in verdict["reason"]
    receiver = conditioned(SPEC, lora=lora)
    before = snapshot(receiver)
    with pytest.raises(dplm.LegacyConditionMappingUnsupported, match="UNSUPPORTED for named-request use"):
        receiver.load_checkpoint_state(state, old)
    assert_untouched(receiver, before)
    with pytest.raises(dplm.LegacyConditionMappingUnsupported):
        dplm.migrate_legacy_checkpoint(state, old, evidence=None)
    # Evidence that does not bind to THESE tensors, or that cannot size its own tables, is no evidence.
    other_state = {key: value + 1 if key.startswith("condition_") else value for key, value in state.items()}
    for bad, reason in [
        (_legacy_evidence(other_state), "not bound to this checkpoint"),
        (_legacy_evidence(state, source=""), "where the mapping was independently frozen"),
        (_legacy_evidence(state, schema="something/1"), "is not a"),
        (_legacy_evidence(state, condition_vocabulary={
            "conditioned": True, "families": ["display", "affinity", "enrichment"],
            "bins": ["low", "mid", "high", "null"], "assays": ["a1", "a2", "a3", "null"]}), "rows"),
        (_legacy_evidence(state, condition_vocabulary={
            "conditioned": True, "families": ["display", "affinity", "enrichment"],
            "bins": ["low", "mid", "high", "null"], "assays": ["a1", "null", "a2"]}), "must be the last"),
    ]:
        assert dplm.qualify_legacy_checkpoint(state, old, evidence=bad)["status"] == "unsupported_for_named_requests"
        with pytest.raises(dplm.LegacyConditionMappingUnsupported, match=reason):
            dplm.migrate_legacy_checkpoint(state, old, evidence=bad)


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
def test_a_legacy_file_with_bound_evidence_migrates_into_a_separate_record_and_reloads(lora):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    old = legacy_of(meta)
    old_copy = json.loads(json.dumps(old))
    evidence = _legacy_evidence(state)
    assert dplm.qualify_legacy_checkpoint(state, old, evidence=evidence)["status"] == "migratable"
    new_state, new_meta, record = dplm.migrate_legacy_checkpoint(state, old, evidence=evidence)
    assert old == old_copy, "the legacy document is read-only: migration builds a new one"
    assert new_meta["format"] == meta["format"]
    assert new_meta["migrated_from"]["format"] == old["format"]
    assert record["schema"] == dplm.MIGRATION_RECORD_SCHEMA and record["tensors_changed"] is False
    assert record["evidence"] == evidence
    assert record["old"]["state_sha256"] == record["new"]["state_sha256"] == dplm.state_tensors_digest(state)
    assert record["old"]["meta_sha256"] != record["new"]["meta_sha256"]
    assert record["old"]["format"] == old["format"] and record["new"]["format"] == new_meta["format"]
    json.dumps(record, allow_nan=False)  # a persistable, self-contained artifact
    receiver = conditioned(ConditionSpec(assays=("a2", "a1")), lora=lora)
    receiver.load_checkpoint_state(new_state, new_meta, for_inference=True, migration_record=record)
    assert torch.equal(request_vector(receiver, REQUEST_A), request_vector(source, REQUEST_A))
    assert torch.equal(request_vector(receiver, REQUEST_B), request_vector(source, REQUEST_B))
    # The migrated claim is then held to the receiver like any /2 file: a wrong vocabulary still fails.
    wrong = conditioned(ConditionSpec(assays=("a1", "zz")), lora=lora)
    with pytest.raises(ValueError, match="Condition vocabulary mismatch"):
        wrong.load_checkpoint_state(new_state, new_meta, for_inference=True, migration_record=record)


def test_a_legacy_unconditioned_file_with_empty_tables_is_qualified_separately():
    bare = conditioned(None)
    state, meta = bare.checkpoint_state()
    old = legacy_of(meta)
    assert dplm.qualify_legacy_checkpoint(state, old)["status"] == "unconditioned_empty_tables"
    receiver = conditioned(None)
    assert receiver.load_checkpoint_state(state, old)["legacy"] == "unconditioned_empty_tables"
    # The same legacy file cannot be loaded into a conditioned model, which has rows to misread.
    target = conditioned(SPEC)
    before = snapshot(target)
    with pytest.raises(ValueError):
        target.load_checkpoint_state(state, old)
    assert_untouched(target, before)


# ---------------------------------------------------------------------------
# FIX-07 (decoding): exact-count remasking under ties, with the upstream behaviour kept and labelled.
# ---------------------------------------------------------------------------

CANON = torch.tensor(dplm.DPLM_CANONICAL_IDS)
RES = dplm.DPLM_CANONICAL_IDS[0]


def _row(sites, *, pads=0, specials=True):
    """``[CLS] r*sites [EOS] [PAD]*pads`` as native ids (no specials when ``specials`` is False)."""
    body = [RES] * sites
    row = ([dplm.DPLM_CLS_ID, *body, dplm.DPLM_EOS_ID] if specials else body) + [dplm.DPLM_PAD_ID] * pads
    return row


def _positions(mask):
    return mask.nonzero().flatten().tolist()


def _uniform_logits(tokens):
    return torch.zeros(*tokens.shape, dplm.DPLM_VOCAB_SIZE)


def _decode(rows, *, steps, strategy="reparam-uncond-deterministic-linear", confidence="model", seed=0,
            immutable=None, history=True, generator=None):
    tokens = torch.tensor(rows)
    immutable = torch.zeros_like(tokens, dtype=torch.bool) if immutable is None else immutable
    generator = generator or torch.Generator().manual_seed(seed)
    return dplm.iterative_reparam_decode(_uniform_logits, tokens, immutable, steps=steps, strategy=strategy,
                                         generator=generator, canonical_ids=CANON, keep_history=history,
                                         confidence=confidence)


def test_four_tied_sites_over_four_linear_steps_leave_3_2_1_and_0_masked():
    result = _decode([_row(4)], steps=4)
    masked = [(snapshot[0] == dplm.DPLM_MASK_ID) for snapshot in result.history]
    assert [int(m.sum()) for m in masked] == [3, 2, 1, 0]
    # Documented tie rule: among equal scores the LOWER position is re-masked first (positions 1..4 are the sites).
    assert [_positions(m) for m in masked] == [[1, 2, 3], [1, 2], [1], []]
    assert result.selection == dplm.SELECTION_EXACT == "exact_count_stable_rank_v1"
    assert "lower position is re-masked first" in result.document()["remasking_tie_rule"]
    assert bool((result.native_tokens[0, 1:5] != dplm.DPLM_MASK_ID).all())            # nothing is left masked
    assert result.native_tokens[0, 0] == dplm.DPLM_CLS_ID and result.native_tokens[0, 5] == dplm.DPLM_EOS_ID


def test_the_upstream_threshold_rule_and_a_less_or_equal_rule_both_get_ties_wrong():
    tied = torch.zeros(1, 6)
    k = torch.tensor([[3]])
    # Upstream compatibility mode, preserved: strictly below the k-th smallest, so a tie selects NOTHING.
    assert dplm.topk_masking(tied, k).sum().item() == 0
    # The tempting fix, `<=`, selects every tied site however small k is, including k = 0.
    ordered = tied.sort(-1)[0]
    assert (tied <= ordered.gather(-1, k)).sum().item() == 6
    assert (tied <= ordered.gather(-1, torch.tensor([[0]]))).sum().item() == 6
    # The exact-count selection selects exactly k, at k = 0 none, at the maximum all.
    for count in range(7):
        assert dplm.topk_masking_exact(tied, torch.tensor([[count]])).sum().item() == count


def test_exact_count_zero_maximum_heterogeneous_rows_pads_and_immutable_sites():
    scores = torch.tensor([[0.3, 0.1, 0.9, 0.5, 0.1, 0.2, 0.7, 0.4],
                           [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
                           [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]])
    eligible = torch.tensor([[False, True, True, True, True, True, False, False],     # CLS, 5 sites, EOS, PAD
                             [False, True, True, True, False, False, False, False],   # CLS, 3 sites, EOS, PADs
                             [False, True, False, True, True, False, True, False]])   # immutable scaffold inside
    available = eligible.sum(1)
    assert available.tolist() == [5, 3, 4]
    for counts in ([0, 0, 0], [5, 3, 4], [2, 3, 1], [1, 0, 4]):
        selected = dplm.topk_masking_exact(scores, torch.tensor(counts)[:, None], eligible=eligible)
        assert selected.sum(1).tolist() == counts                                     # exactly the scheduled number
        assert not bool((selected & ~eligible).any())                                 # pads/specials/immutable never
    # Row 0 with k=2: the two lowest ELIGIBLE scores are 0.1 (position 1) and 0.1 (position 4); position 1 wins the
    # tie, and position 0 (0.3, a special) is never considered although a larger raw sort would not reach it.
    picked = dplm.topk_masking_exact(scores, torch.tensor([[2], [0], [0]]), eligible=eligible)[0]
    assert _positions(picked) == [1, 4]
    # An all-tied row picks the lowest positions first, whatever the pads hold.
    tied = dplm.topk_masking_exact(scores, torch.tensor([[0], [2], [0]]), eligible=eligible)[1]
    assert _positions(tied) == [1, 2]
    with pytest.raises(ValueError, match="outside"):
        dplm.topk_masking_exact(scores, torch.tensor([[6], [0], [0]]), eligible=eligible)   # more than row 0 has
    with pytest.raises(ValueError, match="outside"):
        dplm.topk_masking_exact(scores, torch.tensor([[-1], [0], [0]]), eligible=eligible)
    nan = scores.clone(); nan[0, 2] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        dplm.topk_masking_exact(nan, torch.tensor([[1], [0], [0]]), eligible=eligible)


def test_distinct_scores_give_the_upstream_mask_for_every_count_the_upstream_helper_can_reach():
    generator = torch.Generator().manual_seed(7)
    scores = torch.rand(5, 9, generator=generator)
    for sites in (3, 5, 8):                                                           # fewer eligible sites than columns
        eligible = torch.zeros(5, 9, dtype=torch.bool)
        eligible[:, 1:1 + sites] = True
        padded = scores.masked_fill(~eligible, 1000.0)                                 # what _reparam_step feeds upstream
        for k in range(0, sites + 1):
            cutoff = torch.full((5, 1), k)
            assert torch.equal(dplm.topk_masking(padded, cutoff), dplm.topk_masking_exact(scores, cutoff, eligible=eligible))


def test_the_direct_helper_and_the_first_decoding_step_have_different_reachable_counts():
    n = 4
    tied = torch.zeros(1, n)                                      # all four columns eligible, nothing special
    # The direct helper may be asked for every count 0..n. The upstream form cannot be asked for n here: its
    # gather index equals the row width.
    for k in range(n + 1):
        assert dplm.topk_masking_exact(tied, torch.tensor([[k]])).sum().item() == k
    with pytest.raises((IndexError, RuntimeError)):                # torch reports the out-of-range gather as RuntimeError
        dplm.topk_masking(tied, torch.tensor([[n]]))
    # An ordinary decode never asks for n: step t of T asks for floor(n (T - t) / T), at most n - 1 at t = 1.
    for steps in (2, 4, 8):
        asked = [n * (steps - t) // steps for t in range(1, steps + 1)]
        assert max(asked) == n - (1 if steps >= n else (n + steps - 1) // steps) or max(asked) < n
        assert asked[-1] == 0 and all(a < n for a in asked)


def test_the_schedule_is_computed_in_integers_where_float32_floors_one_site_short():
    # The scheduled count is floor(n (T - t) / T). The upstream form multiplies a float32 count tensor by
    # the float rate, and in float32 that product lands just below an integer for 51 of the 106,200
    # (n, T, t) combinations with n, T <= 60. The first: n = 22, T = 22, t = 9, where the exact count is 13.
    n, steps, step = 22, 22, 9
    rate = 1.0 - step / steps
    assert int((torch.tensor([[float(n)]], dtype=torch.float32) * rate).long()) == 12      # one site short
    assert n * (steps - step) // steps == 13
    result = _decode([_row(n)], steps=steps)
    counts = [int((snapshot[0] == dplm.DPLM_MASK_ID).sum()) for snapshot in result.history]
    assert counts == [n * (steps - t) // steps for t in range(1, steps + 1)]
    assert counts[step - 1] == 13 and counts[-1] == 0
    # The reference mode is untouched: it keeps its float schedule (and its ties), and says so.
    upstream = _decode([_row(n)], steps=steps, confidence="upstream")
    assert upstream.selection == dplm.SELECTION_UPSTREAM and upstream.document()["remasking_selection"] == "upstream_threshold"
    assert "strictly-below-cutoff" in upstream.document()["remasking_tie_rule"]


def test_complete_decode_keeps_the_scaffold_and_pads_and_consumes_the_same_randomness_in_both_modes():
    rows = [_row(5, pads=2), _row(3, pads=4), _row(7)]
    width = max(len(r) for r in rows)
    rows = [r + [dplm.DPLM_PAD_ID] * (width - len(r)) for r in rows]
    tokens = torch.tensor(rows)
    immutable = torch.zeros_like(tokens, dtype=torch.bool)
    immutable[0, 2] = immutable[2, 3] = True                                          # fixed residues inside the window
    for strategy in ("reparam-uncond-deterministic-linear", "reparam-cond-stochastic1.0-linear",
                     "reparam-uncond-stochastic0.5-cosine"):
        states, results = {}, {}
        for confidence in ("upstream", "model"):
            generator = torch.Generator().manual_seed(1234)
            results[confidence] = dplm.iterative_reparam_decode(
                _uniform_logits, tokens, immutable, steps=5, strategy=strategy, generator=generator,
                canonical_ids=CANON, confidence=confidence)
            states[confidence] = generator.get_state()
            out = results[confidence].native_tokens
            assert torch.equal(out[~results[confidence].design], tokens[~results[confidence].design])  # scaffold, pads, specials
            assert bool((out[results[confidence].design] != dplm.DPLM_MASK_ID).all())                   # complete decode
        # The two modes draw the same noise (the Gumbel draws do not depend on which sites are selected),
        # so the generator is left in the same state; only the SELECTION differs.
        assert torch.equal(states["upstream"], states["model"]), strategy
        again = dplm.iterative_reparam_decode(_uniform_logits, tokens, immutable, steps=5, strategy=strategy,
                                              generator=torch.Generator().manual_seed(1234), canonical_ids=CANON,
                                              confidence="model")
        assert torch.equal(again.native_tokens, results["model"].native_tokens)         # deterministic given the seed
        assert results["upstream"].forward_calls == results["model"].forward_calls == 5


def test_an_eligible_positive_infinity_is_refused_and_a_large_tie_still_picks_the_lowest_positions():
    scores = torch.zeros(1, 6)
    eligible = torch.tensor([[False, True, True, True, True, False]])
    scores[0, 3] = float("inf")                       # would tie with the ineligible +inf sentinel
    with pytest.raises(ValueError, match=r"\+inf"):
        dplm.topk_masking_exact(scores, torch.tensor([[2]]), eligible=eligible)
    scores[0, 3] = float("-inf")                      # an impossible token is a legitimate, lowest-ranked score
    assert _positions(dplm.topk_masking_exact(scores, torch.tensor([[2]]), eligible=eligible)[0]) == [1, 3]
    # Two thousand tied sites, half selected: the first thousand positions, on every backend.
    wide = torch.zeros(1, 2000)
    chosen = dplm.topk_masking_exact(wide, torch.tensor([[1000]]))
    assert _positions(chosen[0]) == list(range(1000))


# ---------------------------------------------------------------------------
# FIX-07 (export): a merged adapter is saved and reloaded faithfully, or refused before loading.
# ---------------------------------------------------------------------------

TOKENS = torch.tensor([[2, 5, 6, 7, 3]])
SLOTS = torch.tensor([[1, 2]])


def adapted_fp16_model(seed=3):
    """An fp16 pretrained base carrying a LoRA adapter whose effect is measurably nonzero."""
    model = make_model(lora=LORA, storage_dtype=torch.float16, seed=seed)
    randomise_tables(model)
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.normal_(0, 0.3, generator=torch.Generator().manual_seed(seed))
    return model


def log_probs(model, request=None):
    indices = None if request is None else torch.tensor([model.condition_spec.encode(request)])
    return model.canonical_log_probs(TOKENS, SLOTS, condition_indices=indices)


def test_a_merged_adapter_is_exported_with_its_own_provenance_and_reloads_faithfully(tmp_path):
    model = adapted_fp16_model()
    with model.lora_disabled():
        plain = log_probs(model, REQUEST_A)
    active = log_probs(model, REQUEST_A)
    assert float((active - plain).abs().max()) > 0.1                       # the adapter really matters
    source_digest_before = dplm.state_tensors_digest(model.state_dict())
    adapter_state, _ = model.checkpoint_state()
    independent_adapter_digest = dplm.state_tensors_digest(adapter_state)   # what a separate record would hold

    merged = model.merge_lora()
    assert dplm.state_tensors_digest(model.state_dict()) == source_digest_before   # the source is not touched
    assert model.is_lora and all(m.lora_enabled for m in model.native.lora_modules().values())
    assert merged.native.lm_head.decoder.weight is merged.native.esm.embeddings.word_embeddings.weight  # still tied
    # The merged fp32 model agrees with the active fp16-base wrapper to a declared tolerance (fp16 base weights
    # are widened exactly, so only fp32 reassociation of W + BA versus W x + BA x remains).
    assert float((log_probs(merged, REQUEST_A) - active).abs().max()) < 1e-4
    assert float((log_probs(merged, REQUEST_A) - plain).abs().max()) > 0.1

    state, meta = merged.checkpoint_state()
    # The pretrained identity is NOT rewritten to describe the artifact; the artifact has its own block.
    assert meta["base_identity"] == model.base_identity and meta["base_identity"]["storage_dtype"] == "torch.float16"
    export = meta["export"]
    assert export["merge_status"] == "merged" and export["export_dtype"] == "torch.float32"
    assert export["tensor_dtypes"] == ["torch.float32"]
    assert export["source_adapter"]["lora"] == model.lora_settings.document()
    assert export["source_adapter"]["adapter_state_sha256"] == independent_adapter_digest
    assert export["state_sha256"] == dplm.state_tensors_digest(state)
    assert meta["format"] == dplm.FORMAT_FULL and meta["lora"] is None
    path = tmp_path / "merged.pt"
    torch.save({"state": state, "meta": meta}, path)                          # a real round trip, not a deep copy
    saved = torch.load(path, map_location="cpu", weights_only=True)

    # A fresh receiver from the same pretrained base rests in fp16, so loading would round every merged tensor.
    fresh = make_model(storage_dtype=torch.float16, seed=3)
    before = snapshot(fresh)
    with pytest.raises(ValueError, match="silently downcast"):
        fresh.load_checkpoint_state(saved["state"], saved["meta"])
    assert_untouched(fresh, before)                                           # refused BEFORE loading
    fresh.adopt_export_dtype(saved["meta"])                                    # allocated from the metadata alone
    result = fresh.load_checkpoint_state(saved["state"], saved["meta"], expected_source_sha256=independent_adapter_digest,
                                         expected_state_sha256=dplm.state_tensors_digest(state))
    assert result["format"] == dplm.FORMAT_FULL
    for key, value in merged.state_dict().items():                            # exact restored contents
        assert torch.equal(fresh.state_dict()[key], value), key
    assert fresh.native.lm_head.decoder.weight is fresh.native.esm.embeddings.word_embeddings.weight
    for request in (REQUEST_A, REQUEST_B):                                      # named requests keep their meaning
        assert torch.equal(request_vector(fresh, request), request_vector(merged, request))
        assert torch.equal(log_probs(fresh, request), log_probs(merged, request))          # identical settings: identical logits
    assert float((log_probs(fresh, REQUEST_A) - active).abs().max()) < 1e-4


def test_a_claimed_source_and_a_tampered_export_are_checked_against_independent_digests(tmp_path):
    model = adapted_fp16_model()
    adapter_state, _ = model.checkpoint_state()
    independent = dplm.state_tensors_digest(adapter_state)
    state, meta = model.merge_lora().checkpoint_state()
    for kwargs, why in [({"expected_source_sha256": "0" * 64}, "claimed by this checkpoint"),
                        ({"expected_state_sha256": "f" * 64}, "claimed by this checkpoint")]:
        receiver = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
        before = snapshot(receiver)
        with pytest.raises(ValueError, match=why):
            receiver.load_checkpoint_state(state, meta, **kwargs)
        assert_untouched(receiver, before)
    receiver = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
    receiver.load_checkpoint_state(state, meta, expected_source_sha256=independent)
    # An export whose tensors were altered after it was written no longer matches its own recorded digest.
    tampered = {key: value.clone() for key, value in state.items()}
    key = next(k for k in tampered if k.endswith("query.weight"))
    tampered[key] += 1e-3
    fresh = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
    before = snapshot(fresh)
    with pytest.raises(ValueError, match="do not match the digest"):
        fresh.load_checkpoint_state(tampered, meta)
    assert_untouched(fresh, before)
    # A source the caller expects but the export does not claim (a plain full checkpoint) is refused too.
    plain_state, plain_meta = make_model(seed=3).checkpoint_state()
    with pytest.raises(ValueError, match="claimed by this checkpoint"):
        make_model(seed=3).load_checkpoint_state(plain_state, plain_meta, expected_source_sha256=independent)


def test_an_export_into_a_receiver_that_cannot_hold_it_refuses_and_a_wider_receiver_is_fine():
    assert dplm._is_lossless_cast(torch.float32, torch.float32) and dplm._is_lossless_cast(torch.float16, torch.float32)
    assert not dplm._is_lossless_cast(torch.float32, torch.float16)
    assert not dplm._is_lossless_cast(torch.float32, torch.bfloat16)
    assert not dplm._is_lossless_cast(torch.float16, torch.bfloat16) and not dplm._is_lossless_cast(torch.bfloat16, torch.float16)
    assert dplm._is_lossless_cast(torch.bfloat16, torch.float32) and not dplm._is_lossless_cast(torch.float32, torch.int32)
    # A merged export into a receiver already at fp32 needs no adoption; an fp16 state widens losslessly.
    model = adapted_fp16_model(seed=4)
    state, meta = model.merge_lora().checkpoint_state()
    wide = make_model(storage_dtype=torch.float32, seed=4)
    assert wide.base_identity != model.base_identity                         # a different pretrained representation
    with pytest.raises(ValueError, match="different base"):
        wide.load_checkpoint_state(state, meta)
    with pytest.raises(ValueError, match="no export dtype"):
        make_model(seed=4).adopt_export_dtype({"export": {}})
    mixed = {"export": {"tensor_dtypes": ["torch.float16", "torch.float32"]}}
    with pytest.raises(ValueError, match="single dtype"):
        make_model(seed=4).adopt_export_dtype(mixed)


def test_a_merge_with_adapters_disabled_is_refused_and_dropping_them_is_a_separate_labelled_export():
    model = adapted_fp16_model(seed=5)
    active = log_probs(model, REQUEST_A)
    with model.lora_disabled():
        plain = log_probs(model, REQUEST_A)
        with pytest.raises(ValueError, match="12 of 12 adapters are disabled.*export_adapters_dropped"):
            model.merge_lora()
    first = next(iter(model.native.lora_modules().values()))
    first.lora_enabled = False                                                # one adapter off: also ambiguous
    with pytest.raises(ValueError, match="1 of 12 adapters are disabled"):
        model.merge_lora()
    first.lora_enabled = True
    assert float((log_probs(model.merge_lora(), REQUEST_A) - active).abs().max()) < 1e-4   # all enabled: a real merge
    dropped = model.export_adapters_dropped()
    state, meta = dropped.checkpoint_state()
    assert meta["export"]["merge_status"] == "adapters_dropped" and meta["export"]["export_dtype"] == "torch.float32"
    assert meta["export"]["source_adapter"]["lora"] == model.lora_settings.document()
    assert float((log_probs(dropped, REQUEST_A) - plain).abs().max()) < 1e-4            # equals the adapters-off model
    assert float((log_probs(dropped, REQUEST_A) - active).abs().max()) > 0.1            # and NOT the adapted one
    assert meta["export"]["state_sha256"] != model.merge_lora().checkpoint_state()[1]["export"]["state_sha256"]
    fresh = make_model(storage_dtype=torch.float16, seed=5).adopt_export_dtype(meta)
    fresh.load_checkpoint_state(state, meta)
    assert torch.equal(log_probs(fresh, REQUEST_A), log_probs(dropped, REQUEST_A))
    assert fresh.native.lm_head.decoder.weight is fresh.native.esm.embeddings.word_embeddings.weight
    with pytest.raises(ValueError, match="Only a LoRA model"):
        make_model().export_adapters_dropped()
    with pytest.raises(ValueError, match="Only a LoRA model"):
        make_model().merge_lora()


# ---------------------------------------------------------------------------
# FIX-09 (the part that needs no 650M weights): the token-dropout rescale against a hand-computed
# oracle. Real-weight parity with the Hugging Face reference is NOT established here; this fixes
# the arithmetic that parity would depend on.
# ---------------------------------------------------------------------------

def _first_layer_input(model, ids, **config_overrides):
    """The factor the encoder applied to each row's unmasked residue embeddings, measured at the
    input of the first transformer layer against the raw embedding table."""
    encoder, captured = model, {}
    layer = encoder.esm.encoder.layer[0]
    def capture(module, args):
        captured.setdefault("h", args[0].detach().clone())     # returns None: args stay as they are

    handle = layer.register_forward_pre_hook(capture)
    with torch.no_grad():
        encoder(ids)
    handle.remove()
    raw = encoder.esm.embeddings.word_embeddings(ids).to(torch.float32)
    return captured["h"], raw


def _dropout_row(residues, masked, *, pad=0):
    ids = [dplm.DPLM_CLS_ID] + [dplm.DPLM_MASK_ID if i in masked else dplm.DPLM_CANONICAL_IDS[i % 20]
                                for i in range(residues)] + [dplm.DPLM_EOS_ID]
    return ids + [dplm.DPLM_PAD_ID] * pad


@pytest.mark.parametrize("residues, masked", [
    (10, 0), (10, 1), (10, 5), (10, 9), (10, 10)])        # zero, low, intermediate, high, complete
def test_the_token_dropout_rescale_matches_a_hand_computed_oracle(residues, masked):
    """observed = masked / nonpadding tokens, special tokens INCLUDED in the denominator, and the
    unmasked embeddings are multiplied by 0.88 / (1 - observed); masked ones are zeroed."""
    encoder = dplm.DPLMEncoder(tiny_config()).eval()
    ids = torch.tensor([_dropout_row(residues, set(range(masked)), pad=3)])
    seen, raw = _first_layer_input(encoder, ids)
    nonpadding = residues + 2                                      # cls + residues + eos
    observed = masked / nonpadding
    assert (ids == dplm.DPLM_MASK_ID).sum().item() == masked
    assert (ids != dplm.DPLM_PAD_ID).sum().item() == nonpadding
    expected_scale = (1.0 - 0.15 * 0.8) / (1.0 - observed)
    assert 1.0 - 0.15 * 0.8 == pytest.approx(0.88, abs=1e-15)
    keep = (ids != dplm.DPLM_MASK_ID) & (ids != dplm.DPLM_PAD_ID)
    torch.testing.assert_close(seen[keep], raw[keep] * expected_scale, rtol=1e-6, atol=1e-7)
    assert torch.all(seen[ids == dplm.DPLM_MASK_ID] == 0)
    assert torch.all(seen[ids == dplm.DPLM_PAD_ID] == 0)
    # Complete editable-residue masking still leaves the two special tokens, so it never reaches
    # the all-token boundary that the next test covers.
    assert observed < 1.0


def test_an_input_with_every_nonpadding_token_masked_stays_finite_by_a_separate_guard():
    encoder = dplm.DPLMEncoder(tiny_config()).eval()
    ids = torch.tensor([[dplm.DPLM_MASK_ID] * 6 + [dplm.DPLM_PAD_ID] * 2])
    seen, raw = _first_layer_input(encoder, ids)
    assert torch.isfinite(seen).all()
    assert torch.all(seen[:, :6] == 0), "the residue embeddings of an all-masked row are zero"
    with torch.no_grad():
        output = encoder(ids)
    assert torch.isfinite(output["logits"]).all()


def test_the_rescale_follows_the_configured_token_dropout_flag():
    ids = torch.tensor([_dropout_row(8, {0, 1, 2})])
    off = dplm.DPLMEncoder(tiny_config(token_dropout=False)).eval()
    seen, raw = _first_layer_input(off, ids)
    keep = ids != dplm.DPLM_MASK_ID
    torch.testing.assert_close(seen[keep], raw[keep], rtol=0, atol=0)   # no rescale at all
    masked = ids == dplm.DPLM_MASK_ID
    torch.testing.assert_close(seen[masked], raw[masked], rtol=0, atol=0)  # and nothing zeroed
    on = dplm.DPLMEncoder(tiny_config(token_dropout=True)).eval()
    seen_on, raw_on = _first_layer_input(on, ids)
    assert not torch.allclose(seen_on[keep], raw_on[keep])


def test_rows_of_different_lengths_in_one_batch_are_rescaled_by_their_own_counts():
    encoder = dplm.DPLMEncoder(tiny_config()).eval()
    short, long = _dropout_row(4, {1}, pad=0), _dropout_row(9, {0, 1, 2}, pad=0)
    width = max(len(short), len(long))
    ids = torch.tensor([short + [dplm.DPLM_PAD_ID] * (width - len(short)),
                        long + [dplm.DPLM_PAD_ID] * (width - len(long))])
    seen, raw = _first_layer_input(encoder, ids)
    for row, (tokens, masked) in enumerate(((short, 1), (long, 3))):
        scale = 0.88 / (1.0 - masked / len(tokens))
        keep = (ids[row] != dplm.DPLM_MASK_ID) & (ids[row] != dplm.DPLM_PAD_ID)
        torch.testing.assert_close(seen[row][keep], raw[row][keep] * scale, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# FIX-02 (remaining): required metadata is validated, and named, before the receiver changes.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
@pytest.mark.parametrize("field", ["base_identity", "diffusion", "condition_vocabulary",
                                   "condition_dropout"])
def test_a_checkpoint_missing_required_metadata_is_refused_by_name_before_the_receiver_changes(field, lora):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    damaged = {key: value for key, value in meta.items() if key != field}
    receiver = conditioned(SPEC, lora=lora)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match=f"missing required field.*{field}"):
        receiver.load_checkpoint_state(state, damaged)
    assert_untouched(receiver, before)


def test_an_adapter_checkpoint_missing_its_lora_block_is_refused_by_name():
    source = conditioned(SPEC, lora=LORA)
    state, meta = source.checkpoint_state()
    receiver = conditioned(SPEC, lora=LORA)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match="missing required field.*lora"):
        receiver.load_checkpoint_state(state, {k: v for k, v in meta.items() if k != "lora"})
    assert_untouched(receiver, before)


def test_an_inference_load_does_not_need_the_dropout_rates_but_always_needs_the_vocabulary():
    source = conditioned(SPEC)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    receiver = conditioned(SPEC)
    receiver.load_checkpoint_state(state, {k: v for k, v in meta.items() if k != "condition_dropout"},
                                   for_inference=True)
    with pytest.raises(ValueError, match="missing required field.*condition_vocabulary"):
        conditioned(SPEC).load_checkpoint_state(
            state, {k: v for k, v in meta.items() if k != "condition_vocabulary"}, for_inference=True)


@pytest.mark.parametrize("meta", [None, [], "dplm-full/2", {}, {"base_identity": {}}])
def test_metadata_that_is_not_a_format_block_is_refused_before_anything_is_read(meta):
    source = conditioned(SPEC)
    state, _ = source.checkpoint_state()
    receiver = conditioned(SPEC)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match="model_format block"):
        receiver.load_checkpoint_state(state, meta)
    assert_untouched(receiver, before)


def test_a_state_that_is_not_a_mapping_of_tensors_is_refused_even_for_a_legacy_format():
    source = conditioned(SPEC)
    state, meta = source.checkpoint_state()
    for bad in ([("k", torch.zeros(1))], {"k": [1.0, 2.0]}, None):
        with pytest.raises(ValueError, match="flat mapping of tensors"):
            conditioned(SPEC).load_checkpoint_state(bad, meta)
        with pytest.raises(ValueError, match="flat mapping of tensors"):
            conditioned(SPEC).load_checkpoint_state(bad, legacy_of(meta))



# ---------------------------------------------------------------------------
# FIX-02 (remaining): a migration claim needs the record that proves it; the export block is
# required and judged before any copy; reloading restores (and clears) export provenance;
# allocation at an export dtype is preflighted; unknown formats are never "current".
# ---------------------------------------------------------------------------

def _migrated(lora=None):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    evidence = _legacy_evidence(state)
    new_state, new_meta, record = dplm.migrate_legacy_checkpoint(state, legacy_of(meta), evidence=evidence)
    return source, new_state, new_meta, record


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
def test_a_migrated_file_without_its_record_or_with_a_record_that_does_not_bind_is_refused(lora):
    source, state, meta, record = _migrated(lora)
    assert meta["export"]["merge_status"] == "not_merged", "migration derives the export block from the tensors"

    def refused(state_, meta_, record_, phrase):
        receiver = conditioned(SPEC, lora=lora)
        before = snapshot(receiver)
        with pytest.raises(ValueError, match=phrase):
            receiver.load_checkpoint_state(state_, meta_, for_inference=True, migration_record=record_)
        assert_untouched(receiver, before)

    refused(state, meta, None, "no migration record")
    refused(state, meta, {"schema": "invented/1"}, "no migration record")
    refused(state, meta, {**record, "new": {**record["new"], "state_sha256": "0" * 64}}, "not bound to these tensors")
    refused(state, meta, {**record, "new": {**record["new"], "meta_sha256": "0" * 64}}, "not bound to this checkpoint's metadata")
    tampered_evidence = {**record["evidence"], "source": "somewhere else"}
    refused(state, meta, {**record, "evidence": tampered_evidence}, "evidence or original metadata")
    other_tensors = {k: v + 1 if k.startswith("condition_") else v for k, v in state.items()}
    refused(other_tensors, meta, record, "not bound to these tensors|do not match the digest")
    # The control: the genuine record loads.
    conditioned(SPEC, lora=lora).load_checkpoint_state(state, meta, for_inference=True, migration_record=record)


def test_a_hand_edited_migration_field_carries_no_evidence_by_itself():
    source = conditioned(SPEC)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    invented = {**meta, "migrated_from": {"format": dplm.FORMAT_FULL_V1, "meta_sha256": "a" * 64,
                                          "evidence_sha256": "b" * 64}}
    receiver = conditioned(SPEC)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match="no migration record"):
        receiver.load_checkpoint_state(state, invented)
    assert_untouched(receiver, before)
    # A native file has no such field and needs no record.
    conditioned(SPEC).load_checkpoint_state(state, meta)


def test_a_migration_whose_vocabulary_is_not_the_evidences_is_refused():
    source, state, meta, record = _migrated()
    swapped = {**meta, "condition_vocabulary": {**meta["condition_vocabulary"], "assays": ["a2", "a1", "null"]}}
    # Re-bind the record to the edited metadata, so ONLY the vocabulary claim is wrong.
    rebound = {**record, "new": {**record["new"], "meta_sha256": dplm._canonical_digest(swapped)}}
    receiver = conditioned(ConditionSpec(assays=("a1", "a2")))
    with pytest.raises(ValueError, match="not the one its migration evidence established"):
        receiver.load_checkpoint_state(state, swapped, for_inference=True, migration_record=rebound)


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "adapter"])
@pytest.mark.parametrize("damage, phrase", [
    (lambda m: {k: v for k, v in m.items() if k != "export"}, "missing required field.*export"),
    (lambda m: {**m, "export": None}, "missing required field|not a mapping"),
    (lambda m: {**m, "export": "merged"}, "not a mapping"),
    (lambda m: {**m, "export": {**m["export"], "merge_status": "blended"}}, "merge status"),
    (lambda m: {**m, "export": {**m["export"], "state_sha256": "0" * 64}}, "do not match the digest"),
    (lambda m: {**m, "export": {**m["export"], "tensor_dtypes": ["torch.float64"]}}, "dtypes differ"),
    (lambda m: {**m, "export": {**m["export"], "merge_status": "merged"}}, "provenance of the adapter"),
])
def test_a_native_file_with_a_missing_or_inconsistent_export_block_is_refused_before_any_copy(
        lora, damage, phrase):
    source = conditioned(SPEC, lora=lora)
    randomise_tables(source)
    state, meta = source.checkpoint_state()
    receiver = conditioned(SPEC, lora=lora)
    before = snapshot(receiver)
    with pytest.raises(ValueError, match=phrase):
        receiver.load_checkpoint_state(state, damage(meta))
    assert_untouched(receiver, before)
    conditioned(SPEC, lora=lora).load_checkpoint_state(state, meta)           # the control


def test_a_merged_export_must_say_which_adapter_and_which_single_dtype_it_has():
    state, meta = adapted_fp16_model().merge_lora().checkpoint_state()
    export = meta["export"]
    for damaged, phrase in (
            ({**export, "source_adapter": None}, "provenance of the adapter"),
            ({**export, "source_adapter": {**export["source_adapter"], "adapter_state_sha256": 5}},
             "provenance of the adapter"),
            ({**export, "export_dtype": "torch.float16"}, "declares dtype")):
        receiver = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
        before = snapshot(receiver)
        with pytest.raises(ValueError, match=phrase):
            receiver.load_checkpoint_state(state, {**meta, "export": damaged})
        assert_untouched(receiver, before)
    make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta).load_checkpoint_state(state, meta)


@pytest.mark.parametrize("how", ["merged", "adapters_dropped"])
def test_export_provenance_survives_a_reload_and_a_second_save(how):
    model = adapted_fp16_model()
    exported = model.merge_lora() if how == "merged" else model.export_adapters_dropped()
    state, meta = exported.checkpoint_state()
    fresh = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
    assert fresh.export_record is None
    fresh.load_checkpoint_state(state, meta)
    state2, meta2 = fresh.checkpoint_state()
    for field in ("merge_status", "source_adapter", "export_dtype", "tensor_dtypes", "state_sha256"):
        assert meta2["export"][field] == meta["export"][field], field
    assert dplm.state_tensors_digest(state2) == dplm.state_tensors_digest(state)
    assert fresh.export_record is not meta["export"]["source_adapter"], "a deep copy, not an alias"
    fresh.export_record["source_adapter"]["adapter_keys"] = -1       # editing the model's copy
    assert meta["export"]["source_adapter"]["adapter_keys"] != -1     # does not reach the file's metadata


def test_loading_a_file_without_export_provenance_clears_what_an_earlier_load_left():
    merged_state, merged_meta = adapted_fp16_model().merge_lora().checkpoint_state()
    receiver = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(merged_meta)
    receiver.load_checkpoint_state(merged_state, merged_meta)
    assert receiver.export_record["merge_status"] == "merged"
    # A valid native file over the SAME base that carries no export provenance: the same weights,
    # saved by a model that never had a record.
    plain = copy.deepcopy(receiver)
    plain.export_record = None
    plain_state, plain_meta = plain.checkpoint_state()
    assert plain_meta["export"]["merge_status"] == "not_merged"
    receiver.load_checkpoint_state(plain_state, plain_meta)
    assert receiver.export_record is None
    assert receiver.checkpoint_state()[1]["export"]["merge_status"] == "not_merged"


def test_a_refused_load_leaves_the_export_provenance_alone():
    state, meta = adapted_fp16_model().merge_lora().checkpoint_state()
    receiver = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
    receiver.load_checkpoint_state(state, meta)
    kept = copy.deepcopy(receiver.export_record)
    with pytest.raises(ValueError):
        receiver.load_checkpoint_state(state, {**meta, "export": {**meta["export"], "state_sha256": "0" * 64}})
    assert receiver.export_record == kept


def test_allocating_at_an_export_dtype_is_preflighted_and_leaves_what_it_should_alone():
    _, meta = adapted_fp16_model().merge_lora().checkpoint_state()
    receiver = make_model(storage_dtype=torch.float16, seed=3)
    identity = copy.deepcopy(receiver.base_identity)
    integral = {n: b.dtype for n, b in receiver.named_buffers() if not b.is_floating_point()}
    receiver.adopt_export_dtype(meta)
    assert receiver.native.storage_dtype == torch.float32
    assert receiver.base_identity == identity and identity["storage_dtype"] == "torch.float16"
    assert {n: b.dtype for n, b in receiver.named_buffers() if not b.is_floating_point()} == integral
    assert all(p.dtype == torch.float32 for p in receiver.parameters())

    for bad in ("torch.int64", "torch.bool", "torch.complex64", "torch.nonsense", "float32", 7):
        receiver = make_model(storage_dtype=torch.float16, seed=3)
        before = snapshot(receiver)
        with pytest.raises(ValueError, match="not a supported export dtype|no export dtype|Cannot allocate"):
            receiver.adopt_export_dtype({"export": {"tensor_dtypes": [bad]}})
        assert_untouched(receiver, before)
    # A target that would round some tensor is refused as a whole: nothing is half-converted.
    wide = make_model(storage_dtype=torch.float32, seed=3)
    before = {k: (v.dtype, v.clone()) for k, v in wide.state_dict().items()}
    with pytest.raises(ValueError, match="would silently round"):
        wide.adopt_export_dtype({"export": {"tensor_dtypes": ["torch.float16"]}})
    assert all(v.dtype == before[k][0] and torch.equal(v, before[k][1]) for k, v in wide.state_dict().items())


def test_an_unrecognised_format_or_a_malformed_state_is_never_qualified_as_current():
    source = conditioned(SPEC)
    state, meta = source.checkpoint_state()
    assert dplm.qualify_legacy_checkpoint(state, meta)["status"] == "current"
    for fmt in ("dplm-full/9", "something-else", "", None):
        verdict = dplm.qualify_legacy_checkpoint(state, {**meta, "format": fmt})
        assert verdict["status"] == "unsupported_for_named_requests", fmt
    for bad in (None, [], {"k": [1.0]}):
        assert dplm.qualify_legacy_checkpoint(bad, legacy_of(meta))["status"] == "unsupported_for_named_requests"
    scalar = {**state, "condition_assay.weight": torch.tensor(1.0)}
    verdict = dplm.qualify_legacy_checkpoint(scalar, legacy_of(meta))
    assert verdict["status"] == "unsupported_for_named_requests" and "one-dimensional" in verdict["reason"]


# ---------------------------------------------------------------------------
# Cutover cleanup 2: a widened reload of a merged export can be saved again, and the second file reloads.
# ---------------------------------------------------------------------------

def _widened_receiver(meta32, state32):
    """A fresh receiver from the same fp16 base identity, widened to fp64, with the fp32 export loaded."""
    receiver = make_model(storage_dtype=torch.float16, seed=3).double()
    receiver.load_checkpoint_state(state32, meta32)          # fp32 -> fp64 is lossless, so the loader accepts it
    return receiver


@pytest.mark.parametrize("how,status", [("merged", "merged"), ("adapters_dropped", "adapters_dropped")])
def test_a_widened_reload_of_an_fp32_export_is_saved_as_fp64_and_that_file_reloads(how, status, tmp_path):
    model = adapted_fp16_model()
    exported = model.merge_lora() if how == "merged" else model.export_adapters_dropped()
    state32, meta32 = exported.checkpoint_state()
    assert meta32["export"]["export_dtype"] == "torch.float32"

    widened = _widened_receiver(meta32, state32)
    state64, meta64 = widened.checkpoint_state()
    export = meta64["export"]
    assert export["tensor_dtypes"] == ["torch.float64"]
    assert export["export_dtype"] == "torch.float64", "the declared dtype must describe the tensors written"
    assert export["merge_status"] == status
    assert export["source_adapter"] == meta32["export"]["source_adapter"]            # provenance is preserved
    assert meta64["base_identity"] == meta32["base_identity"] == model.base_identity   # and so is the base
    assert export["state_sha256"] == dplm.state_tensors_digest(state64)
    for key, value in state32.items():                                                # widening is exact
        assert torch.equal(state64[key], value.double()), key

    path = tmp_path / "widened.pt"
    torch.save({"state": state64, "meta": meta64}, path)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    third = make_model(storage_dtype=torch.float16, seed=3)          # same pretrained identity (the seed names it) ...
    with torch.no_grad():                                             # ... but every weight scrambled: a true overwrite
        generator = torch.Generator().manual_seed(1234)
        for parameter in third.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator).to(parameter.dtype))
    third.adopt_export_dtype(saved["meta"])
    assert not torch.equal(third.state_dict()["native.esm.embeddings.word_embeddings.weight"],
                           widened.state_dict()["native.esm.embeddings.word_embeddings.weight"])
    third.load_checkpoint_state(saved["state"], saved["meta"])
    for key, value in widened.state_dict().items():
        assert torch.equal(third.state_dict()[key], value), key
    assert third.native.lm_head.decoder.weight is third.native.esm.embeddings.word_embeddings.weight
    again_state, again_meta = third.checkpoint_state()
    assert again_meta["export"] == meta64["export"]
    assert again_meta["base_identity"] == model.base_identity
    assert dplm.state_tensors_digest(again_state) == dplm.state_tensors_digest(state64)


def test_the_same_dtype_reload_and_the_downcast_refusal_are_unchanged():
    state, meta = adapted_fp16_model().merge_lora().checkpoint_state()
    same = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta)
    same.load_checkpoint_state(state, meta)
    assert same.checkpoint_state()[1]["export"] == meta["export"]                    # fp32 in, fp32 out, byte for byte
    fresh = make_model(storage_dtype=torch.float16, seed=3)
    before = snapshot(fresh)
    with pytest.raises(ValueError, match="silently downcast"):
        fresh.load_checkpoint_state(state, meta)
    assert_untouched(fresh, before)


def _make_mixed(receiver):
    """Manually widen ONE condition table, so the receiver rests in two floating dtypes."""
    receiver.condition_assay.double()
    assert len({p.dtype for p in receiver.parameters()}) > 1
    return receiver


@pytest.mark.parametrize("how", ["merged", "adapters_dropped"])
def test_a_merged_or_dropped_export_is_refused_by_a_receiver_that_would_stay_mixed_before_anything_is_copied(how):
    model = adapted_fp16_model()
    exported = model.merge_lora() if how == "merged" else model.export_adapters_dropped()
    state, meta = exported.checkpoint_state()
    receiver = _make_mixed(make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta))
    before = snapshot(receiver)
    dtypes_before = {name: p.dtype for name, p in receiver.named_parameters()}
    with pytest.raises(ValueError, match="uniform|single dtype"):
        receiver.load_checkpoint_state(state, meta)
    assert_untouched(receiver, before)
    assert {name: p.dtype for name, p in receiver.named_parameters()} == dtypes_before
    assert receiver.export_record is None
    # The control: the same file into a uniform receiver is fine.
    make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta).load_checkpoint_state(state, meta)


@pytest.mark.parametrize("how", ["merged", "adapters_dropped"])
def test_a_merged_or_dropped_model_made_mixed_afterwards_cannot_emit_checkpoint_metadata(how):
    model = adapted_fp16_model()
    exported = model.merge_lora() if how == "merged" else model.export_adapters_dropped()
    exported.checkpoint_state()                                                       # uniform: fine
    _make_mixed(exported)
    with pytest.raises(ValueError, match="uniform|single dtype"):
        exported.checkpoint_state()


def test_an_ordinary_mixed_dtype_model_still_saves_both_formats_with_its_existing_contract():
    adapter_model = adapted_fp16_model()                       # fp16 base with fp32 adapters and tables
    state, meta = adapter_model.checkpoint_state()
    assert meta["format"] == dplm.FORMAT_ADAPTER and meta["export"]["merge_status"] == "not_merged"
    assert meta["export"]["export_dtype"] is None
    full = make_model(storage_dtype=torch.float16, seed=3)     # a full-tune route with fp16 base and fp32 tables
    full_state, full_meta = full.checkpoint_state()
    assert full_meta["export"]["merge_status"] == "not_merged" and full_meta["export"]["export_dtype"] is None
    assert len(full_meta["export"]["tensor_dtypes"]) > 1
    make_model(storage_dtype=torch.float16, seed=3).load_checkpoint_state(full_state, full_meta)


# -- CUT-03: checkpoint metadata owns its data, and a widened reload describes the dtype it now holds -------------------

def _scribble(value):
    """Overwrite every nested leaf in place: a metadata copy that aliased live model state would show the damage."""
    items = value.items() if isinstance(value, dict) else enumerate(value)
    for key, child in list(items):
        if isinstance(child, (dict, list)):
            _scribble(child)
        else:
            value[key] = "SCRIBBLED"


def _live_documents(model):
    return copy.deepcopy({
        "base_identity": model.base_identity, "export_record": model.export_record,
        "lora": None if model.lora_settings is None else model.lora_settings.document(),
        "diffusion": model.diffusion.document(), "vocabulary": model.condition_vocabulary(),
        "dropout": model.condition_dropout()})


@pytest.mark.parametrize("which", ["adapter_only", "full_tune", "merged", "adapters_dropped"])
def test_checkpoint_metadata_shares_no_mutable_state_with_the_model_that_wrote_it(which):
    model = adapted_fp16_model()
    source = {"adapter_only": lambda: model, "merged": model.merge_lora,
              "adapters_dropped": model.export_adapters_dropped,
              "full_tune": lambda: make_model(storage_dtype=torch.float16, seed=3)}[which]()
    before = _live_documents(source)
    state, meta = source.checkpoint_state()
    assert meta["base_identity"] == before["base_identity"]                       # it says what the model says ...
    _scribble(meta)
    assert _live_documents(source) == before                                      # ... but owns its own copy of it


@pytest.mark.parametrize("how", ["merged", "adapters_dropped"])
def test_a_widened_reload_declares_its_own_dtype_in_memory_before_any_save(how):
    exported = adapted_fp16_model().merge_lora() if how == "merged" else adapted_fp16_model().export_adapters_dropped()
    state32, meta32 = exported.checkpoint_state()
    pristine = copy.deepcopy(meta32["export"])
    widened = _widened_receiver(meta32, state32)
    assert widened.export_record["export_dtype"] == "torch.float64"               # BEFORE any checkpoint_state() call
    assert widened.export_record["merge_status"] == pristine["merge_status"]
    assert meta32["export"] == pristine and meta32["export"]["export_dtype"] == "torch.float32"   # the file's metadata untouched
    same = make_model(storage_dtype=torch.float16, seed=3).adopt_export_dtype(meta32)
    same.load_checkpoint_state(state32, meta32)                                   # control: no widening, no change
    assert same.export_record["export_dtype"] == "torch.float32"
