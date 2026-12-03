"""CUT-08: a policy's identity binds everything that changes what it scores, and its lineage is what the model IS now.

Reproduced on the pre-fix code: two LoRA policies over DIFFERENT same-architecture bases with identical adapter tensors had one identity;
changing only LoRA ``alpha`` from 8 to 16 moved the scores and left the identity untouched; a merged export loaded into a fresh receiver
left ``lineage`` at ``adapter_kind='none'``. Nothing here says anything about a pretrained model.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import io
import json
from unittest import mock

import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import AntibodySequence, ModelLineage
from smallAntibodyGen.policies.base import digest
from smallAntibodyGen.policies.dplm import DPLMPolicy

from test_dplm_policy import LEGACY, LORA, SPEC, conditioned, legacy_of, make_model, randomise_tables, tiny_config

H = "H"
REQUEST = Condition(family="affinity", bin="high", assay="a1")
SEQ = AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3),), condition=REQUEST)


def adapted(*, seed=1, lora=LORA, **kwargs):
    """A LoRA model whose adapter B matrices are NOT zero (a zero B is an exact no-op, so alpha could not matter)."""
    model = make_model(lora=lora, seed=seed, **kwargs)
    randomise_tables(model, std=0.4, seed=7)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for layer in model.native.lora_modules().values():
            layer.lora_B.copy_(torch.randn(layer.lora_B.shape, generator=generator) * 0.3)
    return model


def clone_into(source, **kwargs):
    """A model built differently but holding BYTE-IDENTICAL tensors."""
    target = make_model(**kwargs)
    target.load_state_dict(source.state_dict())
    return target


def score(model):
    return DPLMPolicy(model).score_sequences([SEQ]).values[0]


# -- the ticket's regressions: every change that alters scoring must change the identity ------------------------------------------------------

def test_different_same_architecture_bases_with_identical_adapters_are_different_identities():
    one, two = adapted(seed=1), adapted(seed=2)
    with torch.no_grad():
        for name, tensor in one.state_dict().items():
            if "lora_" in name or name.startswith("condition_"):
                two.state_dict()[name].copy_(tensor)                                  # identical adapter + condition tensors
    assert dplm.state_tensors_digest(one.checkpoint_state()[0]) == dplm.state_tensors_digest(two.checkpoint_state()[0])   # the old digest saw one policy
    a, b = DPLMPolicy(one), DPLMPolicy(two)
    assert a.state_sha256() != b.state_sha256() and a.identity() != b.identity()
    assert score(one) != pytest.approx(score(two), abs=1e-6)


def test_changed_adapter_tensors_change_the_identity():
    one = adapted()
    two = clone_into(one, lora=LORA)
    with torch.no_grad():
        next(iter(two.native.lora_modules().values())).lora_B.add_(0.5)
    assert DPLMPolicy(one).identity() != DPLMPolicy(two).identity()


def test_lora_alpha_alone_changes_the_identity_with_byte_identical_tensors():
    """Reproduced: alpha 8 -> 16 changed the scores and left ``state_sha256()`` and ``identity()`` untouched."""
    base = adapted(lora={"rank": 4, "alpha": 8, "dropout": 0.0})
    wide = clone_into(base, lora={"rank": 4, "alpha": 16, "dropout": 0.0})
    assert dplm.state_tensors_digest(base.state_dict()) == dplm.state_tensors_digest(wide.state_dict())      # byte-identical tensors
    assert score(base) != pytest.approx(score(wide), abs=1e-4)                                              # ...that score differently
    a, b = DPLMPolicy(base), DPLMPolicy(wide)
    assert a.state_sha256() == b.state_sha256()                                                             # (full-state hashing alone is not enough)
    assert a.identity() != b.identity() and a.identity()["effective_config_sha256"] != b.identity()["effective_config_sha256"]


def test_a_layer_whose_cached_scaling_no_longer_matches_the_declared_alpha_is_visible_in_the_identity():
    """``lora_scaling`` is cached at attach time (alpha / rank): editing a layer's own value changes the forward, not the recipe."""
    honest = adapted()
    tampered = clone_into(honest, lora=LORA)
    next(iter(tampered.native.lora_modules().values())).lora_scaling *= 3.0
    a, b = DPLMPolicy(honest).effective_config(), DPLMPolicy(tampered).effective_config()
    assert a["lora"]["consistent"] is True and b["lora"]["consistent"] is False
    assert a["lora"]["settings"] == b["lora"]["settings"]                                # the recipe says the same thing...
    assert a["lora"]["live_sha256"] != b["lora"]["live_sha256"]                          # ...the modules that run do not
    assert score(honest) != pytest.approx(score(tampered), abs=1e-6)


def test_a_disabled_adapter_layer_changes_the_identity_and_the_score():
    on = adapted()
    off = clone_into(on, lora=LORA)
    next(iter(off.native.lora_modules().values())).lora_enabled = False
    assert score(on) != pytest.approx(score(off), abs=1e-6)
    assert DPLMPolicy(on).identity() != DPLMPolicy(off).identity()


def test_the_position_budget_is_part_of_the_identity():
    model = adapted()
    assert DPLMPolicy(model).identity() != DPLMPolicy(model, max_positions=20).identity()
    assert DPLMPolicy(model, max_positions=20).identity() == DPLMPolicy(model, max_positions=20).identity()


def test_backbone_configuration_with_identical_weights_changes_the_identity():
    """``token_dropout`` rescales masked embeddings even in eval mode: same bytes, different scores."""
    base = adapted()
    other = clone_into(base, lora=LORA, config=tiny_config(token_dropout=False))
    assert score(base) != pytest.approx(score(other), abs=1e-6)
    assert DPLMPolicy(base).identity() != DPLMPolicy(other).identity()


def test_a_non_persistent_buffer_the_scoring_reads_is_part_of_the_identity():
    base, tampered = adapted(), adapted()
    assert "_canonical_native" not in base.state_dict()                                # absent from state_dict, present in the forward
    with torch.no_grad():
        tampered._canonical_native[0] += 1
    assert DPLMPolicy(base).state_sha256() == DPLMPolicy(tampered).state_sha256()
    assert DPLMPolicy(base).identity() != DPLMPolicy(tampered).identity()


def test_the_effective_config_is_a_digest_of_what_it_says_and_names_what_it_binds():
    identity = DPLMPolicy(adapted()).identity()
    config = identity["effective_config"]
    assert identity["effective_config_sha256"] == digest(config) and identity["token_layout"] == config["token_layout"]
    assert {"base_identity", "backbone_config_sha256", "lora", "diffusion", "conditions", "max_positions", "token_layout",
            "buffers_sha256"} <= set(config)
    assert config["lora"]["settings"] == {"rank": 4, "alpha": 8.0, "dropout": 0.0} and config["lora"]["modules"] > 0
    assert "score_batch_size" not in json.dumps(config) and "device" not in config      # runtime knobs are not identity


def test_runtime_knobs_that_do_not_change_what_is_scored_are_not_part_of_the_identity():
    model = adapted()
    assert DPLMPolicy(model).identity() == DPLMPolicy(model, score_batch_size=2).identity()
    assert DPLMPolicy(model).identity() == DPLMPolicy(model, name="dplm").identity()
    assert DPLMPolicy(model).identity()["policy"] != DPLMPolicy(model, name="renamed").identity()["policy"]      # the NAME is in base identity


# -- the guards that make an omission hard to write ----------------------------------------------------------------------------------------------

LORA_ALTERNATIVES = {"rank": 2, "alpha": 16.0, "dropout": 0.25}
DIFFUSION_ALTERNATIVES = {"num_timesteps": 10, "weighting": "linear", "decode_steps": 5, "decoding_strategy": "reparam-cond-deterministic-linear"}


def test_the_alternatives_below_cover_every_field_so_a_new_field_cannot_slip_in_unclassified():
    assert set(LORA_ALTERNATIVES) == {f.name for f in dataclasses.fields(dplm.LoraSettings)}
    assert set(DIFFUSION_ALTERNATIVES) == {f.name for f in dataclasses.fields(dplm.DiffusionSettings)}
    assert dplm.DiffusionSettings().weighting != DIFFUSION_ALTERNATIVES["weighting"]


def test_each_settings_document_covers_every_dataclass_field():
    """The identity serialises through ``dataclasses.asdict``, but the on-disk ``document()`` must not silently drop a field either."""
    for settings in (dplm.LoraSettings(rank=1), dplm.DiffusionSettings()):
        assert {f.name for f in dataclasses.fields(settings)} <= set(settings.document())


@pytest.mark.parametrize("field", sorted(LORA_ALTERNATIVES))
def test_every_lora_setting_reaches_the_identity(field):
    base_block = {"rank": 4, "alpha": 8.0, "dropout": 0.0}
    base = DPLMPolicy(adapted(lora=base_block)).identity()
    changed = DPLMPolicy(adapted(lora={**base_block, field: LORA_ALTERNATIVES[field]})).identity()
    assert changed["effective_config_sha256"] != base["effective_config_sha256"] and changed != base


@pytest.mark.parametrize("field", sorted(DIFFUSION_ALTERNATIVES))
def test_every_diffusion_setting_reaches_the_identity(field):
    base = DPLMPolicy(adapted(diffusion={})).identity()
    changed = DPLMPolicy(adapted(diffusion={field: DIFFUSION_ALTERNATIVES[field]})).identity()
    assert changed["effective_config_sha256"] != base["effective_config_sha256"]


IDENTITY_PARAMETERS = {"ConditionedDPLM": {"native", "condition_spec", "token_layout", "lora", "diffusion"},
                       "DPLMPolicy": {"model", "max_positions"}}
RUNTIME_PARAMETERS = {"ConditionedDPLM": {"activation_checkpointing"}, "DPLMPolicy": {"name", "lineage", "score_batch_size"}}


@pytest.mark.parametrize("cls", [dplm.ConditionedDPLM, DPLMPolicy], ids=lambda cls: cls.__name__)
def test_a_new_constructor_parameter_fails_until_it_is_classified_as_identity_or_runtime(cls):
    parameters = {name for name in inspect.signature(cls.__init__).parameters if name != "self"}
    classified = IDENTITY_PARAMETERS[cls.__name__] | RUNTIME_PARAMETERS[cls.__name__]
    assert parameters == classified, f"{cls.__name__} has unclassified parameters {sorted(parameters - classified)} or lost {sorted(classified - parameters)}"


def test_equal_settings_written_as_int_and_float_are_one_identity():
    """``alpha=8`` and ``alpha=8.0`` serialise differently as JSON; the settings normalise so one model has one identity."""
    ints = adapted(lora={"rank": 4, "alpha": 8, "dropout": 0})
    floats = clone_into(ints, lora={"rank": 4, "alpha": 8.0, "dropout": 0.0})
    assert DPLMPolicy(ints).identity() == DPLMPolicy(floats).identity()
    assert dplm.LoraSettings(rank=4, alpha=8, dropout=0).document() == dplm.LoraSettings(rank=4, alpha=8.0, dropout=0.0).document()
    lora, diffusion = dplm.LoraSettings(rank=4.0, alpha=8, dropout=0), dplm.DiffusionSettings(num_timesteps=5.0, decode_steps=3.0)
    assert (type(lora.rank), type(lora.alpha), type(lora.dropout)) == (int, float, float)
    assert (type(diffusion.num_timesteps), type(diffusion.decode_steps)) == (int, int)
    assert dataclasses.asdict(lora) == {"rank": 4, "alpha": 8.0, "dropout": 0.0} and json.dumps(dataclasses.asdict(diffusion)) == json.dumps(
        dataclasses.asdict(dplm.DiffusionSettings(num_timesteps=5, decode_steps=3)))


# -- the full state, hashed without copying -----------------------------------------------------------------------------------------------------------

def test_the_state_digest_is_the_full_state_and_matches_the_old_byte_for_byte_construction():
    model = adapted()
    state = model.state_dict()
    old = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        old.update(json.dumps([key, str(tensor.dtype), list(tensor.shape)]).encode())
        old.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes() if tensor.numel() else b"")
    assert dplm.state_tensors_digest(state) == old.hexdigest() == DPLMPolicy(model).state_sha256()
    half = {key: value.to(torch.bfloat16) for key, value in state.items() if value.is_floating_point()}
    assert len(dplm.state_tensors_digest(half)) == 64                                  # bf16 has no numpy dtype: hashed through its raw bytes


# -- lineage: what the model IS, validated against what the caller says -------------------------------------------------------------------------------

def merged_export():
    source = adapted(storage_dtype=torch.float32, seed=3)
    state, meta = source.merge_lora().checkpoint_state()
    return state, meta


def test_reloading_a_merged_lora_export_is_reflected_in_the_lineage_at_once():
    state, meta = merged_export()
    receiver = DPLMPolicy(make_model(seed=3))
    assert receiver.lineage.adapter_kind == "none" and receiver.lineage.merged_from_lora is False
    receiver.load_checkpoint_state(state, meta)
    assert receiver.lineage.merged_from_lora is True and receiver.lineage.adapter_kind == "full"
    assert receiver.identity()["lineage"]["merged_from_lora"] is True


def test_the_lineage_follows_the_model_back_when_a_non_merged_checkpoint_replaces_a_merged_one():
    state, meta = merged_export()
    plain_state, plain_meta = make_model(seed=3).checkpoint_state()
    receiver = DPLMPolicy(make_model(seed=3))
    receiver.load_checkpoint_state(state, meta)
    receiver.load_checkpoint_state(plain_state, plain_meta)
    assert receiver.lineage.adapter_kind == "none" and receiver.lineage.merged_from_lora is False


def test_a_lora_model_is_lora_and_the_callers_provenance_fields_are_kept():
    given = ModelLineage(stage="sft_parent", parent_checkpoint_sha256="a" * 64, midtraining_spec_sha256="b" * 64)
    lineage = DPLMPolicy(adapted(), lineage=given).lineage
    assert (lineage.adapter_kind, lineage.merged_from_lora) == ("lora", False)
    assert (lineage.stage, lineage.parent_checkpoint_sha256, lineage.midtraining_spec_sha256) == ("sft_parent", "a" * 64, "b" * 64)


def test_a_full_fine_tune_stays_full_because_the_weights_cannot_say_it_is_not_a_base():
    """By its tensors a fully fine-tuned model looks like an untuned one; the caller's explicit ``full`` must not be overwritten."""
    lineage = DPLMPolicy(make_model(), lineage=ModelLineage(stage="sft_parent", adapter_kind="full")).lineage
    assert (lineage.adapter_kind, lineage.merged_from_lora, lineage.stage) == ("full", False, "sft_parent")
    assert DPLMPolicy(make_model()).lineage.adapter_kind == "none"


@pytest.mark.parametrize("name,build,given", [
    ("lora_model_claimed_full", lambda: adapted(), ModelLineage(adapter_kind="full")),
    ("lora_model_claimed_merged", lambda: adapted(), ModelLineage(adapter_kind="lora", merged_from_lora=True)),
    ("plain_model_claimed_lora", lambda: make_model(), ModelLineage(adapter_kind="lora")),
    ("plain_model_claimed_reft", lambda: make_model(), ModelLineage(adapter_kind="reft")),
    ("plain_model_claimed_merged", lambda: make_model(), ModelLineage(adapter_kind="full", merged_from_lora=True)),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_lineage_the_model_contradicts_is_refused_not_overwritten(name, build, given):
    with pytest.raises(ValueError, match="lineage"):
        DPLMPolicy(build(), lineage=given)


def test_a_model_that_already_holds_a_merged_export_cannot_be_claimed_to_carry_a_live_adapter():
    state, meta = merged_export()
    holder = make_model(seed=3)
    holder.load_checkpoint_state(state, meta)                                          # the MODEL holds a merged export before any policy exists
    for claim in (ModelLineage(adapter_kind="lora"), ModelLineage(adapter_kind="reft")):
        with pytest.raises(ValueError, match="merged export"):
            DPLMPolicy(holder, lineage=claim)
    assert DPLMPolicy(holder, lineage=ModelLineage(adapter_kind="full")).lineage.merged_from_lora is True


def test_an_explicit_lineage_stays_consistent_when_a_merged_export_is_loaded_and_the_default_yields_to_the_model():
    state, meta = merged_export()
    default = DPLMPolicy(make_model(seed=3), lineage=ModelLineage(adapter_kind="none"))      # 'none' is the default: unspecified, so the model wins
    default.load_checkpoint_state(state, meta)
    assert (default.lineage.adapter_kind, default.lineage.merged_from_lora) == ("full", True)
    pinned = DPLMPolicy(make_model(seed=3), lineage=ModelLineage(adapter_kind="full"))
    pinned.load_checkpoint_state(state, meta)
    assert (pinned.lineage.adapter_kind, pinned.lineage.merged_from_lora) == ("full", True)


# -- what the scorer reads must be in the identity, or the wrapper must refuse ----------------------------------------------------------------

def test_a_wrapper_over_a_trunk_that_a_later_wrapper_gave_adapters_refuses_instead_of_misreporting():
    """Reproduced: a plain policy and a LoRA policy over ONE ``NativeDPLM`` share the trunk; the second constructor attached adapters in place, and
    the first still said ``adapter_kind='none'`` with no adapters while scoring through them (a different score, an identical identity)."""
    native = dplm.NativeDPLM.random_init(tiny_config(), seed=1, std=0.3)
    plain = DPLMPolicy(dplm.ConditionedDPLM(native, SPEC, token_layout=LEGACY))
    randomise_tables(plain.model, std=0.4, seed=7)
    assert plain.identity()["effective_config"]["lora"] is None
    dplm.ConditionedDPLM(native, SPEC, token_layout=LEGACY, lora=LORA)                 # attaches adapters to the SHARED trunk
    with pytest.raises(ValueError, match="adapters"):
        plain.identity()
    with pytest.raises(ValueError, match="adapters"):
        plain.score_sequences([SEQ])


def test_the_executed_scoring_settings_that_are_not_tensors_are_in_the_identity():
    """Reproduced: the token-dropout numerator, a LayerNorm epsilon and the residue lookup each changed the score under an equal identity."""
    base = adapted()
    reference, unpatched = DPLMPolicy(base).identity(), score(base)
    with mock.patch.object(dplm, "TOKEN_DROPOUT_MASK_RATIO_TRAIN", 0.77):
        assert score(base) != pytest.approx(unpatched, abs=1e-6)                       # the numerator moves the score...
        assert DPLMPolicy(base).identity() != reference                                 # ...so it must move the identity
        assert DPLMPolicy(base).identity()["effective_config"]["token_dropout_mask_ratio_train"] == 0.77
    last_norm = [module for module in base.modules() if isinstance(module, dplm.DPLMLayerNorm)][-1]
    tampered = clone_into(base, lora=LORA)
    list(m for m in tampered.modules() if isinstance(m, dplm.DPLMLayerNorm))[-1].eps = 1e-2
    assert last_norm.eps != 1e-2 and DPLMPolicy(tampered).identity() != reference
    with mock.patch.dict(dplm.DPLM_RESIDUE_IDS, {"Q": dplm.DPLM_RESIDUE_IDS["V"]}):
        assert DPLMPolicy(base).identity() != reference


def test_the_executed_encoder_config_is_bound_and_must_match_the_declared_one():
    base = adapted()
    reference = DPLMPolicy(base).identity()
    swapped = clone_into(base, lora=LORA)
    swapped.native.config = dataclasses.replace(swapped.native.config, token_dropout=False)      # what the encoder READS, not what the wrapper declares
    assert score(swapped) != pytest.approx(score(base), abs=1e-6)
    with pytest.raises(ValueError, match="encoder config"):
        DPLMPolicy(swapped).identity()
    assert DPLMPolicy(base).identity() == reference


def test_a_returned_identity_is_a_detached_copy_of_the_model_it_describes():
    pol = DPLMPolicy(adapted())
    first = pol.identity()
    first["effective_config"]["base_identity"]["tampered"] = "x"
    assert "tampered" not in pol.model.base_identity and pol.identity() == DPLMPolicy(pol.model).identity()
    assert pol.identity()["effective_config_sha256"] == digest(pol.identity()["effective_config"])


def test_an_explicit_merged_claim_is_checked_before_a_plain_checkpoint_replaces_the_weights():
    """Reproduced: the load succeeded, the weights changed, and the NEXT ``identity()`` raised a lineage contradiction."""
    state, meta = merged_export()
    holder = make_model(seed=3)
    holder.load_checkpoint_state(state, meta)
    pol = DPLMPolicy(holder, lineage=ModelLineage(adapter_kind="full", merged_from_lora=True))
    plain_state, plain_meta = make_model(seed=3).checkpoint_state()
    before = pol.state_sha256()
    with pytest.raises(ValueError, match="lineage"):
        pol.load_checkpoint_state(plain_state, plain_meta)
    assert pol.state_sha256() == before and pol.lineage.merged_from_lora is True      # refused BEFORE any tensor was copied


# -- lineage preflight and token roles ------------------------------------------------------------------------------------------------------------------------------------

def _unconditioned_merged_holder():
    source = conditioned(None, lora=LORA, seed=3)
    for layer in source.native.lora_modules().values():                                   # a real adapter, so the merge changes weights
        torch.nn.init.normal_(layer.lora_B, std=0.2)
    state, meta = source.merge_lora().checkpoint_state()
    holder = conditioned(None, seed=3)
    holder.load_checkpoint_state(state, meta)
    return holder, meta


def test_a_legacy_v1_file_is_judged_by_what_the_loader_will_keep_not_by_an_export_block_it_ignores():
    """Reproduced: a ``/1`` file carrying an ``export`` block that says merged passed the lineage preflight, the load succeeded and changed the weights
    (the loader discards that block on ``/1``), and the NEXT ``identity()`` raised a lineage contradiction."""
    holder, meta = _unconditioned_merged_holder()
    pol = DPLMPolicy(holder, lineage=ModelLineage(adapter_kind="full", merged_from_lora=True))
    plain_state, plain_meta = conditioned(None, seed=3).checkpoint_state()
    old = legacy_of(plain_meta)
    old["export"] = dict(meta["export"])                      # a /1 file's export block is not read by the loader
    before = pol.state_sha256()
    with pytest.raises(ValueError, match="lineage"):
        pol.load_checkpoint_state(plain_state, old)
    assert pol.state_sha256() == before                       # refused BEFORE any tensor was copied
    assert pol.identity()["lineage"]["merged_from_lora"] is True      # and the policy can still identify itself


def test_the_model_itself_ignores_an_export_block_on_a_historical_v1_file():
    """The rule the policy preflight relies on, pinned at the loader: only a native file of this model's format carries a readable export block."""
    _, meta = _unconditioned_merged_holder()
    plain_state, plain_meta = conditioned(None, seed=3).checkpoint_state()
    old = legacy_of(plain_meta)
    old["export"] = dict(meta["export"])
    receiver = conditioned(None, seed=3)
    assert receiver.export_block_after_load(old) is None and receiver.export_block_after_load(plain_meta) == plain_meta["export"]
    receiver.load_checkpoint_state(plain_state, old)
    assert receiver.export_record is None                                              # the stray block was not adopted


def test_an_ordinary_v1_file_still_loads_into_a_plain_policy_after_the_preflight_rule():
    plain_state, plain_meta = conditioned(None, seed=3).checkpoint_state()
    receiver = conditioned(None, seed=3)
    randomise_tables(receiver, std=0.4, seed=11)
    with torch.no_grad():
        next(iter(receiver.native.parameters())).add_(0.5)                                 # so the load really changes weights
    pol = DPLMPolicy(receiver)
    assert pol.state_sha256() != DPLMPolicy(conditioned(None, seed=3)).state_sha256()
    pol.load_checkpoint_state(plain_state, legacy_of(plain_meta))
    assert pol.state_sha256() == DPLMPolicy(conditioned(None, seed=3)).state_sha256() and pol.lineage.adapter_kind == "none"


@pytest.mark.parametrize("module, name, value", [
    (dplm, "DPLM_CLS_ID", 4), (dplm, "DPLM_EOS_ID", 4), (dplm, "DPLM_MASK_ID", 23),
    (serial, "CANONICAL", tuple("CDEFGHIKLMNPQRSTVWYA")),
], ids=["cls", "eos", "mask", "serializer-canonical-order"])
def test_the_token_roles_and_the_residue_order_the_scorer_reads_are_in_the_identity(module, name, value):
    """Reproduced: each of these module-level tables moved a score while ``identity()`` stayed equal."""
    base = adapted()
    reference, unpatched = DPLMPolicy(base).identity(), score(base)
    with mock.patch.object(module, name, value):
        assert score(base) != pytest.approx(unpatched, abs=1e-6)             # the premise: it really changes what is scored
        assert DPLMPolicy(base).identity()["effective_config_sha256"] != reference["effective_config_sha256"]
    assert DPLMPolicy(base).identity() == reference
