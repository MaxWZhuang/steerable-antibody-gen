"""CUT-11: the native token layout is ONE definition, a required argument, and a recorded, CHECKED property of a model.

``single_eos`` is the Track A layout (``<cls> VH <eos> <cls> VL <eos>``; heavy-only ``<cls> VH <eos>``). ``legacy_double_eos`` is
what the public AbLang-id boundary produces and what every checkpoint trained through it was trained on. The danger the ticket
exists for is silent: a model trained on one layout and scored on the other crashes nowhere. So the expected token rows below are
written out BY HAND (no shared code with the builder), the layout is required wherever it matters, and a checkpoint, a policy
identity and a parity record each say which layout they mean.

Nothing here is evidence about the pretrained 650M weights: qualifying ``single_eos`` against them needs CUT-12's real parity run.
"""
from __future__ import annotations

import copy
import ctypes
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition, ConditionSpec
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import AntibodySequence, parity
from smallAntibodyGen.policies.dplm import DPLMPolicy

from test_dplm_parity_harness import NATIVE, RATIONALE, REFERENCE, TOLERANCE, constructs, model, prespec  # noqa: F401
from test_dplm_policy import LORA, conditioned, make_model, randomise_tables, tiny_config

SINGLE, LEGACY = "single_eos", "legacy_double_eos"
H, L = serial.HEAVY, serial.LIGHT
CLS, EOS = dplm.DPLM_CLS_ID, dplm.DPLM_EOS_ID
SPEC = ConditionSpec(assays=("tA", "tB"))
REQUEST = Condition(family="affinity", bin="high", assay="tA")


def ids(sequence):
    return [dplm.DPLM_RESIDUE_IDS[r] for r in sequence]


def paired(heavy="QVQLVESGGG", light="DIQMTQSPSS", sites=((H, 3), (L, 2))):
    return serial.Construct(heavy, light, tuple(sites), source="t", record_id="p")


def heavy_only(heavy="EVQLVESGGGLVQ", sites=((H, 4), (H, 6))):
    return serial.Construct(heavy, "", tuple(sites), source="t", record_id="h")


# -- the layouts, as written out by hand -----------------------------------------------------------------------------------------------

def expected(construct, layout, masked=()):
    """The tokens, spelled out token by token (no code shared with ``dplm_token_ids``)."""
    def chain(name, sequence):
        return [dplm.DPLM_MASK_ID if (name, i) in masked else dplm.DPLM_RESIDUE_IDS[r] for i, r in enumerate(sequence)]
    heavy = chain(H, construct.heavy)
    if construct.is_heavy_only:
        return tuple([CLS, *heavy, EOS] + ([EOS] if layout == LEGACY else []))
    return tuple([CLS, *heavy, EOS] + ([EOS] if layout == LEGACY else []) + [CLS, *chain(L, construct.light), EOS])


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("make", [paired, heavy_only], ids=["paired", "heavy_only"])
def test_the_native_tokens_are_exactly_the_hand_written_layout(layout, make):
    construct = make()
    assert dplm.dplm_token_ids(construct, token_layout=layout) == expected(construct, layout)
    masked = tuple(construct.sites)
    assert dplm.dplm_token_ids(construct, token_layout=layout, masked_sites=masked) == expected(construct, layout, masked)


def test_the_single_eos_lengths_are_the_ones_the_ticket_names():
    p, h = paired(), heavy_only()
    assert len(dplm.dplm_token_ids(p, token_layout=SINGLE)) == len(p.heavy) + len(p.light) + 4
    assert len(dplm.dplm_token_ids(h, token_layout=SINGLE)) == len(h.heavy) + 2
    assert len(dplm.dplm_token_ids(p, token_layout=LEGACY)) == len(p.heavy) + len(p.light) + 5      # the legacy layout is one longer
    assert len(dplm.dplm_token_ids(h, token_layout=LEGACY)) == len(h.heavy) + 3


@pytest.mark.parametrize("make", [paired, heavy_only], ids=["paired", "heavy_only"])
def test_single_eos_is_the_boundary_conversion_with_exactly_one_eos_removed(make):
    """The legacy layout is the checked claim against ``ablang_to_dplm``; single_eos is that sequence minus the second <eos>."""
    construct = make()
    public = serial.ablang_serialization(construct, masked_sites=construct.sites, order=construct.sites)
    boundary = tuple(dplm.ablang_to_dplm(torch.tensor([list(public.tokens)]))[0].tolist())
    legacy = dplm.dplm_token_ids(construct, token_layout=LEGACY, masked_sites=construct.sites)
    single = dplm.dplm_token_ids(construct, token_layout=SINGLE, masked_sites=construct.sites)
    assert boundary == legacy
    second_eos = len(construct.heavy) + 2
    assert legacy[second_eos] == EOS and legacy[:second_eos] + legacy[second_eos + 1:] == single


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("make", [paired, heavy_only], ids=["paired", "heavy_only"])
def test_every_site_position_holds_that_sites_residue(layout, make):
    construct = make()
    tokens, positions = dplm.dplm_token_ids(construct, token_layout=layout), dplm.dplm_positions(construct, token_layout=layout)
    for site in construct.sites:
        assert tokens[positions[site]] == dplm.DPLM_RESIDUE_IDS[construct.residue_at(site)]
    if layout == LEGACY:
        assert positions == serial.ablang_positions(construct)                    # the legacy positions ARE the AbLang positions


def test_single_eos_shifts_only_the_light_positions_and_by_exactly_one():
    construct = paired(sites=((H, 3), (H, 5), (L, 0), (L, 2)))
    single, legacy = (dplm.dplm_positions(construct, token_layout=layout) for layout in (SINGLE, LEGACY))
    for site in construct.sites:
        assert single[site] == legacy[site] - (1 if site[0] == L else 0)
    assert single[(L, 0)] == len(construct.heavy) + 3                              # <cls> VH <eos> <cls>, then the first light residue


# -- the layout is REQUIRED and checked --------------------------------------------------------------------------------------------------

def test_the_layout_is_required_by_every_builder_and_nothing_is_defaulted():
    construct = paired()
    for call in (lambda: dplm.dplm_token_ids(construct), lambda: dplm.dplm_positions(construct),
                 lambda: dplm.dplm_serialization(construct), lambda: parity.build_inputs(constructs(), seed=1)):
        with pytest.raises(TypeError, match="token_layout"):
            call()


@pytest.mark.parametrize("bad", ["double_eos", "SINGLE_EOS", "", None, 1, ["single_eos"], ("single_eos",)])
def test_an_unknown_layout_is_refused_by_every_builder(bad):
    construct = paired()
    for call in (lambda: dplm.dplm_token_ids(construct, token_layout=bad), lambda: dplm.dplm_positions(construct, token_layout=bad),
                 lambda: dplm.dplm_serialization(construct, token_layout=bad)):
        with pytest.raises(ValueError, match="token_layout must be one of"):
            call()


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("make", [paired, heavy_only], ids=["paired", "heavy_only"])
def test_the_position_budget_is_exact_for_both_layouts(layout, make):
    """Equality fits, one position over raises, and nothing is truncated."""
    construct = make()
    needed = len(expected(construct, layout))
    view = dplm.dplm_serialization(construct, token_layout=layout, max_positions=needed)
    assert len(view.tokens) == needed and view.token_layout == layout
    with pytest.raises(ValueError, match="positions, budget"):
        dplm.dplm_serialization(construct, token_layout=layout, max_positions=needed - 1)


# -- the policy: the model's layout, the exact wire format, the exact budget --------------------------------------------------------------

def single_policy(seed=1, **kwargs):
    model = conditioned(SPEC, seed=seed, token_layout=SINGLE)
    randomise_tables(model, std=0.4, seed=7)
    return DPLMPolicy(model, **kwargs)


def requested(seq):
    return dataclasses.replace(seq, condition=REQUEST)


PAIRED_SEQ = AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2)))
HEAVY_SEQ = AntibodySequence("EVQLVESGGGLVQ", None, edit_sites=((H, 4), (H, 6)))


def hand_scored(policy, seq):
    """The independent oracle: tokens written out by hand, the model's own native forward, no code shared with the builder."""
    model = policy.model.eval()
    heavy = ids(seq.heavy)
    total = 0.0
    for chain, index in seq.edit_sites:
        rows = [list(row) for row in [[CLS, *heavy, EOS] + ([CLS, *ids(seq.light), EOS] if seq.light else [])]]
        offset = (1 if chain == H else len(heavy) + 3)
        rows[0][offset + index] = dplm.DPLM_MASK_ID
        with torch.no_grad():
            logits = model.logits_native_ids(torch.tensor(rows), condition_indices=torch.tensor([model.condition_spec.encode(REQUEST)]))
        at_slot = logits[0, offset + index][list(dplm.DPLM_CANONICAL_IDS)]
        residue = (seq.heavy if chain == H else seq.light)[index]
        total += float(torch.log_softmax(at_slot.float(), dim=-1)[dplm.canonical_index(residue)])
    return total


@pytest.mark.parametrize("seq", [PAIRED_SEQ, HEAVY_SEQ], ids=["paired", "heavy_only"])
def test_the_policy_feeds_the_model_the_exact_single_eos_tokens_and_scores_what_the_hand_oracle_scores(seq):
    policy = single_policy()
    seen = []
    real = policy.model.logits_native_ids

    def spy(tokens, **kwargs):
        seen.append(tokens.clone())
        return real(tokens, **kwargs)

    policy.model.logits_native_ids = spy
    score = policy.score_sequences([requested(seq)]).values[0]
    construct = serial.Construct(seq.heavy, seq.light or "", seq.edit_sites, source="t", record_id="x")
    want = torch.tensor([expected(construct, SINGLE, masked=(site,)) for site in construct.sites])
    assert torch.equal(seen[0], want)                                             # the wire format: no double <eos> reaches the model
    assert score == pytest.approx(hand_scored(policy, requested(seq)), abs=1e-5)


@pytest.mark.parametrize("seq,plus", [(PAIRED_SEQ, 4), (HEAVY_SEQ, 2)], ids=["paired", "heavy_only"])
def test_the_policy_budget_is_exactly_the_single_eos_length(seq, plus):
    needed = len(seq.heavy) + len(seq.light or "") + plus
    single_policy(max_positions=needed).score_sequences([requested(seq)])           # fits at equality
    with pytest.raises(ValueError, match="positions, budget"):
        single_policy(max_positions=needed - 1).score_sequences([requested(seq)])


def test_the_policy_identity_names_the_layout_so_two_layouts_over_the_same_weights_are_two_identities():
    single, legacy = single_policy(), DPLMPolicy(conditioned(SPEC, seed=1))
    randomise_tables(legacy.model, std=0.4, seed=7)
    assert single.state_sha256() == legacy.state_sha256()                           # the weights are byte-identical...
    assert single.identity()["token_layout"] == SINGLE and legacy.identity()["token_layout"] == LEGACY
    assert single.identity() != legacy.identity()                                   # ...but they score differently, so they differ
    assert single.token_layout == single.model.token_layout                         # the policy has no layout of its own


def test_the_two_layouts_really_do_score_differently_over_the_same_weights():
    single, legacy = single_policy(), DPLMPolicy(conditioned(SPEC, seed=1))
    randomise_tables(legacy.model, std=0.4, seed=7)
    a, b = (p.score_sequences([requested(PAIRED_SEQ)]).values[0] for p in (single, legacy))
    assert a != pytest.approx(b, abs=1e-6)


# -- the model and its checkpoints ----------------------------------------------------------------------------------------------------------

def test_the_model_requires_a_valid_layout():
    native = dplm.NativeDPLM.random_init(tiny_config(), seed=1, std=0.3)
    with pytest.raises(TypeError, match="token_layout"):
        dplm.ConditionedDPLM(native, SPEC)
    for bad in ("double_eos", None, 3):
        with pytest.raises(ValueError, match="token_layout must be one of"):
            dplm.ConditionedDPLM(native, SPEC, token_layout=bad)


@pytest.mark.parametrize("lora", [None, LORA], ids=["full", "lora"])
@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_every_checkpoint_records_the_layout_and_reloads_into_the_same_layout(layout, lora):
    source = make_model(lora=lora, token_layout=layout)
    state, meta = source.checkpoint_state()
    assert meta["token_layout"] == layout
    receiver = make_model(lora=lora, token_layout=layout)
    receiver.load_checkpoint_state(state, meta)


def test_a_layout_recorded_by_the_checkpoint_that_the_model_does_not_share_is_refused_before_anything_is_copied():
    for saved, receiving in ((SINGLE, LEGACY), (LEGACY, SINGLE)):
        state, meta = make_model(token_layout=saved).checkpoint_state()
        receiver = make_model(token_layout=receiving, seed=1)
        before = {key: value.detach().clone() for key, value in receiver.state_dict().items()}
        with pytest.raises(ValueError, match=f"written for the '{saved}' token layout"):
            receiver.load_checkpoint_state({key: value + 1 for key, value in state.items()}, meta)
        assert all(torch.equal(before[key], value) for key, value in receiver.state_dict().items())      # untouched


def test_a_checkpoint_with_no_layout_key_is_legacy_never_unknown_and_never_skipped():
    state, meta = make_model(token_layout=LEGACY).checkpoint_state()
    del meta["token_layout"]                                                           # written before the field existed
    make_model(token_layout=LEGACY).load_checkpoint_state(state, meta)               # a legacy model takes it
    with pytest.raises(ValueError, match="written for the 'legacy_double_eos' token layout"):
        make_model(token_layout=SINGLE).load_checkpoint_state(state, meta)           # a single_eos model must not


@pytest.mark.parametrize("bad", [None, "double_eos", 3, ["single_eos"]], ids=["none", "unknown", "number", "list"])
def test_a_recorded_layout_that_is_not_a_layout_is_malformed_not_legacy(bad):
    state, meta = make_model(token_layout=LEGACY).checkpoint_state()
    meta["token_layout"] = bad
    with pytest.raises(ValueError, match="not one of"):
        make_model(token_layout=LEGACY).load_checkpoint_state(state, meta)


def test_the_layout_survives_cloning_and_merging():
    model = make_model(lora=LORA, token_layout=SINGLE)
    assert model.frozen_reference().token_layout == SINGLE
    merged = model.merge_lora()
    assert merged.token_layout == SINGLE and merged.checkpoint_state()[1]["token_layout"] == SINGLE


@pytest.mark.parametrize("method,arguments", [
    ("canonical_log_probs", lambda m: ([[0, 4, 22]], [[1]])),
    ("representation", lambda m: ([[0, 4, 22]],)),
    ("diffusion_loss", lambda m: ([[0, 4, 5, 22]],)),
    ("iterative_decode", lambda m: ([[0, 23, 22]], [[1]])),
    ("native_parity", lambda m: ([[0, 4, 22]],)),
    ("lora_noop_parity", lambda m: ([[0, 4, 22]],)),
    ("reference_parity", lambda m: (m, [[0, 4, 22]])),
])
def test_a_single_eos_model_refuses_every_public_id_method_and_a_legacy_model_does_not(method, arguments):
    """The public AbLang-id path IS the legacy layout; it must never run a model declared otherwise."""
    single = make_model(lora=LORA, token_layout=SINGLE)                              # a LoRA model: every one of these methods applies to it
    args = [torch.tensor(a) if isinstance(a, list) else a for a in arguments(single)]
    kwargs = {"rng": np.random.default_rng(0)} if method == "diffusion_loss" else {}
    with pytest.raises(ValueError, match="public AbLang-id methods"):
        getattr(single, method)(*args, **kwargs)
    legacy = make_model(lora=LORA, token_layout=LEGACY)                                # control: the same call on a legacy model gets past the guard
    args = [torch.tensor(a) if isinstance(a, list) else a for a in arguments(legacy)]
    try:
        getattr(legacy, method)(*args, **kwargs)
    except ValueError as error:
        assert "public AbLang-id methods" not in str(error)


def test_a_single_eos_model_still_answers_the_native_id_methods():
    model = make_model(token_layout=SINGLE)
    tokens = torch.tensor([list(expected(paired(), SINGLE))])
    assert model.logits_native_ids(tokens).shape[:2] == tokens.shape


# -- the parity record states the layout it ran ---------------------------------------------------------------------------------------------

def test_a_parity_prespecification_requires_and_validates_its_layout(tmp_path):
    with pytest.raises(TypeError, match="token_layout"):
        parity.prespecify(tmp_path / "a.json", native=NATIVE, reference=REFERENCE, backend="b", dtype="fp32", device="cpu",
                          tolerance=TOLERANCE, rationale=RATIONALE)
    with pytest.raises(ValueError, match="token_layout must be one of"):
        prespec(tmp_path / "b.json", token_layout="double_eos")
    assert prespec(tmp_path / "c.json", token_layout=SINGLE)["token_layout"] == SINGLE


def test_the_layout_is_part_of_what_the_prespecification_digest_covers(tmp_path):
    prespec(tmp_path / "s.json", token_layout=SINGLE)
    document = json.loads((tmp_path / "s.json").read_text())
    document["token_layout"] = LEGACY                                                  # edited after it was written
    (tmp_path / "s.json").write_text(json.dumps(document))
    with pytest.raises(ValueError, match="edited after it was written"):
        parity.load_prespecification(tmp_path / "s.json")


def test_a_prespecification_that_predates_the_layout_is_refused_and_never_defaulted(tmp_path):
    document = prespec(tmp_path / "p.json", token_layout=SINGLE)
    body = {k: v for k, v in document.items() if k not in ("sha256", "token_layout")}
    old = {**body, "sha256": parity._digest(body)}                                   # a self-consistent file written before the field
    (tmp_path / "old.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="predates the field"):
        parity.load_prespecification(tmp_path / "old.json")
    with pytest.raises(ValueError, match="predates the field"):
        parity.run_parity(tmp_path / "old.json", lambda ids: {}, None, constructs(), output=tmp_path / "r.json")


def test_the_legacy_layout_is_a_compatibility_layout_and_cannot_be_qualified_for_parity(tmp_path):
    """CUT-11: legacy double-<eos> is isolated to the legacy ablang_to_dplm compatibility path; a Track A qualification record is single_eos."""
    with pytest.raises(ValueError, match="compatibility"):
        prespec(tmp_path / "a.json", token_layout=LEGACY)
    document = prespec(tmp_path / "ok.json", token_layout=SINGLE)
    body = {k: v for k, v in document.items() if k != "sha256"}
    body["token_layout"] = LEGACY
    (tmp_path / "hand.json").write_text(json.dumps({**body, "sha256": parity._digest(body)}))     # a self-consistent file naming legacy
    with pytest.raises(ValueError, match="compatibility"):
        parity.load_prespecification(tmp_path / "hand.json")
    assert parity.QUALIFIABLE_TOKEN_LAYOUTS == (SINGLE,)


def test_a_self_consistent_prespecification_that_names_no_real_layout_is_refused(tmp_path):
    document = prespec(tmp_path / "p.json", token_layout=SINGLE)
    body = {k: v for k, v in document.items() if k != "sha256"}
    body["token_layout"] = "double_eos"
    (tmp_path / "bad.json").write_text(json.dumps({**body, "sha256": parity._digest(body)}))   # digest recomputed: only the value is wrong
    with pytest.raises(ValueError, match="token_layout must be one of"):
        parity.load_prespecification(tmp_path / "bad.json")


@pytest.mark.parametrize("layout", [SINGLE])
def test_run_parity_builds_every_input_in_the_prespecified_layout_and_the_report_says_so(tmp_path, layout, model):
    path = tmp_path / "spec.json"
    prespec(path, token_layout=layout)
    items = constructs()
    seen = []

    recording = copy.deepcopy(model)                                                  # a real native whose encoder only records the ids it is handed

    def forward(ids, **kwargs):
        seen.append(ids.clone())
        return {"last_hidden_state": torch.zeros(*ids.shape, 32), "logits": torch.zeros(*ids.shape, dplm.DPLM_VOCAB_SIZE)}

    recording.forward = forward

    def reference(ids):
        return {"hidden": torch.zeros(*ids.shape, 32), "logits": torch.zeros(*ids.shape, dplm.DPLM_VOCAB_SIZE)}

    report = parity.run_parity(path, parity.native_forward(recording), reference, items, output=tmp_path / "report.json")
    assert report["token_layout"] == layout and json.loads((tmp_path / "report.json").read_text())["token_layout"] == layout
    lengths = [len(dplm.dplm_token_ids(c, token_layout=layout)) for c in items]
    assert all(batch.shape[1] == max(lengths) for batch in seen)                    # both the fraction cases AND the all-token case
    adversarial = seen[-1]                                                            # the all-nonpadding case masks EVERY token of EACH row
    for row, length in zip(adversarial, lengths):
        assert int(row.ne(dplm.DPLM_PAD_ID).sum()) == length and bool((row[:length] == dplm.DPLM_MASK_ID).all())


def test_the_two_layouts_give_inputs_of_different_lengths_through_the_harness():
    single = parity.build_inputs(constructs(), seed=3, token_layout=SINGLE)
    legacy = parity.build_inputs(constructs(), seed=3, token_layout=LEGACY)
    for a, b in zip(single, legacy):
        assert b["lengths"] == [length + 1 for length in a["lengths"]]              # every row is exactly one <eos> shorter


def test_the_parity_command_line_requires_a_layout():
    import importlib.util
    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location("dplm_parity_script", root / "scripts" / "dplm_parity.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    required = ["prespecify", "--output", "x.json", "--checkpoint-revision", "a", "--tokenizer-revision", "b", "--implementation", "c",
                "--reference-name", "d", "--reference-implementation", "e", "--reference-revision", "f", "--backend", "g", "--dtype", "h",
                "--device", "i", "--rationale", "j", "--tol-hidden", "1e-5", "--tol-logits", "1e-5"]
    with pytest.raises(SystemExit):
        script.build_parser().parse_args(required)
    assert script.build_parser().parse_args(required + ["--token-layout", SINGLE]).token_layout == SINGLE
    with pytest.raises(SystemExit):
        script.build_parser().parse_args(required + ["--token-layout", "double_eos"])
    with pytest.raises(SystemExit):                                                       # legacy is a compatibility layout, never qualifiable
        script.build_parser().parse_args(required + ["--token-layout", LEGACY])


# -- the layout cannot be relabelled, a historical format cannot claim it, the training boundary enforces it ---------------

def test_the_models_layout_is_read_only_so_a_loaded_checkpoint_cannot_be_relabelled_without_a_load():
    """Reproduced: after loading a legacy checkpoint, ``model.token_layout = 'single_eos'`` changed the SAME candidate's score, its
    identity and its next checkpoint, with no weights changed."""
    model = conditioned(SPEC, token_layout=LEGACY)
    with pytest.raises(AttributeError):
        model.token_layout = SINGLE
    assert model.token_layout == LEGACY
    assert make_model(token_layout=SINGLE).frozen_reference().token_layout == SINGLE       # cloning still carries it


def test_a_historical_v1_checkpoint_cannot_claim_single_eos_because_it_predates_the_field():
    legacy_state, legacy_meta = make_model(token_layout=LEGACY).checkpoint_state()
    v1 = {**legacy_meta, "format": dplm.FORMAT_FULL_V1, "token_layout": SINGLE}              # a /1 file that names single_eos
    with pytest.raises(ValueError, match="predates the token_layout field"):
        make_model(token_layout=SINGLE).load_checkpoint_state(legacy_state, v1)


def test_a_positive_int_is_not_a_numpy_time_delta():
    for bad in (np.timedelta64(12, "ns"), np.timedelta64(12, "D"), np.bool_(True)):
        assert dplm._positive_int(bad) is None
    assert dplm._positive_int(np.int64(12)) == 12


def unmasked_rows(*constructs):
    return torch.tensor([serial.ablang_token_ids(item, masked_sites=()) for item in constructs])


def test_the_training_boundary_accepts_canonical_public_rows_of_both_shapes():
    model = make_model(token_layout=LEGACY)
    for rows in (unmasked_rows(paired(), paired("EVQLVESGGG", "DIQMTQSPSA")),            # equal lengths, so they stack
                 unmasked_rows(heavy_only(), heavy_only("QVQLVESGGGLVK"))):
        model.diffusion_loss(rows, rng=np.random.default_rng(0))


def test_the_training_boundary_accepts_trailing_padding_and_nothing_else_after_the_closing_eos():
    model = make_model(token_layout=LEGACY)
    short, long = serial.ablang_token_ids(paired(), masked_sites=()), serial.ablang_token_ids(paired("QVQLVESGGGLVQ", "DIQMTQSPSSLSA"), masked_sites=())
    padded = torch.tensor([list(short) + [serial.ABLANG_PAD_ID] * (len(long) - len(short)), list(long)])
    model.diffusion_loss(padded, rng=np.random.default_rng(0))                       # a padded batch is how real batches arrive


@pytest.mark.parametrize("name,damage", [
    ("separator_removed", lambda row: [t for t in row if t != serial.ABLANG_SEP_ID]),
    ("separator_doubled", lambda row: row[:row.index(serial.ABLANG_SEP_ID) + 1] + [serial.ABLANG_SEP_ID] + row[row.index(serial.ABLANG_SEP_ID) + 1:]),
    ("no_leading_cls", lambda row: row[1:]),
    ("no_closing_eos", lambda row: row[:-1]),
    ("pad_in_the_middle", lambda row: row[:4] + [serial.ABLANG_PAD_ID] + row[4:]),
    ("light_chain_cls_dropped", lambda row: row[:row.index(serial.ABLANG_SEP_ID) + 1] + row[row.index(serial.ABLANG_SEP_ID) + 2:]),
    ("empty_heavy_chain", lambda row: [serial.ABLANG_START_ID, serial.ABLANG_END_ID] + row[row.index(serial.ABLANG_SEP_ID):]),
    ("empty_light_chain", lambda row: row[:row.index(serial.ABLANG_SEP_ID) + 1] + [serial.ABLANG_START_ID, serial.ABLANG_END_ID]),
])
def test_the_training_boundary_refuses_a_row_that_is_not_the_legacy_layout(name, damage):
    """Reproduced: with the separator removed, ``_public`` translated the row to the exact single_eos native row, training ran, and the
    next checkpoint still said legacy. The tag is a declaration; the training API now enforces what it declares."""
    model = make_model(token_layout=LEGACY)
    good = serial.ablang_token_ids(paired(), masked_sites=())
    row = torch.tensor([damage(list(good))])
    with pytest.raises(ValueError, match="legacy"):
        model.diffusion_loss(row, rng=np.random.default_rng(0))


def test_a_v1_checkpoint_claiming_single_eos_is_not_migratable_even_with_valid_evidence():
    """Reproduced: direct loading refused the claim, but qualification passed it as ``migratable`` and migration copied the tag into /2."""
    state, meta = make_model(token_layout=LEGACY).checkpoint_state()
    v1 = {**meta, "format": dplm.FORMAT_FULL_V1, "token_layout": SINGLE}
    evidence = {"schema": dplm.MAPPING_EVIDENCE_SCHEMA, "source": "an independent freeze of the mapping",
                "checkpoint_state_sha256": dplm.state_tensors_digest(state), "condition_vocabulary": meta["condition_vocabulary"]}
    verdict = dplm.qualify_legacy_checkpoint(state, v1, evidence=evidence)
    assert verdict["status"] == "unsupported_for_named_requests" and "token_layout" in verdict["reason"]
    honest = dplm.qualify_legacy_checkpoint(state, {**meta, "format": dplm.FORMAT_FULL_V1}, evidence=evidence)
    assert honest["status"] == "migratable"                                              # the same file with NO layout claim does migrate


# ======================================================================================================================================
# O2: ``ConditionedDPLM.diffusion_loss_native_ids`` -- the diffusion objective on CLEAN NATIVE ids in the model's own layout
#
# Requirement: a ``single_eos`` (or ``legacy_double_eos``) model is trained on native rows that FULLY match its declared layout, with the
# same uniform-corruption objective as the public ``diffusion_loss`` (sum over corrupted positions of weight(t) x -log p(true residue),
# renormalised over the twenty canonical residues, divided by the batch's corrupted-position count). The five groups below are: (1) the
# input boundary and the ORDER of refusals, (2) a hand-computed loss and the full logit gradient, (3) a real model with and without
# activation checkpointing, (4) zero active targets, (5) bit-exact equivalence with the public path. Every expected number is worked by
# hand in the comments. Nothing here says anything about the pretrained weights or about biology: these are objective MECHANICS on a
# tiny random CPU trunk (dropout 0), the same standard as the rest of this suite.
# ======================================================================================================================================

CANONICAL_LETTERS = "ACDEFGHIKLMNPQRSTVWY"
CANONICAL_COLUMNS = [dplm.DPLM_VOCAB.index(aa) for aa in CANONICAL_LETTERS]       # the twenty residues' logit columns, from the vocabulary order
COND = torch.tensor([[0, 0, 0], [1, 2, 1]], dtype=torch.long)                    # two DISTINCT rows in every table (3 families, 4 bins, 3 assays)

# Clean native rows, written token by token. ids: <cls> 0, <pad> 1, <eos> 2; residues A 5, C 23, D 13, W 22, Y 19.
ROWS = {
    SINGLE: {"paired": [0, 5, 23, 2, 0, 22, 2],                                   # <cls> A C <eos> <cls> W <eos>
             "heavy_only": [0, 13, 19, 2, 1, 1, 1],                               # <cls> D Y <eos> <pad> <pad> <pad>
             "heavy_only_unpadded": [0, 13, 19, 2]},                              # <cls> D Y <eos>
    LEGACY: {"paired": [0, 5, 23, 2, 2, 0, 22, 2],                                # <cls> A C <eos> <eos> <cls> W <eos>
             "heavy_only": [0, 13, 19, 2, 2, 1, 1, 1],                            # <cls> D Y <eos> <eos> <pad> <pad> <pad>
             "heavy_only_unpadded": [0, 13, 19, 2, 2]},                           # <cls> D Y <eos> <eos>
}
FORMS = ("paired", "heavy_only", "heavy_only_unpadded")
# A longer paired row to damage: <cls> A C D <eos> [<eos>] <cls> W Y <eos>; the index of one heavy (C) and one light (Y) residue in it.
GOOD = {SINGLE: [0, 5, 23, 13, 2, 0, 22, 19, 2], LEGACY: [0, 5, 23, 13, 2, 2, 0, 22, 19, 2]}
RESIDUE_AT = {SINGLE: {"heavy": 2, "light": 7}, LEGACY: {"heavy": 2, "light": 8}}
# Every id that is not <cls>/<pad>/<eos>/one of the twenty residues, by the name the vocabulary gives it (33 and up, and negatives, are not ids).
BAD_IDS = {"unk": 3, "X": 24, "B": 25, "U": 26, "Z": 27, "O": 28, "dot": 29, "dash": 30, "null_1": 31, "mask": 32,
           "first_out_of_range": 33, "far_out_of_range": 1000, "negative": -1}
# Structurally damaged versions of a paired row, hand-written for each layout. Each is invalid for its OWN layout's grammar.
STRUCTURAL = {
    SINGLE: {
        "missing_leading_cls": [5, 23, 2, 0, 22, 2],
        "missing_heavy_eos": [0, 5, 23, 0, 22, 2],
        "missing_closing_eos": [0, 5, 23, 2, 0, 22],
        "double_eos_between_chains": [0, 5, 23, 2, 2, 0, 22, 2],
        "extra_trailing_eos": [0, 5, 23, 2, 0, 22, 2, 2],
        "empty_heavy_chain": [0, 2, 0, 22, 2],
        "empty_light_chain": [0, 5, 23, 2, 0, 2],
        "light_cls_dropped": [0, 5, 23, 2, 22, 2],
        "third_chain": [0, 5, 23, 2, 0, 22, 2, 0, 19, 2],
        "all_pad": [1, 1, 1, 1, 1, 1, 1],
        "pad_inside_heavy_chain": [0, 5, 1, 23, 2, 0, 22, 2],
        "pad_between_chains": [0, 5, 23, 2, 1, 0, 22, 2],
        "leading_pad": [1, 0, 5, 23, 2, 0, 22, 2],
        "residue_after_trailing_pad": [0, 5, 23, 2, 0, 22, 2, 1, 5],
        "cls_inside_chain": [0, 5, 0, 23, 2],
        "eos_inside_chain": [0, 5, 2, 23, 2],
        "heavy_only_without_eos": [0, 13, 19, 1, 1, 1],
        "lone_cls": [0],
        "no_delimiters": [5, 23, 13],
    },
    LEGACY: {
        "missing_leading_cls": [5, 23, 2, 2, 0, 22, 2],
        "single_eos_between_chains": [0, 5, 23, 2, 0, 22, 2],
        "triple_eos_between_chains": [0, 5, 23, 2, 2, 2, 0, 22, 2],
        "missing_closing_eos": [0, 5, 23, 2, 2, 0, 22],
        "extra_trailing_eos": [0, 5, 23, 2, 2, 0, 22, 2, 2],
        "empty_heavy_chain": [0, 2, 2, 0, 22, 2],
        "empty_light_chain": [0, 5, 23, 2, 2, 0, 2],
        "light_cls_dropped": [0, 5, 23, 2, 2, 22, 2],
        "third_chain": [0, 5, 23, 2, 2, 0, 22, 2, 0, 19, 2],
        "all_pad": [1, 1, 1, 1, 1, 1, 1, 1],
        "pad_inside_heavy_chain": [0, 5, 1, 23, 2, 2, 0, 22, 2],
        "pad_between_the_two_eos": [0, 5, 23, 2, 1, 2, 0, 22, 2],
        "pad_between_chains": [0, 5, 23, 2, 2, 1, 0, 22, 2],
        "leading_pad": [1, 0, 5, 23, 2, 2, 0, 22, 2],
        "residue_after_trailing_pad": [0, 5, 23, 2, 2, 0, 22, 2, 1, 5],
        "cls_inside_chain": [0, 5, 0, 23, 2, 2],
        "heavy_only_with_one_eos": [0, 13, 19, 2, 1, 1, 1],
        "lone_cls": [0],
        "no_delimiters": [5, 23, 13],
    },
}


def native_model(layout, *, lora=None, conditioned_model=False, checkpointing=False, weighting="constant", timesteps=4, seed=1):
    """A tiny REAL model on CPU in fp32 with dropout 0. ``conditioned_model=False`` is a model that has no condition tables at all.

    The construction is seeded (LoRA's A factors and the condition tables draw from the process-wide Torch CPU generator), and it runs
    inside ``fork_rng`` so that seeding is scoped: the caller's CPU RNG state is byte-identical before and after (``devices=[]``: no CUDA)."""
    with torch.device("cpu"), torch.random.fork_rng(devices=[]):
        native = dplm.NativeDPLM.random_init(tiny_config(), seed=seed, std=0.3)
        torch.default_generator.manual_seed(seed)
        model = dplm.ConditionedDPLM(native, SPEC if conditioned_model else None, token_layout=layout, lora=lora,
                                     activation_checkpointing=checkpointing,
                                     diffusion={"num_timesteps": timesteps, "weighting": weighting, "decode_steps": 3})
    assert model._device().type == "cpu"                                              # these tests state their device; none selects CUDA
    return model


def perturb_adapters(model, *, seed):
    """Nonzero LoRA B. A fresh adapter is an exact no-op, and with B = 0 every A gradient is exactly zero (hiding a lost A gradient)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for module in model.native.lora_modules().values():
            module.lora_B.copy_(torch.randn(module.lora_B.shape, generator=generator) * 0.2)


def stacked(*rows):
    """A rectangular batch: each row right-padded with ``<pad>`` (1) to the longest. Right padding cannot make an invalid row valid."""
    width = max(len(row) for row in rows)
    return [list(row) + [1] * (width - len(row)) for row in rows]


def raw(tensor):
    return tensor.detach().cpu().contiguous().numpy().tobytes()


class UntouchedRng:
    """A generator that fails the test the moment anything draws from it: a refusal must come BEFORE the generator is consumed."""

    def integers(self, *args, **kwargs):
        raise AssertionError("rng.integers was drawn from before the batch was validated")

    def random(self, *args, **kwargs):
        raise AssertionError("rng.random was drawn from before the batch was validated")


class RecordingDraws:
    """A numpy-``Generator`` double: replays fixed timesteps and uniforms and records the ORDER of its two draws (``FixedDraws`` compatible)."""

    def __init__(self, timesteps, uniform, *, num_timesteps):
        self.timesteps, self.uniform, self.num_timesteps, self.calls = np.array(timesteps), np.array(uniform, dtype=np.float64), num_timesteps, []

    def integers(self, low, high, size):
        assert (low, high, size) == (1, self.num_timesteps + 1, len(self.timesteps))
        self.calls.append("integers")
        return self.timesteps.copy()

    def random(self, shape):
        assert shape == self.uniform.shape
        self.calls.append("random")
        return self.uniform.copy()


def forbid_forward(monkeypatch, model):
    """Make any forward fail loudly, so a refusal that only happens AFTER the trunk ran cannot pass."""
    def boom(*args, **kwargs):
        raise AssertionError("the trunk ran on a batch that was never validated")
    monkeypatch.setattr(model, "forward_native_ids", boom)
    monkeypatch.setattr(model, "logits_native_ids", boom)


def assert_second_row_refused(monkeypatch, layout, damaged):
    """A valid row first and ``damaged`` second: a ``ValueError`` naming Row 1 and the declared layout, with rng and trunk untouched."""
    dplm._require_native_layout_rows(stacked(GOOD[layout], GOOD[layout]), token_layout=layout)      # positive control: row 0 is fine
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError) as caught:
        model.diffusion_loss_native_ids(stacked(GOOD[layout], damaged), rng=UntouchedRng())
    message = str(caught.value)
    assert "Row 1 " in message and repr(layout) in message and "Row 0 " not in message


@pytest.mark.parametrize("lora", [None, LORA], ids=["full_ft", "lora"])
@pytest.mark.parametrize("conditioned_model", [False, True], ids=["unconditioned", "conditioned"])
def test_building_the_fixture_model_leaves_the_process_wide_torch_rng_state_untouched(lora, conditioned_model):
    """The fixture seeds its own construction, so it must not move, or depend on, the ambient CPU generator (one test must not change the
    draws of the next)."""
    with torch.random.fork_rng(devices=[]):                                         # scopes THIS test's own seeding as well
        torch.default_generator.manual_seed(1234)
        before = torch.random.get_rng_state()
        first = native_model(SINGLE, lora=lora, conditioned_model=conditioned_model)
        assert torch.equal(torch.random.get_rng_state(), before)                    # byte-identical CPU generator state afterwards
        torch.default_generator.manual_seed(98765)                                  # a different ambient state ...
        second = native_model(SINGLE, lora=lora, conditioned_model=conditioned_model)
        assert first.state_dict().keys() == second.state_dict().keys()
        assert all(torch.equal(value, second.state_dict()[name]) for name, value in first.state_dict().items())      # ... same model
        torch.default_generator.manual_seed(1)                                      # control: the seeding the fixture performs DOES move the state
        assert not torch.equal(torch.random.get_rng_state(), before)


# -- 1. boundary and refusal order -------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_the_native_boundary_accepts_paired_and_heavy_only_rows_of_the_matching_layout_unchanged(layout):
    """Contract: a complete row of the declared layout passes and reaches the loss as the very ids given (nothing translated)."""
    model = native_model(layout)
    rows = ROWS[layout]
    for batch in (stacked(rows["paired"], rows["heavy_only"]), [rows["paired"]], [rows["heavy_only"]], [rows["heavy_only_unpadded"]]):
        checked = dplm._require_native_layout_rows(batch, token_layout=layout)
        assert checked.dtype == torch.long and checked.tolist() == batch
        loss, diagnostics = model.diffusion_loss_native_ids(batch, rng=np.random.default_rng(0))
        assert loss.dim() == 0 and bool(torch.isfinite(loss)) and diagnostics["num_timesteps"] == 4          # SMOKE: the entry point ran


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("convert", [
    lambda rows: torch.tensor(rows, dtype=torch.int32), lambda rows: torch.tensor(rows, dtype=torch.uint8),
    lambda rows: np.array(rows, dtype=np.int64), lambda rows: np.array(rows, dtype=np.uint8),
    lambda rows: [[np.int64(v) for v in row] for row in rows], lambda rows: tuple(tuple(row) for row in rows), lambda rows: rows,
    lambda rows: memoryview(np.array(rows, dtype=np.int64)), lambda rows: memoryview(np.array(rows, dtype=np.uint8)),
    lambda rows: torch.tensor(rows, dtype=torch.int64).to_sparse(), lambda rows: torch.tensor(rows, dtype=torch.int64).to_sparse_csr()],
    ids=["int32_tensor", "uint8_tensor", "int64_array", "uint8_array", "list_of_numpy_ints", "tuple_of_tuples", "list_of_lists",
         "int64_memoryview", "uint8_memoryview", "sparse_coo_int64_tensor", "sparse_csr_int64_tensor"])
def test_every_integer_container_is_accepted_and_returned_as_one_long_tensor(layout, convert):
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    checked = dplm._require_native_layout_rows(convert(want), token_layout=layout)
    assert checked.dtype == torch.long and checked.tolist() == want


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("convert", [lambda rows: memoryview(np.array(rows, dtype=np.int64)),
                                     lambda rows: torch.tensor(rows, dtype=torch.int64).to_sparse()],
                         ids=["int64_memoryview", "sparse_coo_int64_tensor"])
def test_a_memoryview_or_sparse_batch_trains_exactly_like_the_same_dense_batch(layout, convert):
    """§2 restricts the container only by integer dtype and rectangular shape, so these two valid forms must give the dense batch's loss.
    The sparse form does not store ``<cls>`` (id 0) at all: a densify that dropped or shifted entries would change the rows the loss
    corrupts, so equal loss BYTES (and diagnostics) under the same seeded generator show the very same ids reached the corruption."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    model = native_model(layout)
    dense_loss, dense_diagnostics = model.diffusion_loss_native_ids(torch.tensor(want), rng=np.random.default_rng(3))
    loss, diagnostics = model.diffusion_loss_native_ids(convert(want), rng=np.random.default_rng(3))
    assert raw(loss) == raw(dense_loss) and diagnostics == dense_diagnostics


def assert_reads_and_trains_like_dense(layout, batch, want):
    """``batch`` (any accepted container of the ids ``want``) reaches the corruption as exactly ``want``: the checked rows are ``want``, and the
    loss BYTES and diagnostics equal the dense batch's under the same seeded generator."""
    assert dplm._require_native_layout_rows(batch, token_layout=layout).tolist() == want
    model = native_model(layout)
    dense_loss, dense_diagnostics = model.diffusion_loss_native_ids(torch.tensor(want), rng=np.random.default_rng(3))
    loss, diagnostics = model.diffusion_loss_native_ids(batch, rng=np.random.default_rng(3))
    assert raw(loss) == raw(dense_loss) and diagnostics == dense_diagnostics


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype", [">i4", ">i8", ">u2", ">u8", "<i8"])
def test_an_integer_memoryview_with_an_explicit_byte_order_trains_exactly_like_the_same_dense_batch(layout, dtype):
    """NumPy exports a big-endian array as ``>i``/``>q``/``>H``/``>Q``, which ``memoryview.tolist`` cannot decode. Reading those bytes as the
    host's own order (the plausible wrong implementation) turns id 5 into 83886080 (``>i4``) and is refused, so equal rows prove the
    byte order was honoured. ``<i8`` is the host's own order on a little-endian machine (no prefix is exported), kept as the plain control."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    view = memoryview(np.array(want, dtype=dtype))
    if dtype.startswith(">") and sys.byteorder == "little":
        assert view.format.startswith(">"), f"precondition: this buffer must carry an explicit byte order, got {view.format!r}"
    assert_reads_and_trains_like_dense(layout, view, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_a_little_endian_prefixed_integer_memoryview_is_read_and_a_prefixed_float_one_is_refused(layout):
    """NumPy never exports a ``<`` prefix on a little-endian host but ctypes does (``<i``, ``<d``). Skipped where ctypes exports no such 2-D buffer."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])

    def view_of(ctype):
        width = len(want[0])
        return memoryview((ctype * width * len(want))(*[(ctype * width)(*row) for row in want]))

    integers, floats = view_of(ctypes.c_int32), view_of(ctypes.c_double)
    if not all(view.ndim == 2 and view.format.startswith("<") for view in (integers, floats)):
        pytest.skip(f"this ctypes exports no 2-D '<'-prefixed buffer (got {integers.format!r}, {floats.format!r})")
    assert_reads_and_trains_like_dense(layout, integers, want)
    with pytest.raises(ValueError, match="integer memoryview"):
        dplm._require_native_layout_rows(floats, token_layout=layout)


def nonzero_entries(rows):
    """``(row, column, value)`` for every non-zero id (a sparse tensor does not store ``<cls>`` = 0)."""
    return [(r, c, v) for r, row in enumerate(rows) for c, v in enumerate(row) if v != 0]


def coo_of(dtype_name, entries, size, *, coalesced):
    """A COO tensor of ``dtype_name`` from ``(row, column, value)`` entries, built with NO sparse kernel (``to_sparse``/``coalesce``/``to_dense``
    have no CPU kernel for uint16/32/64): the values are written as same-width signed bits and ``view``-reinterpreted. ``coalesced`` only sets
    the flag, so the entries must already be unique and row-major when it is True."""
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        pytest.skip(f"this torch has no {dtype_name}")
    signed = {"int64": torch.int64, "uint16": torch.int16, "uint32": torch.int32, "uint64": torch.int64}[dtype_name]
    bits = torch.iinfo(signed).bits
    to_bits = lambda value: value - (1 << bits) if value >= (1 << (bits - 1)) else value
    try:
        values = torch.tensor([to_bits(value) for _, _, value in entries], dtype=signed).view(dtype)
        indices = torch.tensor([[row for row, _, _ in entries], [column for _, column, _ in entries]], dtype=torch.int64)
        tensor = torch.sparse_coo_tensor(indices, values, size)
    except (RuntimeError, NotImplementedError, TypeError) as error:                # pragma: no cover - depends on the installed torch
        pytest.skip(f"this torch cannot build a {dtype_name} COO tensor: {error}")
    if coalesced:
        tensor._coalesced_(True)
    assert tensor.layout == torch.sparse_coo and tensor.sparse_dim() == 2 and tensor.dtype == dtype and tensor.is_coalesced() == coalesced
    return tensor


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype_name", ["uint16", "uint32", "uint64"])
def test_a_coalesced_unsigned_coo_batch_trains_exactly_like_the_same_dense_batch(layout, dtype_name):
    """``to_dense`` raises ``NotImplementedError`` on a CPU uint16/32/64 sparse tensor, yet the batch is a valid one: ``<cls>`` (0) is stored
    nowhere, and the reader must still put it back."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    sparse = coo_of(dtype_name, nonzero_entries(want), (len(want), len(want[0])), coalesced=True)
    assert_reads_and_trains_like_dense(layout, sparse, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype_name", ["int64", "uint16", "uint32", "uint64"])
def test_an_uncoalesced_coo_batch_sums_its_duplicate_entries_like_the_dense_batch(layout, dtype_name):
    """Every non-zero id is stored as TWO entries at one coordinate (``v // 2`` and the rest, the two halves kept apart so the tensor is not
    coalesced), and the batch is their sum. Last-write-wins would read ``v - v // 2``; ``indices()``/``values()`` refuse an uncoalesced tensor."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    entries = nonzero_entries(want)
    pieces = [(r, c, v // 2) for r, c, v in entries] + [(r, c, v - v // 2) for r, c, v in entries]
    assert_reads_and_trains_like_dense(layout, coo_of(dtype_name, pieces, (len(want), len(want[0])), coalesced=False), want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype_name,pieces", [("int64", (2**62, 2**62, 2**62, 2**62 + 5)), ("uint64", (2**63, 2**63, 5))],
                         ids=["int64", "uint64"])
def test_duplicate_entries_that_sum_to_an_id_only_modulo_the_dtype_are_refused(layout, dtype_name, pieces, monkeypatch):
    """Row 0 position 1 holds the residue id 5. Stored as ``pieces`` whose exact sum is 2**64 + 5, a sum in the dtype's own wrapping arithmetic
    would read 5 and pass for a valid row; summed exactly it is not an id, so the row is refused before the rng or the trunk is touched."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    assert want[0][1] == 5 and sum(pieces) == 2**64 + 5
    dplm._require_native_layout_rows(want, token_layout=layout)                                 # positive control: the intended batch is valid
    entries = [entry for entry in nonzero_entries(want) if entry[:2] != (0, 1)] + [(0, 1, piece) for piece in pieces]
    sparse = coo_of(dtype_name, entries, (len(want), len(want[0])), coalesced=False)
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match="Row 0 is not a complete"):
        model.diffusion_loss_native_ids(sparse, rng=UntouchedRng())


def hybrid_coo_of(dtype_name, row_entries, size, *, coalesced):
    """A hybrid 1-sparse / 1-dense rank-2 COO tensor (whole-row values) built without sparse CPU kernels."""
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        pytest.skip(f"this torch has no {dtype_name}")
    signed = {"int64": torch.int64, "uint16": torch.int16, "uint32": torch.int32, "uint64": torch.int64}[dtype_name]
    bits = torch.iinfo(signed).bits
    to_bits = lambda value: value - (1 << bits) if value >= (1 << (bits - 1)) else value
    values = torch.tensor([[to_bits(v) for v in row_vals] for _, row_vals in row_entries], dtype=signed).view(dtype)
    indices = torch.tensor([[row_idx for row_idx, _ in row_entries]], dtype=torch.int64)
    tensor = torch.sparse_coo_tensor(indices, values, size)
    if coalesced:
        tensor._coalesced_(True)
    assert tensor.layout == torch.sparse_coo and tensor.sparse_dim() == 1 and tensor.dense_dim() == 1 and tensor.dtype == dtype
    return tensor


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype_name", ["int64", "uint16", "uint32", "uint64"])
@pytest.mark.parametrize("coalesced", [True, False], ids=["coalesced", "uncoalesced"])
def test_a_hybrid_row_coo_batch_trains_exactly_like_the_dense_batch(layout, dtype_name, coalesced):
    """Rank-2 COO with sparse_dim=1, dense_dim=1 stores whole rows and must work for uint16/32/64 without to_dense()."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    if coalesced:
        entries = list(enumerate(want))
    else:
        entries = [(r, [v // 2 for v in row]) for r, row in enumerate(want)] + [
            (r, [v - v // 2 for v in row]) for r, row in enumerate(want)
        ]
    sparse = hybrid_coo_of(dtype_name, entries, (len(want), len(want[0])), coalesced=coalesced)
    assert_reads_and_trains_like_dense(layout, sparse, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_hybrid_coo_duplicate_rows_wrapping_mod_2_64_are_refused(layout, monkeypatch):
    """Duplicate hybrid-COO row entries summing to 2**64 + 5 at position 1 must fail instead of wrapping to token 5."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    width = len(want[0])
    assert want[0][1] == 5
    pieces = (2**62, 2**62, 2**62, 2**62 + 5)
    base_row0 = [0 if c == 1 else v for c, v in enumerate(want[0])]
    row_entries = [(0, base_row0)] + [(0, [piece if c == 1 else 0 for c in range(width)]) for piece in pieces] + [(1, want[1])]
    sparse = hybrid_coo_of("int64", row_entries, (len(want), width), coalesced=False)
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match="Row 0 is not a complete"):
        model.diffusion_loss_native_ids(sparse, rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype_name", ["int64", "uint16", "uint32", "uint64"])
@pytest.mark.parametrize("coalesced", [True, False], ids=["coalesced", "uncoalesced"])
def test_a_zero_sparse_dim_coo_batch_trains_exactly_like_the_dense_batch(layout, dtype_name, coalesced):
    """Rank-2 COO with sparse_dim=0, dense_dim=2 stores whole matrices and must work for uint16/32/64 without to_dense()."""
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        pytest.skip(f"this torch has no {dtype_name}")
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    signed = {"int64": torch.int64, "uint16": torch.int16, "uint32": torch.int32, "uint64": torch.int64}[dtype_name]
    bits = torch.iinfo(signed).bits
    to_bits = lambda value: value - (1 << bits) if value >= (1 << (bits - 1)) else value
    if coalesced:
        mats = [want]
    else:
        mats = [[[v // 2 for v in row] for row in want], [[v - v // 2 for v in row] for row in want]]
    values = torch.tensor([[[to_bits(v) for v in row] for row in mat] for mat in mats], dtype=signed).view(dtype)
    indices = torch.zeros((0, len(mats)), dtype=torch.int64)
    sparse = torch.sparse_coo_tensor(indices, values, (len(want), len(want[0])))
    if coalesced:
        sparse._coalesced_(True)
    assert sparse.layout == torch.sparse_coo and sparse.sparse_dim() == 0 and sparse.dense_dim() == 2 and sparse.dtype == dtype
    assert_reads_and_trains_like_dense(layout, sparse, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("fmt", [">i", "<q"])
@pytest.mark.parametrize("fortran", [False, True], ids=["c_order", "fortran_order"])
def test_prefixed_indirect_suboffsets_memoryview_trains_like_dense(layout, fmt, fortran):
    """Valid 2-D memoryview with explicit byte-order prefix and suboffsets=(0, -1) (which np.asarray rejects with BufferError)."""
    _testbuffer = pytest.importorskip("_testbuffer")

    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    rows_count, cols_count = len(want), len(want[0])
    flags = _testbuffer.ND_PIL | (_testbuffer.ND_FORTRAN if fortran else 0)
    # In Fortran order _testbuffer.ndarray fills column-major from the flat initializer, so supply column-major values to represent `want`.
    flat = [want[r][c] for c in range(cols_count) for r in range(rows_count)] if fortran else [v for row in want for v in row]
    arr = _testbuffer.ndarray(flat, shape=(rows_count, cols_count), format=fmt, flags=flags)
    view = memoryview(arr)
    assert view.suboffsets == (0, -1) and view.format == fmt
    with pytest.raises(BufferError):
        np.asarray(view)                                                                   # proves np.asarray really fails on this view
    assert_reads_and_trains_like_dense(layout, view, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("fmt", [">i", "<q"])
def test_sequence_of_prefixed_1d_memoryview_rows_trains_like_dense(layout, fmt):
    """A tuple of 1-D explicitly prefixed integer memoryviews (where direct iteration raises NotImplementedError) decodes like dense."""
    _testbuffer = pytest.importorskip("_testbuffer")
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    row_views = tuple(memoryview(_testbuffer.ndarray(list(row), shape=(len(row),), format=fmt)) for row in want)
    assert row_views[0].format == fmt
    with pytest.raises(NotImplementedError):
        list(row_views[0])                                                                 # proves direct iteration would fail
    assert_reads_and_trains_like_dense(layout, row_views, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_sequence_of_non_integer_or_2d_memoryview_rows_is_refused(layout, monkeypatch):
    """A list of 1-D pointer ('P') views, a row-1 prefixed float ('>f') view, or a 2-D view must fail with ValueError naming Row and layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    # 1. Pointer-format ('P') 1-D memoryview rows (iterating yields Python ints if format is not checked!)
    pointer_size = np.dtype(np.uintp).itemsize
    pointer_dtype = np.dtype(f"u{pointer_size}")
    pointer_rows = [memoryview(np.array(row, dtype=pointer_dtype).tobytes()).cast("P") for row in want]
    assert pointer_rows[0].format == "P" and isinstance(pointer_rows[0][0], int)
    with pytest.raises(ValueError, match=f"Row 0.*{layout}"):
        model.diffusion_loss_native_ids(pointer_rows, rng=UntouchedRng())
    # 2. Prefixed float ('>f') 1-D memoryview in Row 1 (must raise ValueError, never leak NotImplementedError)
    float_row1 = [memoryview(np.array(want[0], dtype=">i")), memoryview(np.array(want[1], dtype=">f4"))]
    assert float_row1[1].format == ">f"
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids(float_row1, rng=UntouchedRng())
    # 3. 2-D integer memoryview nested inside a list
    nested_2d = [memoryview(np.array(want, dtype=np.int64))]
    with pytest.raises(ValueError, match=f"Row 0.*{layout}"):
        model.diffusion_loss_native_ids(nested_2d, rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_over_width_sparse_coo_is_refused_before_sparse_expansion(layout, monkeypatch):
    """Declared width exceeding max_position_embeddings must fail from shape metadata before _sparse_as_int_lists allocates dense rows."""
    limit = tiny_config().max_position_embeddings
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    monkeypatch.setattr(
        dplm,
        "_sparse_as_int_lists",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("_sparse_as_int_lists must not run on over-width sparse batch")),
    )
    for oversized_width in (limit + 1, 10_000_000):
        sparse = torch.sparse_coo_tensor(
            torch.tensor([[0], [0]], dtype=torch.int64),
            torch.tensor([0], dtype=torch.int64),
            (2, oversized_width),
        )
        with pytest.raises(ValueError, match=f"exceeds the model's {limit} positions") as caught:
            model.diffusion_loss_native_ids(sparse, rng=UntouchedRng())
        assert f"{oversized_width} positions" in str(caught.value) and repr(layout) in str(caught.value)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_out_of_bounds_sparse_coo_coordinate_names_row_and_declared_layout(layout, monkeypatch):
    """A COO tensor whose second row has a column index equal to padded width fails before RNG naming Row 1 and the declared layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    batch, width = len(want), len(want[0])
    entries = nonzero_entries(want) + [(1, width, 5)]
    indices = torch.tensor([[r for r, _, _ in entries], [c for _, c, _ in entries]], dtype=torch.int64)
    values = torch.tensor([v for _, _, v in entries], dtype=torch.int64)
    with torch.sparse.check_sparse_tensor_invariants(False):
        sparse = torch.sparse_coo_tensor(indices, values, (batch, width))
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match=f"{layout}.*Row 1") as caught:
        model.diffusion_loss_native_ids(sparse, rng=UntouchedRng())
    assert f"(1, {width})" in str(caught.value) and f"({batch}, {width})" in str(caught.value)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_compressed_sparse_valid_and_invalid_csr_never_call_to_dense(layout, monkeypatch):
    """CSR/CSC/BSR/BSC batches validate raw indices directly without calling to_dense(), and malformed CSR Row 1 names Row 1 and layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    batch, width = len(want), len(want[0])
    dense = torch.tensor(want, dtype=torch.int64)
    # Build valid CSR/CSC/BSR/BSC BEFORE monkeypatching Tensor.to_dense
    valid_compressed = [dense.to_sparse_csr(), dense.to_sparse_csc(), dense.to_sparse_bsr((1, 1)), dense.to_sparse_bsc((1, 1))]
    # Build malformed CSR with out-of-bounds column == width in Row 1
    row0_cols = [c for c, v in enumerate(want[0]) if v != 0]
    row0_vals = [v for v in want[0] if v != 0]
    row1_cols = [c for c, v in enumerate(want[1]) if v != 0] + [width]
    row1_vals = [v for v in want[1] if v != 0] + [5]
    with torch.sparse.check_sparse_tensor_invariants(False):
        bad_csr = torch.sparse_csr_tensor(
            torch.tensor([0, len(row0_cols), len(row0_cols) + len(row1_cols)], dtype=torch.int64),
            torch.tensor(row0_cols + row1_cols, dtype=torch.int64),
            torch.tensor(row0_vals + row1_vals, dtype=torch.int64),
            size=(batch, width),
        )
    monkeypatch.setattr(
        torch.Tensor,
        "to_dense",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("to_dense() must not be called on compressed sparse batches")),
    )
    for sparse in valid_compressed:
        assert_reads_and_trains_like_dense(layout, sparse, want)
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match=f"{layout}.*Row 1") as caught:
        model.diffusion_loss_native_ids(bad_csr, rng=UntouchedRng())
    assert f"(1, {width})" in str(caught.value) and f"({batch}, {width})" in str(caught.value)

    # Unsorted compressed segments in CSR, CSC, BSR, and BSC must all be refused before RNG/forward
    with torch.sparse.check_sparse_tensor_invariants(False):
        r0_c = [c for c, v in enumerate(want[0]) if v != 0]
        r0_v = [v for v in want[0] if v != 0]
        r1_c = [c for c, v in enumerate(want[1]) if v != 0]
        r1_v = [v for v in want[1] if v != 0]
        unsorted_csr = torch.sparse_csr_tensor(
            torch.tensor([0, len(r0_c), len(r0_c) + len(r1_c)], dtype=torch.int64),
            torch.tensor(r0_c + [r1_c[1], r1_c[0]] + r1_c[2:], dtype=torch.int64),
            torch.tensor(r0_v + [r1_v[1], r1_v[0]] + r1_v[2:], dtype=torch.int64),
            size=(batch, width),
        )
        unsorted_bsr = torch.sparse_bsr_tensor(
            torch.tensor([0, len(r0_c), len(r0_c) + len(r1_c)], dtype=torch.int64),
            torch.tensor(r0_c + [r1_c[1], r1_c[0]] + r1_c[2:], dtype=torch.int64),
            torch.tensor(r0_v + [r1_v[1], r1_v[0]] + r1_v[2:], dtype=torch.int64).reshape(-1, 1, 1),
            size=(batch, width),
        )
        csc_base = dense.to_sparse_csc()
        ccol_l = csc_base.ccol_indices().tolist()
        ridx_l = csc_base.row_indices().tolist()
        cval_l = csc_base.values().tolist()
        # Find a column with 2 entries (rows 0 and 1) and swap them
        swap_col = next(c for c in range(width) if ccol_l[c + 1] - ccol_l[c] >= 2)
        s0 = ccol_l[swap_col]
        ridx_l[s0], ridx_l[s0 + 1] = ridx_l[s0 + 1], ridx_l[s0]
        cval_l[s0], cval_l[s0 + 1] = cval_l[s0 + 1], cval_l[s0]
        unsorted_csc = torch.sparse_csc_tensor(
            torch.tensor(ccol_l, dtype=torch.int64),
            torch.tensor(ridx_l, dtype=torch.int64),
            torch.tensor(cval_l, dtype=torch.int64),
            size=(batch, width),
        )
        unsorted_bsc = torch.sparse_bsc_tensor(
            torch.tensor(ccol_l, dtype=torch.int64),
            torch.tensor(ridx_l, dtype=torch.int64),
            torch.tensor(cval_l, dtype=torch.int64).reshape(-1, 1, 1),
            size=(batch, width),
        )
        float_col_csr = torch.sparse_csr_tensor(
            torch.tensor([0, len(r0_c), len(r0_c) + len(r1_c)], dtype=torch.int64),
            torch.tensor(r0_c + r1_c, dtype=torch.float32),
            torch.tensor(r0_v + r1_v, dtype=torch.int64),
            size=(batch, width),
        )
        bad_terminal_csr = torch.sparse_csr_tensor(
            torch.tensor([0, len(r0_c), len(r0_c) + len(r1_c) - 1], dtype=torch.int64),
            torch.tensor(r0_c + r1_c, dtype=torch.int64),
            torch.tensor(r0_v + r1_v, dtype=torch.int64),
            size=(batch, width),
        )
    for bad_unsorted in (unsorted_csr, unsorted_bsr, unsorted_csc, unsorted_bsc):
        with pytest.raises(ValueError, match=f"{layout}.*unsorted"):
            model.diffusion_loss_native_ids(bad_unsorted, rng=UntouchedRng())
    with pytest.raises(ValueError, match=f"{layout}.*int32/int64"):
        model.diffusion_loss_native_ids(float_col_csr, rng=UntouchedRng())
    with pytest.raises(ValueError, match=f"{layout}.*Row 1"):
        model.diffusion_loss_native_ids(bad_terminal_csr, rng=UntouchedRng())

    # Malformed CSR/CSC value buffer shapes (scalar and (nnz, 1)) must raise ValueError (never TypeError).
    with torch.sparse.check_sparse_tensor_invariants(False):
        csr_scalar_vals = torch.sparse_csr_tensor(
            torch.tensor([0, len(r0_c), len(r0_c) + len(r1_c)], dtype=torch.int64),
            torch.tensor(r0_c + r1_c, dtype=torch.int64),
            torch.tensor(5, dtype=torch.int64),
            size=(batch, width),
        )
        csr_2d_vals = torch.sparse_csr_tensor(
            torch.tensor([0, len(r0_c), len(r0_c) + len(r1_c)], dtype=torch.int64),
            torch.tensor(r0_c + r1_c, dtype=torch.int64),
            torch.tensor(r0_v + r1_v, dtype=torch.int64).unsqueeze(-1),
            size=(batch, width),
        )
        csc_base = dense.to_sparse_csc()
        csc_scalar_vals = torch.sparse_csc_tensor(
            csc_base.ccol_indices(), csc_base.row_indices(), torch.tensor(5, dtype=torch.int64), size=(batch, width),
        )
        csc_2d_vals = torch.sparse_csc_tensor(
            csc_base.ccol_indices(), csc_base.row_indices(), csc_base.values().unsqueeze(-1), size=(batch, width),
        )
    for bad_vals in (csr_scalar_vals, csr_2d_vals, csc_scalar_vals, csc_2d_vals):
        with pytest.raises(ValueError, match=f"{layout}.*values must have shape"):
            model.diffusion_loss_native_ids(bad_vals, rng=UntouchedRng())

    # Reversed coordinates marked is_coalesced=True in both 2-sparse and hybrid 1-sparse COO must be refused before RNG/forward.
    rev_entries = list(reversed(nonzero_entries(want)))
    rev_coo = coo_of("int64", rev_entries, (batch, width), coalesced=True)
    with pytest.raises(ValueError, match=f"{layout}.*coalesced"):
        model.diffusion_loss_native_ids(rev_coo, rng=UntouchedRng())
    rev_hybrid = hybrid_coo_of("int64", [(1, want[1]), (0, want[0])], (batch, width), coalesced=True)
    with pytest.raises(ValueError, match=f"{layout}.*coalesced"):
        model.diffusion_loss_native_ids(rev_hybrid, rng=UntouchedRng())
    dup_0sparse = torch.sparse_coo_tensor(
        torch.zeros((0, 2), dtype=torch.int64),
        torch.tensor([[[v // 2 for v in row] for row in want], [[v - v // 2 for v in row] for row in want]], dtype=torch.int64),
        (batch, width),
    )
    dup_0sparse._coalesced_(True)
    with pytest.raises(ValueError, match=f"{layout}.*coalesced"):
        model.diffusion_loss_native_ids(dup_0sparse, rng=UntouchedRng())

    # Equal adjacent coordinates (distinguishes strict `>` from `>=`) in 2-sparse and hybrid 1-sparse COO:
    # split values reconstruct the exact valid batch (matching dense when uncoalesced, refused before RNG when coalesced).
    nz = nonzero_entries(want)
    dup2_entries = [(nz[0][0], nz[0][1], nz[0][2] // 2), (nz[0][0], nz[0][1], nz[0][2] - nz[0][2] // 2)] + nz[1:]
    assert_reads_and_trains_like_dense(layout, coo_of("int64", dup2_entries, (batch, width), coalesced=False), want)
    with pytest.raises(ValueError, match=f"{layout}.*coalesced"):
        model.diffusion_loss_native_ids(coo_of("int64", dup2_entries, (batch, width), coalesced=True), rng=UntouchedRng())
    dup1_entries = [(0, [v // 2 for v in want[0]]), (0, [v - v // 2 for v in want[0]]), (1, want[1])]
    assert_reads_and_trains_like_dense(layout, hybrid_coo_of("int64", dup1_entries, (batch, width), coalesced=False), want)
    with pytest.raises(ValueError, match=f"{layout}.*coalesced"):
        model.diffusion_loss_native_ids(hybrid_coo_of("int64", dup1_entries, (batch, width), coalesced=True), rng=UntouchedRng())

    # Non-unit-stride index buffers (stride 2) in CSR, CSC, BSR, and BSC must all be refused before RNG/forward.
    def _stride2(t):
        buf = torch.zeros(t.numel() * 2, dtype=t.dtype)
        buf[::2] = t
        view = buf[::2]
        assert view.stride(0) == 2
        return view

    csr_ok = dense.to_sparse_csr()
    csc_ok = dense.to_sparse_csc()
    bsr_ok = dense.to_sparse_bsr((1, 1))
    bsc_ok = dense.to_sparse_bsc((1, 1))
    with torch.sparse.check_sparse_tensor_invariants(False):
        strided_bad = [
            torch.sparse_csr_tensor(_stride2(csr_ok.crow_indices()), csr_ok.col_indices(), csr_ok.values(), size=(batch, width)),
            torch.sparse_csr_tensor(csr_ok.crow_indices(), _stride2(csr_ok.col_indices()), csr_ok.values(), size=(batch, width)),
            torch.sparse_csc_tensor(_stride2(csc_ok.ccol_indices()), csc_ok.row_indices(), csc_ok.values(), size=(batch, width)),
            torch.sparse_csc_tensor(csc_ok.ccol_indices(), _stride2(csc_ok.row_indices()), csc_ok.values(), size=(batch, width)),
            torch.sparse_bsr_tensor(_stride2(bsr_ok.crow_indices()), bsr_ok.col_indices(), bsr_ok.values(), size=(batch, width)),
            torch.sparse_bsr_tensor(bsr_ok.crow_indices(), _stride2(bsr_ok.col_indices()), bsr_ok.values(), size=(batch, width)),
            torch.sparse_bsc_tensor(_stride2(bsc_ok.ccol_indices()), bsc_ok.row_indices(), bsc_ok.values(), size=(batch, width)),
            torch.sparse_bsc_tensor(bsc_ok.ccol_indices(), _stride2(bsc_ok.row_indices()), bsc_ok.values(), size=(batch, width)),
        ]
    for bad_strided in strided_bad:
        with pytest.raises(ValueError, match=f"{layout}.*unit stride"):
            model.diffusion_loss_native_ids(bad_strided, rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_dense_mkldnn_uint8_tensor_trains_like_dense(layout):
    """Valid dense MKLDNN integer batches (.to_mkldnn()) must not be rejected as unsupported sparse layouts."""
    if not torch.backends.mkldnn.is_available():
        pytest.skip("MKLDNN backend not available")
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    mkldnn_batch = torch.tensor(want, dtype=torch.uint8).to_mkldnn()
    assert mkldnn_batch.layout == torch._mkldnn
    assert_reads_and_trains_like_dense(layout, mkldnn_batch, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_numbers_integral_values_such_as_sympy_integer_train_like_dense(layout):
    """Valid numbers.Integral values (e.g. sympy.Integer or custom Integral subclasses) must be accepted at the native boundary."""
    import numbers as _numbers

    class _CustomIntegral(_numbers.Integral):
        def __init__(self, v): self._v = int(v)
        def __int__(self): return self._v
        def __abs__(self): return abs(self._v)
        def __add__(self, o): return self._v + int(o)
        def __radd__(self, o): return int(o) + self._v
        def __and__(self, o): return self._v & int(o)
        def __rand__(self, o): return int(o) & self._v
        def __ceil__(self): return self._v
        def __eq__(self, o): return self._v == o
        def __floor__(self): return self._v
        def __floordiv__(self, o): return self._v // int(o)
        def __rfloordiv__(self, o): return int(o) // self._v
        def __invert__(self): return ~self._v
        def __le__(self, o): return self._v <= o
        def __lshift__(self, o): return self._v << int(o)
        def __rlshift__(self, o): return int(o) << self._v
        def __lt__(self, o): return self._v < o
        def __mod__(self, o): return self._v % int(o)
        def __rmod__(self, o): return int(o) % self._v
        def __mul__(self, o): return self._v * int(o)
        def __rmul__(self, o): return int(o) * self._v
        def __neg__(self): return -self._v
        def __or__(self, o): return self._v | int(o)
        def __ror__(self, o): return int(o) | self._v
        def __pos__(self): return +self._v
        def __pow__(self, o, m=None): return pow(self._v, int(o), m)
        def __rpow__(self, o): return pow(int(o), self._v)
        def __round__(self, n=None): return round(self._v, n)
        def __rshift__(self, o): return self._v >> int(o)
        def __rrshift__(self, o): return int(o) >> self._v
        def __truediv__(self, o): return self._v / int(o)
        def __rtruediv__(self, o): return int(o) / self._v
        def __trunc__(self): return self._v
        def __xor__(self, o): return self._v ^ int(o)
        def __rxor__(self, o): return int(o) ^ self._v

    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    custom_batch = [[_CustomIntegral(v) for v in row] for row in want]
    assert_reads_and_trains_like_dense(layout, custom_batch, want)
    try:
        import sympy
    except ImportError:
        return
    sympy_batch = [[sympy.Integer(v) for v in row] for row in want]
    assert_reads_and_trains_like_dense(layout, sympy_batch, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_ctypes_integer_rows_and_2d_array_train_like_dense_and_refuse_non_integer_ctypes(layout, monkeypatch):
    """Integer ctypes arrays (1-D rows or 2-D arrays) decode through the buffer checks; non-integer ctypes rows fail with Row and layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    batch, width = len(want), len(want[0])
    for c_type in (ctypes.c_ubyte, ctypes.c_int32):
        mixed_rows = [want[0], (c_type * width)(*want[1])]
        assert_reads_and_trains_like_dense(layout, mixed_rows, want)
    arr_2d = ((ctypes.c_ubyte * width) * batch)(*(tuple(row) for row in want))
    assert_reads_and_trains_like_dense(layout, arr_2d, want)
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    for bad_row in (
        (ctypes.c_float * width)(*want[1]),
        (ctypes.c_bool * width)(*(bool(v) for v in want[1])),
        (ctypes.c_void_p * width)(*want[1]),
        arr_2d,
    ):
        with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
            model.diffusion_loss_native_ids([want[0], bad_row], rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_huge_out_of_range_python_int_reports_row_and_layout_without_str_digit_limit_crash(layout, monkeypatch):
    """A 5001-digit integer (10**5000) or non-integer carrying one (Fraction(10**5000, 3), [10**5000]) must name Row 1 and layout."""
    from fractions import Fraction

    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    damaged_int = [list(want[0]), [want[1][0], 10**5000] + list(want[1][2:])]
    with pytest.raises(ValueError, match=f"Row 1 is not a complete '{layout}' native row"):
        model.diffusion_loss_native_ids(damaged_int, rng=UntouchedRng())
    for bad_token, expected_type in ((Fraction(10**5000, 3), "Fraction"), ([10**5000], "list")):
        damaged_non_int = [list(want[0]), [want[1][0], bad_token] + list(want[1][2:])]
        with pytest.raises(ValueError, match=f"Row 1 position 1.*{layout}.*{expected_type}"):
            model.diffusion_loss_native_ids(damaged_non_int, rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_numpy_datetime_timedelta_scalars_refused_and_pandas_index_and_sync_array_accepted(layout, monkeypatch):
    """0-D np.datetime64/np.timedelta64 scalars whose raw 8 bytes spell a valid padded row must be refused;
    integer pandas.Index and multiprocessing.Array (SynchronizedArray) rows must train identically to dense."""
    import multiprocessing
    import pandas as pd

    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    width = len(want[0])
    # 1. Valid pandas.Index and SynchronizedArray rows match dense loss & diagnostics
    assert_reads_and_trains_like_dense(layout, [want[0], pd.Index(want[1])], want)
    assert_reads_and_trains_like_dense(layout, [want[0], multiprocessing.Array("i", want[1])], want)
    assert_reads_and_trains_like_dense(layout, [want[0], multiprocessing.Array("B", want[1])], want)
    # 2. 0-D np.datetime64 / np.timedelta64 whose 8 raw bytes literally spell a valid 8-byte padded row!
    padded8 = list(ROWS[layout]["heavy_only_unpadded"]) + [1] * (8 - len(ROWS[layout]["heavy_only_unpadded"]))
    assert len(padded8) == 8
    raw_i64 = int.from_bytes(bytes(padded8), byteorder="little", signed=True)
    dt_scalar = np.datetime64(raw_i64, "ns")
    td_scalar = np.timedelta64(raw_i64, "ns")
    assert list(memoryview(dt_scalar)) == padded8 and list(memoryview(td_scalar)) == padded8
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    for scalar in (dt_scalar, td_scalar):
        with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
            model.diffusion_loss_native_ids([padded8, scalar], rng=UntouchedRng())
    # 3. Non-integer SynchronizedArray (float / c_void_p) and non-integer pandas.Index refused with Row 1 and layout
    for bad_row in (
        multiprocessing.Array("f", [float(v) for v in want[1]]),
        multiprocessing.Array(ctypes.c_void_p, [1 if v == 0 else v for v in want[1]]),
        pd.Index([float(v) for v in want[1]]),
    ):
        with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
            model.diffusion_loss_native_ids([want[0], bad_row], rng=UntouchedRng())

    # 4. Labeled pandas Series (including with index label 'columns' and weakref.proxy!) must read positionally;
    # pandas DataFrame (direct or via weakref.proxy) must be refused.
    import collections
    import numbers
    import weakref
    perm_index = [0, 2, 1] + list(range(3, width))
    reindexed_series = pd.Series(want[1], index=perm_index)
    assert reindexed_series[1] != want[1][1]                                                   # proves label lookup would swap positions 1 and 2
    assert_reads_and_trains_like_dense(layout, [want[0], reindexed_series], want)
    assert_reads_and_trains_like_dense(layout, [want[0], weakref.proxy(reindexed_series)], want)
    cols_label_row = pd.Series(want[1], index=["columns"] + [f"k{i}" for i in range(1, width)])
    assert_reads_and_trains_like_dense(layout, [want[0], cols_label_row], want)
    cols_label_batch = pd.Series([want[0], want[1]], index=["columns", "other"])
    assert_reads_and_trains_like_dense(layout, cols_label_batch, want)
    assert_reads_and_trains_like_dense(layout, weakref.proxy(cols_label_batch), want)
    square_df = pd.DataFrame(
        [[0] * width] + [list(want[0]) for _ in range(width - 1)],                             # row 0 is all zeros, columns look valid!
    )
    with pytest.raises(ValueError, match="DataFrame"):
        model.diffusion_loss_native_ids(square_df, rng=UntouchedRng())
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([want[0], square_df], rng=UntouchedRng())
    with pytest.raises(ValueError):
        model.diffusion_loss_native_ids(weakref.proxy(square_df), rng=UntouchedRng())
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([want[0], weakref.proxy(square_df)], rng=UntouchedRng())

    # 4b. One-shot iterators (direct or proxied, including partially consumed np.flatiter), mutating sequence/deque rows,
    # and a NumPy row whose dtype is mutated from int64 to float64 between metadata check and snapshot must all raise
    # ValueError (naming Row and layout) before RNG/forward.
    flat = np.array([32] + list(ROWS[layout]["heavy_only_unpadded"]), dtype=np.int64).flat
    next(flat)                                                                                 # partially consumed: yields valid suffix!
    with pytest.raises(ValueError, match=f"Row 0.*{layout}"):
        model.diffusion_loss_native_ids([flat], rng=UntouchedRng())

    class _CustomIter:
        def __init__(self, items):
            self._items = list(items)
            self._it = iter(self._items)
        def __len__(self):
            return len(self._items)
        def __getitem__(self, i):
            return self._items[i]
        def __iter__(self):
            return self
        def __next__(self):
            return next(self._it)

    custom_it = _CustomIter(want[1])
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([want[0], weakref.proxy(custom_it)], rng=UntouchedRng())

    class _GrowingRow(list):
        def __iter__(self):
            self.append(1)                                                                     # mutates width after len() check!
            return super().__iter__()

    limit = tiny_config().max_position_embeddings
    unpadded = ROWS[layout]["heavy_only_unpadded"]
    growing = _GrowingRow(unpadded + [1] * (limit - len(unpadded)))
    assert len(growing) == limit
    with pytest.raises(ValueError, match=f"{layout}.*Row 0.*grew past width {limit}"):
        model.diffusion_loss_native_ids([growing], rng=UntouchedRng())

    # NumPy row starts as int64 view of float64 bytes, then Row 0's __iter__ switches its dtype to float64 before Row 1 is copied.
    mut_arr = np.array([float(v) for v in want[1]], dtype=np.float64).view(np.int64)

    class _MutateArrRow(list):
        def __iter__(self):
            mut_arr.dtype = np.float64
            return super().__iter__()

    with pytest.raises(ValueError, match=f"Row 1.*{layout}.*float64"):
        model.diffusion_loss_native_ids([_MutateArrRow(want[0]), mut_arr], rng=UntouchedRng())

    # Mutating a collections.deque while iterating it raises RuntimeError internally; must convert to ValueError with Row/layout.
    mut_deque = collections.deque()

    class _DequeAppenderInt(numbers.Integral):
        def __init__(self, val, trigger):
            self._val = val
            self._trigger = trigger
        def __int__(self):
            if self._trigger:
                mut_deque.append(1)
            return self._val
        def __index__(self): return self._val
        def __abs__(self): return abs(self._val)
        def __add__(self, o): return self._val + o
        def __and__(self, o): return self._val & o
        def __ceil__(self): return self._val
        def __eq__(self, o): return self._val == o
        def __floor__(self): return self._val
        def __floordiv__(self, o): return self._val // o
        def __invert__(self): return ~self._val
        def __le__(self, o): return self._val <= o
        def __lshift__(self, o): return self._val << o
        def __lt__(self, o): return self._val < o
        def __mod__(self, o): return self._val % o
        def __mul__(self, o): return self._val * o
        def __neg__(self): return -self._val
        def __or__(self, o): return self._val | o
        def __pos__(self): return +self._val
        def __pow__(self, e, m=None): return pow(self._val, e, m)
        def __radd__(self, o): return o + self._val
        def __rand__(self, o): return o & self._val
        def __rfloordiv__(self, o): return o // self._val
        def __rlshift__(self, o): return o << self._val
        def __rmod__(self, o): return o % self._val
        def __rmul__(self, o): return o * self._val
        def __ror__(self, o): return o | self._val
        def __round__(self, n=None): return round(self._val, n)
        def __rpow__(self, b): return b ** self._val
        def __rrshift__(self, o): return o >> self._val
        def __rshift__(self, o): return self._val >> o
        def __rtruediv__(self, o): return o / self._val
        def __rxor__(self, o): return o ^ self._val
        def __truediv__(self, o): return self._val / o
        def __trunc__(self): return self._val
        def __xor__(self, o): return self._val ^ o

    mut_deque.extend(_DequeAppenderInt(v, trigger=(i == 0)) for i, v in enumerate(want[0]))
    with pytest.raises(ValueError, match=f"{layout}.*Row 0"):
        model.diffusion_loss_native_ids([mut_deque], rng=UntouchedRng())

    # 4c. Atomic NumPy snapshot defeats dtype mutation to timedelta64[ns] right before copy or tolist (1-D row & 2-D batch).
    import sys
    for is_2d in (False, True):
        for target_marker in ("np.array(arr", "snap.tolist()"):
            raw_le = np.array(want[0] if not is_2d else want, dtype="<i8")
            be_view = raw_le.view(">i8")
            fired = [False]

            def _trace(frame, event, arg):
                if event == "line" and frame.f_code.co_name == "_snapshot_numpy_array" and not fired[0]:
                    import linecache
                    src = linecache.getline(frame.f_code.co_filename, frame.f_lineno)
                    if target_marker in src:
                        fired[0] = True
                        be_view.dtype = "timedelta64[ns]"
                return _trace

            payload = be_view if is_2d else [be_view]
            sys.settrace(_trace)
            try:
                with pytest.raises(ValueError):
                    model.diffusion_loss_native_ids(payload, rng=UntouchedRng())
            finally:
                sys.settrace(None)
            assert fired[0], f"trace hook did not fire for {target_marker}"

    # 4d. weakref.proxy to ctypes.py_object array must NOT bypass buffer-format rejection.
    py_obj_row = (ctypes.py_object * width)(*want[1])
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([want[0], weakref.proxy(py_obj_row)], rng=UntouchedRng())

    # 4e. Dead callable and non-callable weakref proxies must raise ValueError (not ReferenceError) naming layout and Row 1.
    class _CallableList(list):
        def __call__(self):
            return None

    class _PlainList(list):
        pass

    for cls in (_CallableList, _PlainList):
        dead_target = cls(want[1])
        dead_proxy = weakref.proxy(dead_target)
        del dead_target
        with pytest.raises(ValueError, match=layout):
            model.diffusion_loss_native_ids(dead_proxy, rng=UntouchedRng())
        with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
            model.diffusion_loss_native_ids([want[0], dead_proxy], rng=UntouchedRng())

    # 4f. Owning NumPy row resized to 0-D scalar by Row 0's __len__ must raise ValueError (not TypeError) with Row 1 and layout.
    resized_arr = np.array(want[1], dtype=np.int64)

    class _ResizeInLen(list):
        def __len__(self):
            resized_arr.resize((), refcheck=False)
            return super().__len__()

    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([_ResizeInLen(want[0]), resized_arr], rng=UntouchedRng())

    # 4g. Memoryview row released during width check (__len__) or row copying (__iter__) must preserve Row 1 and layout.
    mv_row_iter = memoryview(bytes(want[1]))

    class _ReleaseInIter(list):
        def __iter__(self):
            mv_row_iter.release()
            return super().__iter__()

    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([_ReleaseInIter(want[0]), mv_row_iter], rng=UntouchedRng())

    mv_row_len = memoryview(bytes(want[1]))

    class _ReleaseInLen(list):
        def __len__(self):
            mv_row_len.release()
            return super().__len__()

    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([_ReleaseInLen(want[0]), mv_row_len], rng=UntouchedRng())

    # 5. Top-level 2-D SynchronizedArray is read atomically under ONE lock acquisition, and oversized 1-D SynchronizedArray
    # is rejected by max_positions BEFORE acquiring its lock or decoding bytes.
    RowType = ctypes.c_int32 * width
    sync_2d = multiprocessing.Array(RowType, [tuple(r) for r in want])
    assert_reads_and_trains_like_dense(layout, sync_2d, want)
    # Count lock acquisitions on top-level 2-D SynchronizedArray (must be exactly 1 so concurrent writers cannot tear rows!)
    lock_entries = []
    real_lock = sync_2d.get_lock()

    class _CountingLock:
        def __enter__(self):
            lock_entries.append("enter")
            return real_lock.__enter__()
        def __exit__(self, *exc):
            return real_lock.__exit__(*exc)

    monkeypatch.setattr(sync_2d, "get_lock", lambda: _CountingLock())
    assert dplm._require_native_layout_rows(sync_2d, token_layout=layout).tolist() == want
    assert len(lock_entries) == 1

    # Oversized 1-D SynchronizedArray (limit + 1) must fail BEFORE get_lock() or _memoryview_as_int_lists() is ever entered.
    limit = tiny_config().max_position_embeddings
    oversized_sync = multiprocessing.Array("i", [0] * (limit + 1))
    monkeypatch.setattr(
        oversized_sync,
        "get_lock",
        lambda: (_ for _ in ()).throw(AssertionError("oversized SynchronizedArray must fail width check before locking/copying")),
    )
    with pytest.raises(ValueError, match=f"exceeds the model's {limit} positions"):
        model.diffusion_loss_native_ids([oversized_sync], rng=UntouchedRng())


def test_native_model_fixture_scopes_seeding_to_cpu_without_touching_cuda_seed(monkeypatch):
    """Building native_model / random_init must not call torch.manual_seed (which overwrites pending CUDA seeds) and must restore CPU RNG."""
    before_cpu = torch.random.get_rng_state()
    monkeypatch.setattr(
        torch,
        "manual_seed",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("torch.manual_seed mutates CUDA RNG; use torch.default_generator.manual_seed")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "manual_seed",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CPU fixture must not touch CUDA seed")),
    )
    monkeypatch.setattr(
        torch.cuda,
        "manual_seed_all",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("CPU fixture must not touch CUDA seed")),
    )
    model = native_model(SINGLE, lora=LORA, conditioned_model=True, seed=7)
    assert model._device().type == "cpu"
    assert torch.equal(torch.random.get_rng_state(), before_cpu)
    with torch.device("meta"):
        model_under_meta = native_model(SINGLE, lora=LORA, conditioned_model=True, seed=7)
    assert model_under_meta._device().type == "cpu"


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("dtype", [np.int32, np.uint64], ids=["int32", "uint64"])
def test_sequence_of_1d_numpy_array_rows_trains_like_dense(layout, dtype):
    """list(array_2d) yields 1-D numpy integer rows and must train identically to the dense batch."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    row_arrays = list(np.array(want, dtype=dtype))
    assert all(isinstance(r, np.ndarray) and r.ndim == 1 and r.dtype == dtype for r in row_arrays)
    assert_reads_and_trains_like_dense(layout, row_arrays, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_sequence_of_bad_numpy_rows_is_refused_with_row_and_layout(layout, monkeypatch):
    """A 2-D numpy row or non-integer 1-D numpy row in a sequence batch must fail with ValueError naming Row and layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match=f"Row 0.*{layout}"):
        model.diffusion_loss_native_ids([np.array(want, dtype=np.int32)], rng=UntouchedRng())
    for bad_dtype in (np.float32, np.bool_, np.dtype("timedelta64[ns]"), object):
        bad_row = np.array(want[1], dtype=bad_dtype)
        with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
            model.diffusion_loss_native_ids([np.array(want[0], dtype=np.int32), bad_row], rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_released_memoryview_top_level_and_row_1_name_row_and_layout(layout, monkeypatch):
    """A released 2-D memoryview or released row-1 memoryview must fail with ValueError naming the row and declared layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    mv_2d = memoryview(np.array(want, dtype=np.int64))
    mv_2d.release()
    with pytest.raises(ValueError, match=f"released.*{layout}|{layout}.*released"):
        model.diffusion_loss_native_ids(mv_2d, rng=UntouchedRng())
    mv_row1 = memoryview(np.array(want[1], dtype=np.int64))
    mv_row1.release()
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([want[0], mv_row1], rng=UntouchedRng())


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_diffusion_loss_native_ids_allocates_on_cpu_under_ambient_meta_device(layout):
    """Under an ambient torch.device('meta'), validated rows and checkpointed forward/backward stay on CPU and match bit-for-bit."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    m_ref = native_model(layout, lora=LORA, conditioned_model=True, checkpointing=True, seed=3)
    m_amb = native_model(layout, lora=LORA, conditioned_model=True, checkpointing=True, seed=3)
    perturb_adapters(m_ref, seed=11)
    perturb_adapters(m_amb, seed=11)
    ref_loss, ref_diag = m_ref.diffusion_loss_native_ids(want, rng=np.random.default_rng(7), condition_indices=COND)
    ref_loss.backward()
    with torch.device("meta"):
        meta_loss, meta_diag = m_amb.diffusion_loss_native_ids(want, rng=np.random.default_rng(7), condition_indices=COND)
        meta_loss.backward()
    assert meta_loss.device.type == "cpu"
    assert torch.equal(meta_loss, ref_loss)
    assert meta_diag == ref_diag
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_amb.named_parameters()):
        assert n1 == n2
        if p1.grad is None:
            assert p2.grad is None
        else:
            assert p2.grad is not None and torch.equal(p1.grad, p2.grad)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
@pytest.mark.parametrize("row_type", [bytes, bytearray], ids=["bytes", "bytearray"])
def test_sequence_of_bytes_and_bytearray_rows_trains_like_dense(layout, row_type):
    """Rectangular sequences of bytes or bytearray rows yield integer ids and must train identically to the dense batch."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    rows = [row_type(row) for row in want]
    assert_reads_and_trains_like_dense(layout, rows, want)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_bad_bytes_rows_and_top_level_bytes_are_refused(layout, monkeypatch):
    """Top-level bytes/bytearray remain refused (1-D), while malformed or ragged bytes rows fail with Row and layout."""
    want = stacked(ROWS[layout]["paired"], ROWS[layout]["heavy_only"])
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    for top in (bytes(want[0]), bytearray(want[0])):
        with pytest.raises(ValueError, match=r"integer torch\.Tensor"):
            model.diffusion_loss_native_ids(top, rng=UntouchedRng())
    bad_row = bytes([0, 65] + want[1][2:])                                                   # 65 ('A') is outside [0, 33)
    with pytest.raises(ValueError, match=f"Row 1.*{layout}"):
        model.diffusion_loss_native_ids([bytes(want[0]), bad_row], rng=UntouchedRng())
    with pytest.raises(ValueError, match=f"{layout}.*Row 1"):
        model.diffusion_loss_native_ids([bytes(want[0]), bytes(want[1][:-1])], rng=UntouchedRng())


def test_single_eos_public_guard_directs_callers_to_diffusion_loss_native_ids():
    single = native_model(SINGLE)
    with pytest.raises(ValueError, match="diffusion_loss_native_ids"):
        single.diffusion_loss(torch.tensor([[0, 4, 5, 22]]), rng=UntouchedRng())


def test_checkpointed_cpu_loss_and_random_init_under_ambient_cuda_device():
    """Run in fresh subprocesses so even the CUDA availability probe never initializes the parent driver or mutates caller RNG.

    Verifies:
    1. Under ambient torch.device('cuda') with cold CUDA and queued seed 73917, checkpointed CPU loss+backward match reference
       loss, diagnostics, and every named gradient on both layouts while leaving CUDA uninitialized and seed 73917 intact.
    2. Direct NativeDPLM.random_init(seed=17) under both torch.device('cuda') and CUDA default tensor type produces identical
       CUDA weights across calls, restores the selected GPU's RNG state, and never reseeds another CUDA generator (verified
       with torch.cuda.random.device_count patched to 2 so a global torch.manual_seed bug WOULD overwrite generator 1).
    """
    import subprocess

    repo_src = str(Path(__file__).resolve().parents[2])
    tests_dir = str(Path(__file__).resolve().parent)

    script_cold_loss = f"""
import sys, numpy as np, torch
if not torch.cuda.is_available():
    sys.exit(42)
sys.path.insert(0, {repo_src!r})
sys.path.insert(0, {tests_dir!r})
from test_dplm_token_layout import native_model, stacked, ROWS, SINGLE, LEGACY, COND, LORA, perturb_adapters
assert not torch.cuda.is_initialized()
torch.cuda.manual_seed_all(73917)
for layout in (SINGLE, LEGACY):
    want = stacked(ROWS[layout]['paired'], ROWS[layout]['heavy_only'])
    m_ref = native_model(layout, lora=LORA, conditioned_model=True, checkpointing=True, seed=5)
    m_amb = native_model(layout, lora=LORA, conditioned_model=True, checkpointing=True, seed=5)
    perturb_adapters(m_ref, seed=11)
    perturb_adapters(m_amb, seed=11)
    ref_loss, ref_diag = m_ref.diffusion_loss_native_ids(want, rng=np.random.default_rng(9), condition_indices=COND)
    ref_loss.backward()
    with torch.device('cuda'):
        amb_loss, amb_diag = m_amb.diffusion_loss_native_ids(want, rng=np.random.default_rng(9), condition_indices=COND)
        amb_loss.backward()
    assert not torch.cuda.is_initialized()
    assert torch.equal(ref_loss, amb_loss) and ref_diag == amb_diag
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_amb.named_parameters()):
        assert n1 == n2
        assert (p1.grad is None and p2.grad is None) or (p2.grad is not None and torch.equal(p1.grad, p2.grad))
assert not torch.cuda.is_initialized()
assert torch.cuda.initial_seed() == 73917
"""
    proc1 = subprocess.run([sys.executable, "-c", script_cold_loss], capture_output=True, text=True, check=False)
    if proc1.returncode == 42:
        pytest.skip("CUDA device not available")
    assert proc1.returncode == 0, f"cold-CUDA loss check failed:\nSTDOUT:\n{proc1.stdout}\nSTDERR:\n{proc1.stderr}"

    script_cuda_init = f"""
import sys, warnings, torch
import torch.cuda.random as cuda_random
sys.path.insert(0, {repo_src!r})
sys.path.insert(0, {tests_dir!r})
from smallAntibodyGen.models import dplm_policy as dplm
from test_dplm_policy import tiny_config

torch.cuda.init()
other_gen = torch.Generator(device='cuda').manual_seed(73917)
orig_defaults = torch.cuda.default_generators
orig_count = torch.cuda.device_count
orig_random_count = cuda_random.device_count
torch.cuda.default_generators = (orig_defaults[0], other_gen)
torch.cuda.device_count = lambda: 2
cuda_random.device_count = lambda: 2
try:
    with torch.device('cuda'):
        orig_defaults[0].manual_seed(4242)
        before_cuda = orig_defaults[0].get_state()
        first = dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        after_first = orig_defaults[0].get_state()
        orig_defaults[0].manual_seed(9999)
        before_second = orig_defaults[0].get_state()
        second = dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        after_second = orig_defaults[0].get_state()
    assert torch.equal(before_cuda, after_first) and torch.equal(before_second, after_second)
    assert other_gen.initial_seed() == 73917
    for k, va in first.model.state_dict().items():
        vb = second.model.state_dict()[k]
        assert va.device.type == 'cuda' and torch.equal(va, vb)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        torch.set_default_tensor_type(torch.cuda.FloatTensor)
    try:
        before_cuda2 = orig_defaults[0].get_state()
        third = dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        fourth = dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        after_cuda2 = orig_defaults[0].get_state()
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            torch.set_default_tensor_type(torch.FloatTensor)
    assert torch.equal(before_cuda2, after_cuda2)
    assert other_gen.initial_seed() == 73917
    for k, va in third.model.state_dict().items():
        vb = fourth.model.state_dict()[k]
        assert va.device.type == 'cuda' and torch.equal(va, vb)
finally:
    torch.cuda.default_generators = orig_defaults
    torch.cuda.device_count = orig_count
    cuda_random.device_count = orig_random_count
"""
    proc2 = subprocess.run([sys.executable, "-c", script_cuda_init], capture_output=True, text=True, check=False)
    assert proc2.returncode == 0, f"CUDA random_init check failed:\nSTDOUT:\n{proc2.stdout}\nSTDERR:\n{proc2.stderr}"


def test_native_dplm_random_init_scopes_and_restores_mps_generator(monkeypatch):
    """When the allocation probe reports an MPS device, random_init saves, seeds, and restores both CPU and MPS RNG, even on seeding failure."""
    events = []
    sentinel_state = torch.tensor([11, 22, 33], dtype=torch.uint8)
    real_empty = torch.empty

    class _FakeProbe:
        device = torch.device("mps")

    def fake_empty(*args, **kwargs):
        if args == (0,) and not kwargs:
            return _FakeProbe()
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", fake_empty)
    monkeypatch.setattr(torch.mps, "get_rng_state", lambda: (events.append("mps_get"), sentinel_state)[1])
    monkeypatch.setattr(torch.mps, "manual_seed", lambda s: events.append(("mps_seed", s)))
    monkeypatch.setattr(torch.mps, "set_rng_state", lambda st: events.append(("mps_set", torch.equal(st, sentinel_state))))

    before_cpu = torch.random.get_rng_state()
    built = dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert built.identity["seed"] == 17
    assert torch.equal(torch.random.get_rng_state(), before_cpu)
    assert events == ["mps_get", ("mps_seed", 17), ("mps_set", True)]

    # Exception during accelerator seeding MUST still restore BOTH CPU and MPS states.
    events.clear()
    monkeypatch.setattr(torch.mps, "manual_seed", lambda _s: (_ for _ in ()).throw(RuntimeError("mps seed boom")))
    with pytest.raises(RuntimeError, match="mps seed boom"):
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert torch.equal(torch.random.get_rng_state(), before_cpu)
    assert events == ["mps_get", ("mps_set", True)]


def test_native_dplm_random_init_generic_backend_targets_allocated_device_and_supports_seed_all(monkeypatch):
    """Generic non-CPU/CUDA/MPS backends must target the allocated device index (not device 0) and handle *_all-only backends."""
    import contextlib
    import types

    real_empty = torch.empty

    class _FakeDev:
        def __init__(self, dev_type, index):
            self.type = dev_type
            self.index = index

    class _FakeProbe:
        def __init__(self, dev_type, index):
            self.device = _FakeDev(dev_type, index)

    # Case 1: two-device backend with backend.device(...) switching to device 1 (current device starts at 0)
    current = [0]
    dev_seeds = [100, 151]
    events = []

    @contextlib.contextmanager
    def switch_dev(target):
        prev = current[0]
        current[0] = target.index
        try:
            yield
        finally:
            current[0] = prev

    fake_backend = types.SimpleNamespace(
        device=switch_dev,
        current_device=lambda: 1,
        get_rng_state=lambda: dev_seeds[current[0]],
        set_rng_state=lambda s: dev_seeds.__setitem__(current[0], s),
        manual_seed=lambda s: (events.append((current[0], s)), dev_seeds.__setitem__(current[0], s)),
    )
    monkeypatch.setattr(torch, "_fake_xpu", fake_backend, raising=False)
    before_cpu = torch.random.get_rng_state()
    for probed_index in (1, None):                                                              # explicit AND indexless -> device object with .index == 1
        events.clear()
        monkeypatch.setattr(torch, "empty", lambda *a, _i=probed_index, **kw: _FakeProbe("_fake_xpu", _i) if a == (0,) and not kw else real_empty(*a, **kw))
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        assert events == [(1, 17)]
        assert dev_seeds == [100, 151] and current[0] == 0 and torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 1b: indexless allocation (target_device.index is None) with default_generators and current_device() == 1
    gen0 = torch.Generator().manual_seed(100)
    gen1 = torch.Generator().manual_seed(151)
    before_g0, before_g1 = gen0.get_state(), gen1.get_state()
    gen_events = []

    class _TrackedGen:
        def __init__(self, idx, g):
            self._idx, self._g = idx, g
        def get_state(self):
            return self._g.get_state()
        def set_state(self, st):
            self._g.set_state(st)
        def manual_seed(self, s):
            gen_events.append((self._idx, s))
            self._g.manual_seed(s)

    fake_indexless = types.SimpleNamespace(
        current_device=lambda: np.int64(1),                                                   # NumPy integer scalar ordinal must work
        device_count=lambda: (_ for _ in ()).throw(NotImplementedError("unused device_count must not be called")),
        default_generators=(_TrackedGen(0, gen0), _TrackedGen(1, gen1)),
    )
    monkeypatch.setattr(torch, "_fake_indexless", fake_indexless, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_indexless", None) if a == (0,) and not kw else real_empty(*a, **kw))
    dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert gen_events == [(1, 17)]
    assert torch.equal(gen0.get_state(), before_g0) and torch.equal(gen1.get_state(), before_g1)

    # Case 2: PyTorch's documented custom-backend contract (manual_seed_all + device_count + indexed get/set_rng_state),
    # EVEN when the backend ALSO exposes backend.device and a 2-arg manual_seed(seed, device) helper, for BOTH explicit index=1 and index=None!
    doc_seeds = [101, 251]
    doc_events = []
    fake_doc_backend = types.SimpleNamespace(
        device=switch_dev,
        manual_seed=lambda s, dev: (_ for _ in ()).throw(AssertionError("2-arg manual_seed must not preempt documented manual_seed_all")),
        device_count=lambda: np.int64(2),                                                     # NumPy integer scalar count must work
        get_rng_state=lambda dev: doc_seeds[dev],
        set_rng_state=lambda st, dev: doc_seeds.__setitem__(dev, st),
        manual_seed_all=lambda s: (doc_events.append(s), doc_seeds.__setitem__(0, s), doc_seeds.__setitem__(1, s)),
    )
    monkeypatch.setattr(torch, "_fake_doc_dev", fake_doc_backend, raising=False)
    for probed_index in (1, None):
        doc_events.clear()
        monkeypatch.setattr(torch, "empty", lambda *a, _i=probed_index, **kw: _FakeProbe("_fake_doc_dev", _i) if a == (0,) and not kw else real_empty(*a, **kw))
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        assert doc_events == [17] and doc_seeds == [101, 251] and torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 2b: Bulk *_all API takes precedence even when zero-arg current-device get_rng_state()/set_rng_state(st) are also present,
    # and even when optional device_count() and current_device() stubs raise NotImplementedError on an indexless allocation!
    bulk_seeds = [10, 20]
    bulk_events = []
    fake_bulk_backend = types.SimpleNamespace(
        device_count=lambda: (_ for _ in ()).throw(NotImplementedError("unused device_count must not be called")),
        current_device=lambda: (_ for _ in ()).throw(NotImplementedError("unavailable current_device must not block bulk")),
        get_rng_state=lambda: bulk_seeds[0],
        set_rng_state=lambda st: bulk_seeds.__setitem__(0, st),
        get_rng_state_all=lambda: list(bulk_seeds),
        set_rng_state_all=lambda sts: (bulk_seeds.clear(), bulk_seeds.extend(sts)),
        manual_seed_all=lambda s: (bulk_events.append(s), bulk_seeds.__setitem__(0, s), bulk_seeds.__setitem__(1, s)),
    )
    monkeypatch.setattr(torch, "_fake_bulk_dev", fake_bulk_backend, raising=False)
    for probed_index in (1, None):
        bulk_events.clear()
        monkeypatch.setattr(torch, "empty", lambda *a, _i=probed_index, **kw: _FakeProbe("_fake_bulk_dev", _i) if a == (0,) and not kw else real_empty(*a, **kw))
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        assert bulk_events == [17] and bulk_seeds == [10, 20] and torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 2c: Backend with manual_seed_all + indexed get_rng_state(dev=None) + current-device-only set_rng_state(st) (NO 2-arg setter)
    # MUST NOT select manual_seed_all (which would fail on set_rng_state(st, dev) in finally); it uses backend.device(...) when complete
    # and fails closed before seeding when backend.device(...) is absent.
    mixed_cur = [0]
    mixed_seeds = [101, 251]
    mixed_events = []

    @contextlib.contextmanager
    def switch_mixed(target):
        prev = mixed_cur[0]
        mixed_cur[0] = target.index
        try:
            yield
        finally:
            mixed_cur[0] = prev

    fake_mixed_ctx = types.SimpleNamespace(
        device=switch_mixed,
        device_count=lambda: 2,
        get_rng_state=lambda dev=None: mixed_seeds[mixed_cur[0] if dev is None else dev],
        set_rng_state=lambda st: mixed_seeds.__setitem__(mixed_cur[0], st),
        manual_seed=lambda s: (mixed_events.append((mixed_cur[0], s)), mixed_seeds.__setitem__(mixed_cur[0], s)),
        manual_seed_all=lambda s: (_ for _ in ()).throw(AssertionError("must not call manual_seed_all without 2-arg set_rng_state")),
    )
    monkeypatch.setattr(torch, "_fake_mixed_ctx", fake_mixed_ctx, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_mixed_ctx", 1) if a == (0,) and not kw else real_empty(*a, **kw))
    dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert mixed_events == [(1, 17)] and mixed_seeds == [101, 251] and torch.equal(torch.random.get_rng_state(), before_cpu)

    # Also verify an unavailable device_count() stub (NotImplementedError) does NOT block a working device context
    # even when optional-device get/set_rng_state and manual_seed_all are present.
    mixed_events.clear()
    fake_unavail_count_ctx = types.SimpleNamespace(
        device=switch_mixed,
        device_count=lambda: (_ for _ in ()).throw(NotImplementedError("device_count unavailable")),
        get_rng_state=lambda dev=None: mixed_seeds[mixed_cur[0] if dev is None else dev],
        set_rng_state=lambda st, dev=None: mixed_seeds.__setitem__(mixed_cur[0] if dev is None else dev, st),
        manual_seed=lambda s: (mixed_events.append((mixed_cur[0], s)), mixed_seeds.__setitem__(mixed_cur[0], s)),
        manual_seed_all=lambda s: (_ for _ in ()).throw(AssertionError("must fall through to device context when device_count raises NotImplementedError")),
    )
    monkeypatch.setattr(torch, "_fake_unavail_count_ctx", fake_unavail_count_ctx, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_unavail_count_ctx", 1) if a == (0,) and not kw else real_empty(*a, **kw))
    dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert mixed_events == [(1, 17)] and mixed_seeds == [101, 251] and torch.equal(torch.random.get_rng_state(), before_cpu)

    fake_mixed_noctx = types.SimpleNamespace(
        device_count=lambda: 2,
        get_rng_state=lambda dev: mixed_seeds[dev],
        set_rng_state=lambda st: mixed_seeds.__setitem__(0, st),
        manual_seed_all=lambda s: (_ for _ in ()).throw(AssertionError("must fail closed before calling manual_seed_all")),
    )
    monkeypatch.setattr(torch, "_fake_mixed_noctx", fake_mixed_noctx, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_mixed_noctx", 1) if a == (0,) and not kw else real_empty(*a, **kw))
    with pytest.raises(RuntimeError, match="cannot reproducibly seed and restore"):
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert mixed_seeds == [101, 251] and torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 2d: Built-in C setter with no inspectable signature (Generator.set_state) MUST NOT be assumed to accept 2 args
    # and MUST fail closed before calling manual_seed_all or mutating any RNG state.
    builtin_gen0 = torch.Generator().manual_seed(101)
    builtin_gen1 = torch.Generator().manual_seed(251)
    before_b0, before_b1 = builtin_gen0.get_state(), builtin_gen1.get_state()
    fake_builtin_setter = types.SimpleNamespace(
        device_count=lambda: 2,
        get_rng_state=lambda dev: (builtin_gen0, builtin_gen1)[dev].get_state(),
        set_rng_state=builtin_gen0.set_state,                                                  # C builtin: inspect.signature raises ValueError
        manual_seed_all=lambda s: (builtin_gen0.manual_seed(s), builtin_gen1.manual_seed(s)),
    )
    monkeypatch.setattr(torch, "_fake_builtin_setter", fake_builtin_setter, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_builtin_setter", 1) if a == (0,) and not kw else real_empty(*a, **kw))
    with pytest.raises(RuntimeError, match="cannot reproducibly seed and restore"):
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert torch.equal(builtin_gen0.get_state(), before_b0) and torch.equal(builtin_gen1.get_state(), before_b1)
    assert torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 2e: Real torch.library operators with wrong arity, required kw-only arg, or wrong positional type (str vs int),
    # plus a plain *args setter, MUST all fail closed before calling manual_seed_all or mutating any RNG state.
    op_gen0 = torch.Generator().manual_seed(101)
    op_gen1 = torch.Generator().manual_seed(251)
    before_o0, before_o1 = op_gen0.get_state(), op_gen1.get_state()
    if not hasattr(torch.ops, "_dplm_test_o2_rng") or not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_1arg"):
        @torch.library.custom_op("_dplm_test_o2_rng::set_rng_state_1arg", mutates_args=())
        def _test_set_rng_state_1arg(state: torch.Tensor) -> None:
            op_gen0.set_state(state)
    if not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_req_kw"):
        @torch.library.custom_op("_dplm_test_o2_rng::set_rng_state_req_kw", mutates_args=())
        def _test_set_rng_state_req_kw(state: torch.Tensor, device: int, *, sync: bool) -> None:
            pass
    if not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_str_dev"):
        @torch.library.custom_op("_dplm_test_o2_rng::set_rng_state_str_dev", mutates_args=())
        def _test_set_rng_state_str_dev(state: torch.Tensor, device: str) -> None:
            pass
    if not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_dtype_dev"):
        @torch.library.custom_op("_dplm_test_o2_rng::set_rng_state_dtype_dev", mutates_args=())
        def _test_set_rng_state_dtype_dev(state: torch.Tensor, device: torch.dtype) -> None:
            pass
    op_setters = [
        torch.ops._dplm_test_o2_rng.set_rng_state_1arg,
        torch.ops._dplm_test_o2_rng.set_rng_state_1arg.default,
        torch.ops._dplm_test_o2_rng.set_rng_state_req_kw,
        torch.ops._dplm_test_o2_rng.set_rng_state_str_dev,
        torch.ops._dplm_test_o2_rng.set_rng_state_dtype_dev,
        lambda *args, **kwargs: op_gen0.set_state(args[0]),
    ]
    for idx, setter in enumerate(op_setters):
        fake_op_backend = types.SimpleNamespace(
            device_count=lambda: 2,
            get_rng_state=lambda dev: (op_gen0, op_gen1)[dev].get_state(),
            set_rng_state=setter,
            manual_seed_all=lambda s: (op_gen0.manual_seed(s), op_gen1.manual_seed(s)),
        )
        name = f"_fake_op_setter_{idx}"
        monkeypatch.setattr(torch, name, fake_op_backend, raising=False)
        monkeypatch.setattr(torch, "empty", lambda *a, _n=name, **kw: _FakeProbe(_n, 1) if a == (0,) and not kw else real_empty(*a, **kw))
        with pytest.raises(RuntimeError, match="cannot reproducibly seed and restore"):
            dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        assert torch.equal(op_gen0.get_state(), before_o0) and torch.equal(op_gen1.get_state(), before_o1)
        assert torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 2e-positive: Working Scalar, Optional[Scalar], Union(int, str), Union(int, Device), and overloaded
    # (default ScalarType + named int) torch.library setters all succeed, invoke the exact validated overload,
    # restore both generators byte-for-byte, and stay safe across repeated pytest invocations in one interpreter.
    _active_sc_gens = globals().setdefault("_O2_TEST_SC_GENS", [None])
    _active_libs = globals().setdefault("_O2_TEST_LIBS", [])
    if not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_scalar_dev"):
        @torch.library.custom_op("_dplm_test_o2_rng::set_rng_state_scalar_dev", mutates_args=(), schema="(Tensor state, Scalar device) -> ()")
        def _test_set_rng_state_scalar_dev(state, device):
            _active_sc_gens[0][int(device)].set_state(state)
    if not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_opt_scalar_dev"):
        @torch.library.custom_op("_dplm_test_o2_rng::set_rng_state_opt_scalar_dev", mutates_args=(), schema="(Tensor state, Scalar? device=None) -> ()")
        def _test_set_rng_state_opt_scalar_dev(state, device=None):
            _active_sc_gens[0][0 if device is None else int(device)].set_state(state)
    if not hasattr(torch.ops._dplm_test_o2_rng, "set_rng_state_union_str"):
        lib = torch.library.Library("_dplm_test_o2_rng", "FRAGMENT")
        lib.define("set_rng_state_union_str(Tensor state, Union(int, str) device) -> ()")
        lib.define("set_rng_state_union_dev(Tensor state, Union(int, Device) device) -> ()")
        lib.define("set_rng_state_overloaded(Tensor state, ScalarType device) -> ()")
        lib.define("set_rng_state_overloaded.int_dev(Tensor state, int device) -> ()")
        lib.define("set_rng_state_ov_op(Tensor state, ScalarType device) -> ()")
        lib.define("set_rng_state_ov_op.op(Tensor state, int device) -> ()")
        lib.define("set_rng_state_ov_overloads(Tensor state, ScalarType device) -> ()")
        lib.define("set_rng_state_ov_overloads.overloads(Tensor state, int device) -> ()")
        lib.define("set_rng_state_ov_wrapper(Tensor state, int device) -> ()")
        lib.define("set_rng_state_ov_wrapper._opoverload(Tensor state, ScalarType device) -> ()")
        def _restore_active(state, device):
            _active_sc_gens[0][int(device)].set_state(state)

        lib.impl("set_rng_state_union_str", _restore_active, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_union_dev", _restore_active, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_overloaded", lambda state, device: None, "CompositeExplicitAutograd")     # wrong ScalarType default: no-op!
        lib.impl("set_rng_state_overloaded.int_dev", _restore_active, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_ov_op", lambda state, device: None, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_ov_op.op", _restore_active, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_ov_overloads", lambda state, device: None, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_ov_overloads.overloads", _restore_active, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_ov_wrapper", _restore_active, "CompositeExplicitAutograd")
        lib.impl("set_rng_state_ov_wrapper._opoverload", lambda state, device: None, "CompositeExplicitAutograd")
        _active_libs.append(lib)

    sc_gens = [torch.Generator().manual_seed(101), torch.Generator().manual_seed(251)]
    before_sc = [g.get_state() for g in sc_gens]
    _active_sc_gens[0] = sc_gens
    try:
        for idx, ok_setter in enumerate((
            torch.ops._dplm_test_o2_rng.set_rng_state_scalar_dev,
            torch.ops._dplm_test_o2_rng.set_rng_state_opt_scalar_dev,
            torch.ops._dplm_test_o2_rng.set_rng_state_union_str,
            torch.ops._dplm_test_o2_rng.set_rng_state_union_dev,
            torch.ops._dplm_test_o2_rng.set_rng_state_overloaded,
            torch.ops._dplm_test_o2_rng.set_rng_state_ov_op,
            torch.ops._dplm_test_o2_rng.set_rng_state_ov_overloads,
            torch.ops._dplm_test_o2_rng.set_rng_state_ov_wrapper,
        )):
            sc_events = []
            fake_sc_backend = types.SimpleNamespace(
                device_count=lambda: 2,
                get_rng_state=lambda dev: sc_gens[dev].get_state(),
                set_rng_state=ok_setter,
                manual_seed_all=lambda s: (sc_events.append(s), sc_gens[0].manual_seed(s), sc_gens[1].manual_seed(s)),
            )
            name = f"_fake_sc_ok_{idx}"
            monkeypatch.setattr(torch, name, fake_sc_backend, raising=False)
            monkeypatch.setattr(torch, "empty", lambda *a, _n=name, **kw: _FakeProbe(_n, 1) if a == (0,) and not kw else real_empty(*a, **kw))
            dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
            assert sc_events == [17]
            assert torch.equal(sc_gens[0].get_state(), before_sc[0]) and torch.equal(sc_gens[1].get_state(), before_sc[1])
            assert torch.equal(torch.random.get_rng_state(), before_cpu)

        # Native C builtin device_count with genuinely unreadable signature (Generator.initial_seed returning 1)
        # must still work on both single and indexed paths.
        import inspect as _inspect
        builtin_count_1 = torch.Generator().manual_seed(1).initial_seed
        assert builtin_count_1() == 1
        with pytest.raises(ValueError):
            _inspect.signature(builtin_count_1)
        c_gen = torch.Generator().manual_seed(303)
        before_c = c_gen.get_state()
        c_events = []
        fake_c_count_single = types.SimpleNamespace(
            device_count=builtin_count_1,
            get_rng_state=lambda: c_gen.get_state(),
            set_rng_state=lambda st: c_gen.set_state(st),
            manual_seed=lambda s: (c_events.append(s), c_gen.manual_seed(s)),
        )
        monkeypatch.setattr(torch, "_fake_c_count_single", fake_c_count_single, raising=False)
        monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_c_count_single", 0) if a == (0,) and not kw else real_empty(*a, **kw))
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        assert c_events == [17] and torch.equal(c_gen.get_state(), before_c) and torch.equal(torch.random.get_rng_state(), before_cpu)

        c_events.clear()
        fake_c_count_idx = types.SimpleNamespace(
            device_count=builtin_count_1,
            get_rng_state=lambda dev: c_gen.get_state(),
            set_rng_state=lambda st, dev: c_gen.set_state(st),
            manual_seed_all=lambda s: (c_events.append(s), c_gen.manual_seed(s)),
        )
        monkeypatch.setattr(torch, "_fake_c_count_idx", fake_c_count_idx, raising=False)
        monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_c_count_idx", 0) if a == (0,) and not kw else real_empty(*a, **kw))
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
        assert c_events == [17] and torch.equal(c_gen.get_state(), before_c) and torch.equal(torch.random.get_rng_state(), before_cpu)
    finally:
        _active_sc_gens[0] = None

    # Case 2f: A valid Python setter with explicit (state, device, *args) MUST succeed and restore both generators byte-for-byte.
    var_gen0 = torch.Generator().manual_seed(101)
    var_gen1 = torch.Generator().manual_seed(251)
    before_v0, before_v1 = var_gen0.get_state(), var_gen1.get_state()
    var_events = []

    def _explicit_plus_varargs_setter(state, device, *args):
        (var_gen0, var_gen1)[device].set_state(state)

    fake_varargs_ok = types.SimpleNamespace(
        device_count=lambda: 2,
        get_rng_state=lambda dev, *args: (var_gen0, var_gen1)[dev].get_state(),
        set_rng_state=_explicit_plus_varargs_setter,
        manual_seed_all=lambda s, *args: (var_events.append(s), var_gen0.manual_seed(s), var_gen1.manual_seed(s)),
    )
    monkeypatch.setattr(torch, "_fake_varargs_ok", fake_varargs_ok, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_varargs_ok", 1) if a == (0,) and not kw else real_empty(*a, **kw))
    dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert var_events == [17]
    assert torch.equal(var_gen0.get_state(), before_v0) and torch.equal(var_gen1.get_state(), before_v1)
    assert torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 3: backend with manual_seed/get/set but NO device_count and NO backend.device MUST fail closed (never assume 1 device!)
    ambig_seeds = [101, 251]
    fake_ambig = types.SimpleNamespace(
        get_rng_state=lambda: ambig_seeds[1],
        set_rng_state=lambda st: ambig_seeds.__setitem__(1, st),
        manual_seed=lambda s: ambig_seeds.__setitem__(1, s),
    )
    monkeypatch.setattr(torch, "_fake_ambig", fake_ambig, raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_ambig", 0) if a == (0,) and not kw else real_empty(*a, **kw))
    with pytest.raises(RuntimeError, match="cannot reproducibly seed and restore"):
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert ambig_seeds == [101, 251] and torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 4: unregistered accelerator (no torch.<type> module) MUST fail closed BEFORE mutating CPU RNG state
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_unregistered_accel", 0) if a == (0,) and not kw else real_empty(*a, **kw))
    with pytest.raises(RuntimeError, match="no registered module"):
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert torch.equal(torch.random.get_rng_state(), before_cpu)

    # Case 5: backend lacking state APIs fails cleanly BEFORE mutating CPU RNG state
    monkeypatch.setattr(torch, "_fake_bare", types.SimpleNamespace(), raising=False)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: _FakeProbe("_fake_bare", 0) if a == (0,) and not kw else real_empty(*a, **kw))
    with pytest.raises(RuntimeError, match="cannot reproducibly seed and restore"):
        dplm.NativeDPLM.random_init(tiny_config(), seed=17, std=0.3)
    assert torch.equal(torch.random.get_rng_state(), before_cpu)


def test_a_nested_tensor_is_refused_as_not_a_materialized_batch(monkeypatch):
    rows = stacked(GOOD[SINGLE], GOOD[SINGLE])
    try:
        nested = torch.nested.nested_tensor([torch.tensor(row) for row in rows])
    except (RuntimeError, NotImplementedError, TypeError, AttributeError) as error:           # pragma: no cover - depends on the installed torch
        pytest.skip(f"this torch cannot build a nested integer tensor: {error}")
    assert nested.is_nested
    model = native_model(SINGLE)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match="nested or meta"):
        model.diffusion_loss_native_ids(nested, rng=UntouchedRng())


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_each_row_form_of_the_opposite_layout_is_refused(layout, form, monkeypatch):
    """Cross-layout rows: single_eos and legacy_double_eos rows are never interchangeable, alone or as the second row of a batch."""
    other = LEGACY if layout == SINGLE else SINGLE
    assert_second_row_refused(monkeypatch, layout, ROWS[other][form])
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match=f"Row 0 is not a complete '{layout}' native row"):
        model.diffusion_loss_native_ids([ROWS[other][form]], rng=UntouchedRng())


@pytest.mark.parametrize("chain", ["heavy", "light"])
@pytest.mark.parametrize("name,bad", list(BAD_IDS.items()), ids=list(BAD_IDS))
@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_a_non_canonical_id_in_the_second_row_is_refused_before_anything_runs(layout, name, bad, chain, monkeypatch):
    """Only the twenty canonical residues (plus the three delimiters) may appear; <mask> in particular is added by the corruption, never given."""
    damaged = list(GOOD[layout])
    assert damaged[RESIDUE_AT[layout][chain]] in dplm.DPLM_CANONICAL_IDS                # the position really held a residue
    damaged[RESIDUE_AT[layout][chain]] = bad
    assert_second_row_refused(monkeypatch, layout, damaged)


@pytest.mark.parametrize("layout,name", [pytest.param(layout, name, id=f"{layout}-{name}")
                                          for layout in (SINGLE, LEGACY) for name in STRUCTURAL[layout]])
def test_a_structurally_malformed_second_row_is_refused_before_anything_runs(layout, name, monkeypatch):
    assert_second_row_refused(monkeypatch, layout, STRUCTURAL[layout][name])


def container_faults(layout):
    """``{name: (input, message pattern)}``. Several of these WOULD be a valid batch if cast to ``torch.long`` first (0/False/0.0 is <cls>)."""
    good = stacked(GOOD[layout], GOOD[layout])
    first = good[0]
    return {
        "rank_0_tensor": (torch.tensor(5), "2-D"),
        "rank_1_tensor": (torch.tensor(first), "2-D"),
        "rank_3_tensor": (torch.tensor(good)[None], "2-D"),
        "rank_1_list": (list(first), "2-D"),
        "rank_3_list": ([good], "must be integers"),
        "rows_that_are_tensors": ([torch.tensor(first), torch.tensor(first)], "2-D"),
        "zero_rows_tensor": (torch.zeros((0, len(first)), dtype=torch.long), "B > 0"),
        "zero_columns_tensor": (torch.zeros((2, 0), dtype=torch.long), "B > 0"),
        "zero_rows_array": (np.zeros((0, len(first)), dtype=np.int64), "B > 0"),
        "empty_list": ([], "B > 0"),
        "empty_rows_list": ([[], []], "L > 0"),
        "bool_tensor": (torch.tensor(good, dtype=torch.bool), "integer tensor"),
        "float32_tensor": (torch.tensor(good, dtype=torch.float32), "integer tensor"),
        "float64_array": (np.array(good, dtype=np.float64), "integer array"),
        "bool_array": (np.array(good, dtype=np.bool_), "integer array"),
        "timedelta_array": (np.array(good, dtype="timedelta64[ns]"), "integer array"),
        "object_array": (np.array(good, dtype=object), "integer array"),
        "bool_memoryview": (memoryview(np.array(good, dtype=np.bool_)), "integer memoryview"),
        "float64_memoryview": (memoryview(np.array(good, dtype=np.float64)), "integer memoryview"),
        "float32_memoryview": (memoryview(np.array(good, dtype=np.float32)), "integer memoryview"),
        "big_endian_float32_memoryview": (memoryview(np.array(good, dtype=">f4")), "integer memoryview"),       # format '>f': prefixed, still a float
        "big_endian_float64_memoryview": (memoryview(np.array(good, dtype=">f8")), "integer memoryview"),
        "rank_1_memoryview": (memoryview(np.array(first, dtype=np.int64)), "2-D"),
        "rank_3_memoryview": (memoryview(np.array(good, dtype=np.int64)[None]), "2-D"),
        "zero_rows_memoryview": (memoryview(np.zeros((0, len(first)), dtype=np.int64)), "B > 0"),
        "meta_tensor": (torch.zeros((2, len(first)), dtype=torch.long, device="meta"), "nested or meta"),
        "sparse_float_tensor": (torch.tensor(good, dtype=torch.float32).to_sparse(), "integer tensor"),
        "sparse_rank_3_tensor": (torch.tensor(good)[None].to_sparse(), "2-D"),
        "ragged_list": ([first, good[1][:-1]], "ragged"),
        "bool_element": ([[False] + first[1:], good[1]], "must be integers"),
        "integral_float_element": ([[0.0] + first[1:], good[1]], "must be integers"),
        "numpy_bool_element": ([[np.bool_(False)] + first[1:], good[1]], "must be integers"),
        "numpy_timedelta_element": ([[np.timedelta64(0, "ns")] + first[1:], good[1]], "must be integers"),
        "string_element": ([["0"] + first[1:], good[1]], "must be integers"),
        "none_element": ([[None] + first[1:], good[1]], "must be integers"),
        "string_input": ("0,5,23", r"integer torch\.Tensor"),
        "none_input": (None, r"integer torch\.Tensor"),
        "dict_input": ({"tokens": good}, r"integer torch\.Tensor"),
    }


@pytest.mark.parametrize("fault", sorted(container_faults(SINGLE)))
@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_a_wrongly_typed_shaped_or_empty_batch_is_refused_before_anything_runs(layout, fault, monkeypatch):
    dplm._require_native_layout_rows(stacked(GOOD[layout], GOOD[layout]), token_layout=layout)      # positive control: the same ids are valid
    batch, pattern = container_faults(layout)[fault]
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match=pattern):
        model.diffusion_loss_native_ids(batch, rng=UntouchedRng())


@pytest.mark.parametrize("fault", ["integral_float_in_row_1", "short_row_1"])
@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_a_damaged_second_row_container_error_names_the_row_and_the_declared_layout(layout, fault, monkeypatch):
    """The container-level refusals (a non-integer id, a ragged batch) are row-specific too: they must say WHICH row, and for which layout,
    exactly as the grammar refusal does. Row 0 is valid in both batches, so naming Row 0 (or no row) would be the wrong answer."""
    good = list(GOOD[layout])
    dplm._require_native_layout_rows(stacked(good, good), token_layout=layout)                  # positive control: the same ids are valid
    position = good.index(13)                                                                     # a heavy residue (D)
    if fault == "integral_float_in_row_1":
        damaged = list(good)
        damaged[position] = 13.0                                                                  # integral-valued, so a cast would accept it
        batch, specific = [list(good), damaged], f"position {position}"
    else:
        batch, specific = [list(good), good[:-1]], f"Row 1 has {len(good) - 1} ids"
    model = native_model(layout)
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError) as caught:
        model.diffusion_loss_native_ids(batch, rng=UntouchedRng())
    message = str(caught.value)
    assert "Row 1 " in message and "Row 0 " not in message and repr(layout) in message and specific in message


def test_an_unknown_layout_is_refused_by_the_native_row_check():
    with pytest.raises(ValueError, match="token_layout must be one of"):
        dplm._require_native_layout_rows([ROWS[SINGLE]["paired"]], token_layout="double_eos")


def test_a_public_pipe_replaced_by_the_closing_marker_is_refused_on_the_original_public_ids():
    """``|`` and ``>`` both translate to <eos>, so the damaged public row becomes EXACTLY a valid legacy native row: only a check on the
    original public ids can refuse it, and the native entry point (which cannot know) rightly accepts the translated row."""
    model = native_model(LEGACY)
    good = list(serial.ablang_token_ids(paired(), masked_sites=()))
    alias = list(good)
    alias[alias.index(serial.ABLANG_SEP_ID)] = serial.ABLANG_END_ID
    assert alias != good
    assert torch.equal(dplm.ablang_to_dplm(torch.tensor([alias])), dplm.ablang_to_dplm(torch.tensor([good])))      # identical translated ids
    with pytest.raises(ValueError, match="legacy_double_eos public layout"):
        model.diffusion_loss(torch.tensor([alias]), rng=UntouchedRng())
    model.diffusion_loss(torch.tensor([good]), rng=np.random.default_rng(0))                                       # positive control
    model.diffusion_loss_native_ids(dplm.ablang_to_dplm(torch.tensor([alias])), rng=np.random.default_rng(0))      # the native boundary accepts it


def test_the_public_loss_keeps_its_refusal_order_layout_then_public_shape_then_mask():
    """Order is part of the contract: the single_eos refusal precedes inspecting ids, and the public row shape precedes the <mask> refusal."""
    with pytest.raises(ValueError, match="public AbLang-id methods"):
        native_model(SINGLE).diffusion_loss(torch.tensor([[99, -3]]), rng=UntouchedRng())      # garbage ids: the layout refusal still wins
    legacy = native_model(LEGACY)
    good = list(serial.ablang_token_ids(paired(), masked_sites=()))
    masked = list(good)
    masked[3] = serial.ABLANG_MASK_ID
    with pytest.raises(ValueError, match="already holds <mask>"):
        legacy.diffusion_loss(torch.tensor([masked]), rng=UntouchedRng())
    both = list(masked)
    both[both.index(serial.ABLANG_SEP_ID)] = serial.ABLANG_END_ID                                # masked AND the wrong public shape
    with pytest.raises(ValueError, match="legacy_double_eos public layout"):
        legacy.diffusion_loss(torch.tensor([both]), rng=UntouchedRng())


def test_only_the_training_entry_point_is_strict_corrupted_rows_still_reach_the_trunk():
    """A corrupted row (it holds <mask>) is refused by the loss and still answered by the native forward methods."""
    model = native_model(SINGLE)
    corrupted = [[0, 5, 23, 2, 0, 32, 2], [0, 32, 32, 2, 1, 1, 1]]
    with pytest.raises(ValueError, match="Row 0 is not a complete 'single_eos' native row"):
        model.diffusion_loss_native_ids(corrupted, rng=UntouchedRng())
    assert model.logits_native_ids(torch.tensor(corrupted)).shape == (2, 7, dplm.DPLM_VOCAB_SIZE)
    assert model.forward_native_ids(torch.tensor(corrupted))["last_hidden_state"].shape == (2, 7, model.hidden_size)


@pytest.mark.parametrize("layout", [SINGLE, LEGACY])
def test_the_encoders_existing_position_limit_applies_to_the_padded_width_before_anything_is_drawn(layout, monkeypatch):
    """No new limit: the same row padded to the limit fits and one pad wider is refused with the encoder's own limit (the row's content is
    unchanged). The refusal must come BEFORE the generator is drawn from or the trunk entered: otherwise a rejected batch advances the
    corruption RNG, and the retry (e.g. after trimming) corrupts differently from a run that never saw the bad batch."""
    limit = tiny_config().max_position_embeddings
    unpadded = ROWS[layout]["heavy_only_unpadded"]
    model = native_model(layout)
    model.diffusion_loss_native_ids([unpadded + [1] * (limit - len(unpadded))], rng=np.random.default_rng(0))      # positive control: fits
    forbid_forward(monkeypatch, model)
    with pytest.raises(ValueError, match=f"exceeds the model's {limit} positions") as caught:
        model.diffusion_loss_native_ids([unpadded + [1] * (limit + 1 - len(unpadded))], rng=UntouchedRng())
    assert f"{limit + 1} positions" in str(caught.value) and repr(layout) in str(caught.value)       # the length, the limit and the declared layout


# -- 2. the hand-computed objective and the full logit gradient ------------------------------------------------------------------------------
#
# T = 4, timesteps t = (1, 3), so the corruption thresholds are t/T = 0.25 and 0.75. Rows (single_eos):
#   row 0  <cls> A C <eos> <cls> W <eos>          uniforms 0, 0.25, 0.99, 0, 0, 0.125, 0   -> A: 0.25 < 0.25 is FALSE (strict), C: 0.99, W: 0.125 < 0.25 TRUE
#   row 1  <cls> D Y <eos> <pad> <pad> <pad>      uniforms 0, 0.25, 0.5,  0, 0, 0,     0   -> D: 0.25 < 0.75, Y: 0.5 < 0.75 both TRUE
# Specials and pads draw 0 (below both thresholds) and must still never be corrupted. So exactly W, D, Y are masked: 3 active of 5 eligible.
# The logits give the true residue at W, D, Y the canonical probabilities 1/2, 1/4, 1/8 (the other 19 share the rest equally) and every
# noncanonical column a huge logit, which must never enter the twenty-way normaliser.
#   constant weighting, w = (1, 1, 1):    loss = -(ln 1/2 + ln 1/4 + ln 1/8) / 3 = (1 + 2 + 3) ln 2 / 3 = 2 ln 2
#   linear weighting, w = (T-(t-1))/T = (1, 1/2, 1/2):  loss = (1 + 1/2 * 2 + 1/2 * 3) ln 2 / 3 = 3.5 ln 2 / 3 = 7 ln 2 / 6
# A per-row mean, a divisor of 5 (eligible), a 2-row divisor, `<=` instead of `<`, one shared timestep, a t/T weight or an un-restricted
# softmax each give a different number or a different forwarded tensor.

ORACLE_CLEAN = [[0, 5, 23, 2, 0, 22, 2], [0, 13, 19, 2, 1, 1, 1]]
ORACLE_FORWARDED = [[0, 5, 23, 2, 0, 32, 2], [0, 32, 32, 2, 1, 1, 1]]
ORACLE_T = [1, 3]
ORACLE_UNIFORM = [[0.0, 0.25, 0.99, 0.0, 0.0, 0.125, 0.0], [0.0, 0.25, 0.5, 0.0, 0.0, 0.0, 0.0]]
# (row, position, true residue, the probability the logits give it, hand weight under constant / linear weighting)
ORACLE_TARGETS = [(0, 5, "W", 1 / 2, {"constant": 1.0, "linear": 1.0}),
                  (1, 1, "D", 1 / 4, {"constant": 1.0, "linear": 0.5}),
                  (1, 2, "Y", 1 / 8, {"constant": 1.0, "linear": 0.5})]
DIAGNOSTIC_KEYS = {"active_targets", "corrupted_fraction", "mean_timestep", "num_timesteps", "weighting", "objective"}


def oracle_logits():
    values = torch.full((2, 7, dplm.DPLM_VOCAB_SIZE), 100.0)                           # every noncanonical column is huge
    values[..., CANONICAL_COLUMNS] = math.log(1 / 20)
    for row, position, residue, probability, _ in ORACLE_TARGETS:
        values[row, position, CANONICAL_COLUMNS] = math.log((1 - probability) / 19)
        values[row, position, dplm.DPLM_VOCAB.index(residue)] = math.log(probability)
    return values


def oracle_gradient(weighting):
    """d loss / d logit: at an active position with weight w, canonical column j gets w * (p_j - 1[j is true]) / 3; all else is exactly zero."""
    expected = torch.zeros(2, 7, dplm.DPLM_VOCAB_SIZE)
    for row, position, residue, probability, weights in ORACLE_TARGETS:
        expected[row, position, CANONICAL_COLUMNS] = weights[weighting] * ((1 - probability) / 19) / 3
        expected[row, position, dplm.DPLM_VOCAB.index(residue)] = weights[weighting] * (probability - 1) / 3
    return expected


@pytest.mark.parametrize("weighting,expected_loss", [("constant", 2 * math.log(2)), ("linear", 7 * math.log(2) / 6)])
def test_the_native_objective_equals_the_hand_computed_loss_with_its_full_logit_gradient(monkeypatch, weighting, expected_loss):
    model = native_model(SINGLE, weighting=weighting)
    logits = oracle_logits().requires_grad_()
    forwarded = []

    def fixed_network(corrupted, *, condition_indices):
        forwarded.append(corrupted.clone())
        assert torch.equal(condition_indices, COND)                                    # the caller's conditions reach the forward unchanged
        return logits

    monkeypatch.setattr(model, "logits_native_ids", fixed_network)
    rng = RecordingDraws(ORACLE_T, ORACLE_UNIFORM, num_timesteps=4)
    loss, diagnostics = model.diffusion_loss_native_ids(ORACLE_CLEAN, rng=rng, condition_indices=COND)
    assert rng.calls == ["integers", "random"]                                         # the timesteps first, then ONE (B, L) grid of uniforms
    assert len(forwarded) == 1 and torch.equal(forwarded[0], torch.tensor(ORACLE_FORWARDED))      # exactly W, D, Y masked; A (equality) is not
    assert loss.item() == pytest.approx(expected_loss, rel=1e-5)
    assert set(diagnostics) == DIAGNOSTIC_KEYS                                         # the compatibility contract: these six, no token_layout
    assert diagnostics["active_targets"] == 3 and diagnostics["corrupted_fraction"] == 3 / 5
    assert diagnostics["mean_timestep"] == 2.0 and diagnostics["num_timesteps"] == 4 and diagnostics["weighting"] == weighting
    assert diagnostics["objective"] == (                                               # the COMPLETE declared literal (plan §3), not a prefix: the
        "sum over corrupted positions of weight(t) x the negative log "                # denominator is the corrupted-position count, not the row count
        "probability of the true residue (renormalised over the twenty "
        "canonical residues), divided by the corrupted-position count")
    loss.backward()
    expected = oracle_gradient(weighting)
    torch.testing.assert_close(logits.grad, expected, rtol=1e-5, atol=1e-7)
    assert int(torch.count_nonzero(logits.grad[expected == 0])) == 0                   # every other logit, including all noncanonical ones: exactly 0


# -- 3. a real model, with and without activation checkpointing ------------------------------------------------------------------------------

def count_layer_entries(model):
    """Per-layer count of forward ENTRIES (a pre-hook, so a recompute that stops early still counts)."""
    counts = [0] * model.config.num_hidden_layers
    for index, layer in enumerate(model.native.esm.encoder.layer):
        layer.register_forward_pre_hook(lambda module, args, index=index: counts.__setitem__(index, counts[index] + 1))
    return counts


def hand_formed_loss(model, condition_indices):
    """The linear-weighted objective of the oracle rows, formed directly from three residue probabilities and hand weights (no loss helper)."""
    logits = model.logits_native_ids(torch.tensor(ORACLE_FORWARDED), condition_indices=condition_indices)
    probabilities = torch.softmax(logits[..., CANONICAL_COLUMNS].float(), dim=-1)
    picks = [(0, 5, "W", 1.0), (1, 1, "D", 0.5), (1, 2, "Y", 0.5)]                     # weights (T - (t - 1)) / T at t = 1, 3 and T = 4
    return -sum(weight * torch.log(probabilities[row, position, CANONICAL_LETTERS.index(residue)])
                for row, position, residue, weight in picks) / 3


@pytest.mark.parametrize("conditioned_model", [False, True], ids=["unconditioned", "conditioned"])
@pytest.mark.parametrize("lora", [None, LORA], ids=["full_ft", "lora"])
def test_the_checkpointed_native_loss_matches_an_uncheckpointed_reference_and_really_recomputes(lora, conditioned_model):
    """The flag must change HOW the layers run (each re-entered in backward), not WHAT is computed (same loss, same named gradients)."""
    reference = native_model(SINGLE, lora=lora, conditioned_model=conditioned_model, weighting="linear")
    if conditioned_model:
        randomise_tables(reference, std=0.4, seed=7)                                   # nonzero, distinct rows in all three tables
    perturb_adapters(reference, seed=11)
    checkpointed = native_model(SINGLE, lora=lora, conditioned_model=conditioned_model, checkpointing=True, weighting="linear")
    checkpointed.load_state_dict(reference.state_dict())
    reference.train()
    checkpointed.train()
    condition_indices = COND if conditioned_model else None
    layers = reference.config.num_hidden_layers
    reference_entries, checkpointed_entries = count_layer_entries(reference), count_layer_entries(checkpointed)

    reference_loss = hand_formed_loss(reference, condition_indices)
    reference_loss.backward()
    assert reference_entries == [1] * layers                                           # the control: nothing is recomputed without the flag

    rng = RecordingDraws(ORACLE_T, ORACLE_UNIFORM, num_timesteps=4)
    loss, diagnostics = checkpointed.diffusion_loss_native_ids(ORACLE_CLEAN, rng=rng, condition_indices=condition_indices)
    assert checkpointed_entries == [1] * layers and diagnostics["active_targets"] == 3     # one forward through every layer
    loss.backward()
    assert checkpointed_entries == [2] * layers                                        # backward re-ran every checkpointed layer exactly once
    assert rng.calls == ["integers", "random"]                                         # ...and never the corruption: the draws were not repeated
    torch.testing.assert_close(loss.detach(), reference_loss.detach(), rtol=1e-5, atol=1e-6)

    reference_grads = {name: p.grad for name, p in reference.named_parameters()}
    checkpointed_grads = {name: p.grad for name, p in checkpointed.named_parameters()}
    assert reference_grads.keys() == checkpointed_grads.keys()
    for name, expected_grad in reference_grads.items():
        assert (expected_grad is None) == (checkpointed_grads[name] is None), name
        if expected_grad is not None:
            torch.testing.assert_close(checkpointed_grads[name], expected_grad, rtol=1e-4, atol=1e-6, msg=name)
    if lora is None:
        assert all(p.requires_grad for p in checkpointed.parameters())
        assert float(checkpointed_grads["native.esm.encoder.layer.0.intermediate.dense.weight"].abs().sum()) > 0.0
    else:
        adapters = {name: g for name, g in checkpointed_grads.items() if ".lora_A" in name or ".lora_B" in name}
        assert len(adapters) == 2 * len(dplm.LORA_TARGETS) * layers and all(g is not None for g in adapters.values())
        assert any(float(g.abs().sum()) > 0.0 for name, g in adapters.items() if ".lora_A" in name)       # observable only because B is nonzero
        assert any(float(g.abs().sum()) > 0.0 for name, g in adapters.items() if ".lora_B" in name)
        frozen = [name for name, p in checkpointed.named_parameters() if not p.requires_grad]
        assert frozen and all(checkpointed_grads[name] is None for name in frozen)      # the frozen base gets no gradient
    if conditioned_model:
        for table, selected in (("condition_family", [0, 1]), ("condition_bin", [0, 2]), ("condition_assay", [0, 1])):
            grad = checkpointed_grads[f"{table}.weight"]
            unselected = [row for row in range(grad.shape[0]) if row not in selected]
            assert unselected and all(float(grad[row].abs().sum()) > 0.0 for row in selected), table
            assert all(float(grad[row].abs().sum()) == 0.0 for row in unselected), table
    else:
        assert all(checkpointed_grads[f"condition_{kind}.weight"] is None for kind in ("family", "bin", "assay"))


# -- 4. zero active targets -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("lora", [None, LORA], ids=["full_ft", "lora"])
def test_zero_active_targets_is_an_attached_exact_zero_with_an_allocated_zero_logit_gradient(lora, monkeypatch):
    """t = (1, 2) < T = 4 gives thresholds 0.25 and 0.5; every eligible uniform is 0.99, above them. Specials and pads draw 0 (below both)
    and must stay unmasked. A detached ``torch.zeros(())`` would raise on backward; the zero must stay attached to the executed forward."""
    model = native_model(SINGLE, lora=lora, conditioned_model=True)
    randomise_tables(model, std=0.4, seed=7)
    perturb_adapters(model, seed=11)
    model.train()
    forwarded, logits_seen = [], []
    real = model.logits_native_ids

    def spy(tokens, **kwargs):
        forwarded.append(tokens.clone())
        out = real(tokens, **kwargs)
        out.retain_grad()
        logits_seen.append(out)
        return out

    monkeypatch.setattr(model, "logits_native_ids", spy)
    uniform = [[0.0, 0.99, 0.99, 0.0, 0.0, 0.99, 0.0], [0.0, 0.99, 0.99, 0.0, 0.0, 0.0, 0.0]]
    rng = RecordingDraws([1, 2], uniform, num_timesteps=4)
    loss, diagnostics = model.diffusion_loss_native_ids(ORACLE_CLEAN, rng=rng, condition_indices=COND)
    assert rng.calls == ["integers", "random"]                                         # the draws are consumed even when nothing is corrupted
    assert len(forwarded) == 1 and torch.equal(forwarded[0], torch.tensor(ORACLE_CLEAN))      # nothing was masked
    assert diagnostics["active_targets"] == 0 and diagnostics["corrupted_fraction"] == 0.0 and diagnostics["mean_timestep"] == 1.5
    assert loss.shape == () and loss.requires_grad and loss.item() == 0.0
    loss.backward()
    grad = logits_seen[0].grad
    assert grad is not None and grad.shape == (2, 7, dplm.DPLM_VOCAB_SIZE) and int(torch.count_nonzero(grad)) == 0
    parameter_grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert parameter_grads and all(int(torch.count_nonzero(g)) == 0 for g in parameter_grads)


# -- 5. bit-exact equivalence with the public path -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("weighting", ["constant", "linear"])
@pytest.mark.parametrize("lora", [None, LORA], ids=["full_ft", "lora"])
def test_the_native_loss_is_bit_identical_to_the_public_loss_on_the_translated_batch(lora, weighting):
    """Same weights, same generator state, same batch: the two entry points must agree byte for byte in the loss, the diagnostics, the
    generator's end state and every parameter gradient. (Test 2 supplies the independent oracle for an error both paths would share.)"""
    public_model = native_model(LEGACY, lora=lora, conditioned_model=True, weighting=weighting, timesteps=6)
    randomise_tables(public_model, std=0.4, seed=7)
    perturb_adapters(public_model, seed=11)
    native_twin = native_model(LEGACY, lora=lora, conditioned_model=True, weighting=weighting, timesteps=6)
    native_twin.load_state_dict(public_model.state_dict())
    public_model.train()
    native_twin.train()
    long_row = list(serial.ablang_token_ids(paired(), masked_sites=()))                # <VH>|<VL>, 25 tokens
    short_row = list(serial.ablang_token_ids(heavy_only(), masked_sites=()))           # <VH>|, 16 tokens, then 9 pads
    public = torch.tensor([long_row, short_row + [serial.ABLANG_PAD_ID] * (len(long_row) - len(short_row))])
    native = dplm.ablang_to_dplm(public)
    initial = np.random.default_rng(123).bit_generator.state
    rng_public, rng_native = np.random.default_rng(123), np.random.default_rng(123)
    assert rng_public.bit_generator.state == rng_native.bit_generator.state == initial

    loss_public, diagnostics_public = public_model.diffusion_loss(public, rng=rng_public, condition_indices=COND)
    loss_native, diagnostics_native = native_twin.diffusion_loss_native_ids(native, rng=rng_native, condition_indices=COND)
    assert loss_public.dtype == loss_native.dtype == torch.float32 and raw(loss_public) == raw(loss_native)
    assert diagnostics_public == diagnostics_native and diagnostics_public["active_targets"] > 0       # non-vacuous: something was corrupted
    assert rng_public.bit_generator.state == rng_native.bit_generator.state and rng_public.bit_generator.state != initial
    loss_public.backward()
    loss_native.backward()
    grads_public = {name: p.grad for name, p in public_model.named_parameters()}
    grads_native = {name: p.grad for name, p in native_twin.named_parameters()}
    assert grads_public.keys() == grads_native.keys()
    assert any(g is not None and int(torch.count_nonzero(g)) > 0 for g in grads_public.values())
    for name, grad in grads_public.items():
        assert (grad is None) == (grads_native[name] is None), name
        if grad is not None:
            assert grad.dtype == grads_native[name].dtype and raw(grad) == raw(grads_native[name]), name
