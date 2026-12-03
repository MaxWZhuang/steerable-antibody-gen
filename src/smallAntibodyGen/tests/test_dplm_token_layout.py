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
import dataclasses
import json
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
