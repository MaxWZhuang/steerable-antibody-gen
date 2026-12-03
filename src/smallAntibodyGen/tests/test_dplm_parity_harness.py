"""The FIX-09 parity harness on a tiny CPU fixture.

These tests show that the harness builds the registered cases with honest counts, binds its tolerance
before it compares, and tells a faithful implementation from an unfaithful one. They are NOT a parity
record for any pretrained backbone: no pretrained weights and no independent Hugging Face reference
are involved, and the 'reference' below is an in-process surrogate.
"""
from __future__ import annotations

import copy
import json
from unittest import mock

import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import parity

from test_dplm_policy import tiny_config

H, L = serial.HEAVY, serial.LIGHT
NATIVE = {"checkpoint_revision": "tiny-random@seed1", "tokenizer_revision": "vocab-33", "implementation": "DPLMEncoder"}
REFERENCE = {"name": "surrogate", "implementation": "in-process copy", "revision": "n/a"}
TOLERANCE = {"hidden": 1e-5, "logits": 1e-5}
RATIONALE = "fp32 forward through two layers of a tiny model; both sides share kernels, so any gap is a logic difference."


def constructs():
    def build(heavy, light, sites, record):
        return serial.Construct(heavy, light, tuple(sites), source="synthetic", record_id=record)
    return [build("QVQLVESGGGLVQ", "DIQMTQSPSSLSA", [(H, i) for i in range(3, 9)] + [(L, 2), (L, 3)], "paired-long"),
            build("QVQLQESGPG", "EIVLTQSPG", [(H, 2), (H, 3), (H, 4), (L, 1)], "paired-short"),
            build("EVQLVESGGGLVQPG", "", [(H, 4), (H, 5), (H, 6), (H, 7), (H, 8)], "heavy-only")]


@pytest.fixture()
def model():
    native = dplm.NativeDPLM.random_init(tiny_config(), seed=1, std=0.3)
    return native.model.eval()


LAYOUT = "single_eos"          # the Track A layout; the harness is layout-agnostic and the spec must STATE which one it ran


def prespec(path, **overrides):
    kwargs = dict(native=NATIVE, reference=REFERENCE, backend="torch-cpu", dtype="fp32", device="cpu", token_layout=LAYOUT,
                  tolerance=TOLERANCE, rationale=RATIONALE, seed=3)
    kwargs.update(overrides)
    return parity.prespecify(path, **kwargs)


# -- the inputs --------------------------------------------------------------------------------------

def test_every_registered_case_reports_the_counts_that_actually_ran():
    items = constructs()
    cases = parity.build_inputs(items, token_layout=LAYOUT, seed=3)
    assert [c["case"] for c in cases] == ["zero", "low", "intermediate", "high", "complete_editable", "all_nonpadding_tokens"]
    for case in cases:
        ids = case["ids"]
        assert ids.shape[0] == 3 and len(set(case["lengths"])) == 3                   # variable length, one batch
        for row, record, item in zip(ids, case["rows"], items):
            nonpad = row.ne(dplm.DPLM_PAD_ID)
            assert record["nonpadding"] == int(nonpad.sum()) == record["length"] == len(dplm.dplm_token_ids(item, token_layout=LAYOUT))
            assert record["masked"] == int(row.eq(dplm.DPLM_MASK_ID).sum())
            assert record["editable"] == len(item.sites)
            assert not bool(row[nonpad.sum():].ne(dplm.DPLM_PAD_ID).any())               # padding is right-aligned, only padding
            if not case["adversarial"]:
                assert record["masked"] == record["masked_editable"] == int(round(case["fraction"] * record["editable"]))
    by_name = {c["case"]: c for c in cases}
    assert all(r["masked"] == 0 for r in by_name["zero"]["rows"])
    complete = by_name["complete_editable"]
    for row, record, item in zip(complete["ids"], complete["rows"], items):
        assert record["masked"] == record["editable"] and record["realised_fraction"] == 1.0
        assert int(row[0]) == dplm.DPLM_CLS_ID and record["nonpadding"] - record["masked"] > 0     # specials and other residues stay visible
        for site, position in dplm.dplm_positions(item, token_layout=LAYOUT).items():
            assert int(row[position]) == dplm.DPLM_MASK_ID                                          # every editable site, nowhere else
    adversarial = by_name["all_nonpadding_tokens"]
    for row, record in zip(adversarial["ids"], adversarial["rows"]):
        assert record["masked"] == record["nonpadding"] and record["realised_fraction"] is None     # a different case, labelled so
        assert not bool(row[row.ne(dplm.DPLM_PAD_ID)].ne(dplm.DPLM_MASK_ID).any())
    assert [c["case"] for c in cases if c["adversarial"]] == ["all_nonpadding_tokens"]
    # the requested percentages differ from the executed ones only through rounding, and the record says by how much
    assert any(r["realised_fraction"] != r["requested_fraction"] for r in by_name["low"]["rows"])


def test_inputs_are_deterministic_for_a_seed_and_the_seed_matters():
    a, b = parity.build_inputs(constructs(), token_layout=LAYOUT, seed=3), parity.build_inputs(constructs(), token_layout=LAYOUT, seed=3)
    assert all(torch.equal(x["ids"], y["ids"]) for x, y in zip(a, b))
    other = parity.build_inputs(constructs(), token_layout=LAYOUT, seed=4)
    assert not all(torch.equal(x["ids"], y["ids"]) for x, y in zip(a, other))
    with pytest.raises(ValueError, match="editable sites"):
        parity.build_inputs([serial.Construct("QVQL", "DIQ", (), source="s", record_id="x")], token_layout=LAYOUT, seed=0)


# -- the prespecification --------------------------------------------------------------------------------

def test_the_tolerance_is_written_with_its_rationale_before_anything_is_compared_and_cannot_be_edited(tmp_path):
    document = prespec(tmp_path / "spec.json")
    assert document["declared_before_comparison"] is True and parity.load_prespecification(tmp_path / "spec.json") == document
    with pytest.raises(FileExistsError):
        prespec(tmp_path / "spec.json", tolerance={"hidden": 1e-3, "logits": 1e-3})             # a different tolerance, same file
    edited = json.loads((tmp_path / "spec.json").read_text())
    edited["tolerance"]["hidden"] = 0.5
    (tmp_path / "edited.json").write_text(json.dumps(edited))
    with pytest.raises(ValueError, match="no longer prespecified"):
        parity.load_prespecification(tmp_path / "edited.json")


@pytest.mark.parametrize("overrides,message", [
    ({"rationale": "tiny"}, "rationale"), ({"rationale": ""}, "rationale"),
    ({"tolerance": {"hidden": 1e-5}}, "tolerance"), ({"tolerance": {"hidden": 0.0, "logits": 1e-5}}, "tolerance"),
    ({"tolerance": {"hidden": 1e-5, "logits": float("inf")}}, "tolerance"), ({"tolerance": {"hidden": 1, "logits": 1}}, "tolerance"),
    ({"native": {"checkpoint_revision": "x"}}, "native identity"), ({"reference": {"name": "x"}}, "reference identity"),
    ({"mask_cases": [("a", 0.5), ("a", 0.6)]}, "mask cases"), ({"mask_cases": [("a", 1.5)]}, "mask cases"),
])
def test_an_incomplete_or_unjustified_prespecification_is_refused(overrides, message, tmp_path):
    with pytest.raises(ValueError, match=message):
        prespec(tmp_path / "spec.json", **overrides)
    assert not (tmp_path / "spec.json").exists()


# -- the comparison -----------------------------------------------------------------------------------------

def _run(tmp_path, model, reference, **kwargs):
    prespec(tmp_path / "spec.json")
    return parity.run_parity(tmp_path / "spec.json", parity.native_forward(model), reference, constructs(),
                             output=tmp_path / "report.json", invocation="pytest test_dplm_parity_harness", **kwargs)


def test_a_faithful_reference_passes_every_case_and_the_report_binds_its_prespecification_and_scope(tmp_path, model):
    twin = parity.native_forward(copy.deepcopy(model))
    report = _run(tmp_path, model, twin)
    assert report["status"] == "passed" and report["summary"] == {"passed": 6, "failed": 0, "documented_exception": 0}
    spec = parity.load_prespecification(tmp_path / "spec.json")
    assert report["prespecification_sha256"] == spec["sha256"] and report["tolerance"] == spec["tolerance"]
    assert report["rationale"] == RATIONALE and report["native"] == NATIVE and report["reference"] == REFERENCE
    assert report["invocation"] == "pytest test_dplm_parity_harness"
    assert report["environment"]["torch"] == torch.__version__ and report["environment"]["device"] == "cpu"
    assert report["environment"]["dtype"] == "fp32" and "transformers" in report["environment"]
    assert "observed on cpu" in report["scope"] and "torch.float32" in report["scope"] and "no claim about any other device" in report["scope"]
    for case in report["cases"]:
        assert case["comparable_positions"] == sum(r["nonpadding"] for r in case["rows"])      # padding is never compared
        assert all(m["native_finite"] and m["reference_finite"] and m["max_abs_difference"] == 0.0 for m in case["metrics"].values())
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["sha256"] == report["sha256"] and saved["cases"][0]["rows"][0]["nonpadding"] > 0


def test_a_changed_token_dropout_numerator_fails_where_it_matters_and_names_the_cases(tmp_path, model):
    def unfaithful(ids):
        with mock.patch.object(dplm, "TOKEN_DROPOUT_MASK_RATIO_TRAIN", 0.15 * 0.9):      # numerator 0.865, not 0.88
            return parity.native_forward(model)(ids)

    report = _run(tmp_path, model, unfaithful)
    assert report["status"] == "failed" and report["summary"]["failed"] >= 5
    first = report["cases"][0]
    assert first["status"] == "failed" and first["metrics"]["hidden"]["max_abs_difference"] > TOLERANCE["hidden"]
    assert first["why"] == "a difference exceeds the prespecified tolerance"


def test_differences_confined_to_padding_are_not_compared(tmp_path, model):
    base = parity.native_forward(copy.deepcopy(model))

    def garbage_in_padding(ids):
        out = {k: v.clone() for k, v in base(ids).items()}
        pad = ids.eq(dplm.DPLM_PAD_ID)
        out["hidden"][pad] = 1e9
        out["logits"][pad] = float("nan")
        return out

    assert _run(tmp_path, model, garbage_in_padding)["status"] == "passed"


def test_an_undefined_reference_at_the_all_token_boundary_is_a_documented_exception_and_never_a_pass(tmp_path, model):
    base = parity.native_forward(copy.deepcopy(model))

    def undefined_when_everything_is_masked(ids):
        out = {k: v.clone() for k, v in base(ids).items()}
        nonpad = ids.ne(dplm.DPLM_PAD_ID)
        everything = (ids.eq(dplm.DPLM_MASK_ID) | ~nonpad).all(dim=1)
        for key in out:
            out[key][everything] = float("nan")
        return out

    report = _run(tmp_path, model, undefined_when_everything_is_masked)
    adversarial = next(c for c in report["cases"] if c["adversarial"])
    assert adversarial["status"] == "documented_exception" and "stays finite" in adversarial["why"]
    assert all(m["native_finite"] and not m["reference_finite"] for m in adversarial["metrics"].values())
    assert report["status"] == "passed" and report["summary"] == {"passed": 5, "failed": 0, "documented_exception": 1}
    # complete EDITABLE masking is a different case and the reference stays defined there: it is compared, not excused
    assert next(c for c in report["cases"] if c["case"] == "complete_editable")["status"] == "passed"


def test_a_nonfinite_reference_on_a_supported_input_or_a_nonfinite_native_output_fails(tmp_path, model):
    base = parity.native_forward(copy.deepcopy(model))

    def nan_on_a_supported_case(ids):
        out = {k: v.clone() for k, v in base(ids).items()}
        if not bool(ids.eq(dplm.DPLM_MASK_ID).any()):                                         # the zero-mask case
            out["logits"][:, 1] = float("nan")
        return out

    report = _run(tmp_path, model, nan_on_a_supported_case)
    assert report["status"] == "failed" and report["cases"][0]["why"] == "the reference is nonfinite on a supported input"

    gone_bad = copy.deepcopy(model)                                                            # a REAL native whose encoder output goes bad
    gone_bad.forward = lambda ids, **kwargs: {"last_hidden_state": torch.full((*ids.shape, 32), float("inf")),
                                              "logits": torch.zeros(*ids.shape, 33)}
    with pytest.raises(FileExistsError):                                                       # a second report at the same path
        parity.run_parity(tmp_path / "spec.json", parity.native_forward(gone_bad), base, constructs(), output=tmp_path / "report.json")
    broken = parity.run_parity(tmp_path / "spec.json", parity.native_forward(gone_bad), base, constructs(), output=tmp_path / "report2.json")
    assert broken["status"] == "failed" and broken["cases"][0]["why"].startswith("the native output is not finite")


def test_without_a_reference_the_report_is_incomplete_and_says_why(tmp_path, model):
    report = _run(tmp_path, model, None)
    assert report["status"] == "incomplete" and report["cases"] == [] and "no parity is claimed" in report["why"]


def test_an_edited_prespecification_stops_the_run_before_anything_is_compared(tmp_path, model):
    prespec(tmp_path / "spec.json")
    document = json.loads((tmp_path / "spec.json").read_text())
    document["tolerance"] = {"hidden": 10.0, "logits": 10.0}
    (tmp_path / "spec.json").write_text(json.dumps(document))
    calls = []
    with pytest.raises(ValueError, match="no longer prespecified"):
        parity.run_parity(tmp_path / "spec.json", lambda ids: calls.append("native"), lambda ids: calls.append("reference"),
                          constructs(), output=tmp_path / "report.json")
    assert calls == [] and not (tmp_path / "report.json").exists()
