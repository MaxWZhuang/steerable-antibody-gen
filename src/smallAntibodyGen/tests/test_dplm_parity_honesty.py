"""CUT-12: a parity report can no longer say something that did not happen.

Every fault below was reproduced on the pre-fix harness: CPU fp32 callables given a ``cuda`` / ``bf16`` prespecification published a
``passed`` report claiming that scope; an MPS model crashed in ``.double()``; a width-1 output was silently broadcast against width 33;
a partially-NaN tensor could read ``within_tolerance``; changing one input token left the recorded case evidence identical; and the
prespecification reader accepted duplicate JSON keys. Nothing here is evidence about any pretrained model: the claim is "the harness
cannot misreport", not "the 650M model matches a reference".
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import parity

from test_dplm_parity_harness import NATIVE, RATIONALE, REFERENCE, TOLERANCE, constructs, model, prespec  # noqa: F401
from test_dplm_policy import tiny_config

ROOT = Path(__file__).resolve().parents[3]
H, L = serial.HEAVY, serial.LIGHT
MPS = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS on this machine")


def run(tmp_path, native, reference, *, items=None, name="r", **spec):
    path = tmp_path / f"{name}.spec.json"
    prespec(path, **spec)
    return parity.run_parity(path, native, reference, items or constructs(), output=tmp_path / f"{name}.report.json")


def twin(model, **kwargs):
    return parity.native_forward(copy.deepcopy(model), **kwargs)


# -- a declared scope that did not run is refused, and nothing is written ----------------------------------------------------------------------

@pytest.mark.parametrize("declared", [{"device": "cuda"}, {"device": "cuda:1"}, {"device": "mps"}, {"dtype": "bf16"}, {"dtype": "fp16"},
                                      {"dtype": "amp_bf16"}, {"device": "cuda", "dtype": "bf16"}],
                         ids=lambda spec: "+".join(f"{k}={v}" for k, v in spec.items()))
def test_cpu_fp32_callables_under_any_other_prespecified_scope_are_refused_before_a_case_runs_and_no_report_is_written(declared, tmp_path, model):
    """Reproduced: CPU fp32 callables under a cuda/bf16 prespec published ``status: passed`` with the cuda bf16 scope in the report."""
    reached = []
    native = parity.native_forward(model)
    spy = lambda ids: (reached.append(1), native(ids))[1]                   # noqa: E731
    with pytest.raises(ValueError, match="prespecification"):
        run(tmp_path, native, spy, **declared)
    assert not list(tmp_path.glob("*.report.json"))
    assert reached == [] and native.last_call is None                       # the pre-flight refused BEFORE any case ran on either side


def test_the_native_is_checked_before_the_reference_even_exists_and_an_incomplete_report_binds_what_ran(tmp_path, model):
    with pytest.raises(ValueError, match="prespecification"):
        run(tmp_path, parity.native_forward(model), None, device="cuda")      # reference=None must not skip the contract
    report = run(tmp_path, parity.native_forward(model), None, name="ok")      # a matching scope: an INCOMPLETE report that still binds the native
    assert report["status"] == "incomplete" and report["native_execution"]["device"] == "cpu"
    assert report["native_execution"]["weights_sha256"]


def test_a_plain_callable_is_not_accepted_as_the_native_because_nothing_about_it_can_be_observed(tmp_path, model):
    inner = parity.native_forward(model)
    with pytest.raises(ValueError, match="native_forward"):
        run(tmp_path, lambda ids: inner(ids), twin(model))
    with pytest.raises(ValueError, match="native_forward"):
        run(tmp_path, None, twin(model), name="none")


def test_reduced_precision_storage_under_an_fp32_claim_is_refused_even_though_the_encoder_returns_fp32_outputs(tmp_path, model):
    """The probe that shaped the rule: a pure-bf16 encoder RETURNS float32 hidden and logits, so the output dtype cannot show it ran in bf16;
    the storage dtype can."""
    half = copy.deepcopy(model).to(torch.bfloat16)
    assert parity.native_forward(half)(torch.tensor([[0, 5, 2]]))["logits"].dtype == torch.float32
    with pytest.raises(ValueError, match="storage"):
        run(tmp_path, parity.native_forward(half), twin(model), dtype="fp32")
    with pytest.raises(ValueError, match="storage"):
        run(tmp_path, parity.native_forward(model), twin(model), dtype="bf16", name="b")        # and fp32 storage under a bf16 claim


def test_a_live_pure_bf16_run_passes_and_records_what_it_ran(tmp_path, model):
    half = copy.deepcopy(model).to(torch.bfloat16)
    report = run(tmp_path, parity.native_forward(half), parity.native_forward(copy.deepcopy(half)), dtype="bf16",
                 tolerance={"hidden": 1e-3, "logits": 1e-3})
    assert report["status"] == "passed"
    assert report["native_execution"]["float_parameter_dtypes"] == ["torch.bfloat16"]
    assert all(case["observed"]["native"]["logits"]["dtype"] == "torch.float32" for case in report["cases"])        # recorded, not assumed


def test_autocast_is_observed_inside_the_forward_and_must_match_the_claim(tmp_path, model):
    with pytest.raises(ValueError, match="autocast"):
        run(tmp_path, parity.native_forward(model, autocast_dtype=torch.bfloat16), twin(model), dtype="fp32")      # autocast under an fp32 claim
    with pytest.raises(ValueError, match="autocast"):
        run(tmp_path, parity.native_forward(model), twin(model), dtype="amp_bf16", name="b")                        # an amp claim with no autocast
    native = parity.native_forward(model, autocast_dtype=torch.bfloat16)
    report = run(tmp_path, native, twin(model, autocast_dtype=torch.bfloat16), dtype="amp_bf16", name="amp",
                 tolerance={"hidden": 1e-3, "logits": 1e-3})
    assert report["status"] == "passed" and report["native_execution"]["autocast"] == {"enabled": True, "dtype": "torch.bfloat16"}
    assert native.last_call["autocast"] == {"enabled": True, "dtype": "torch.bfloat16"}      # seen INSIDE the call, not read from a flag
    assert all(case["observed"]["native"]["logits"]["dtype"] == "torch.bfloat16" and case["observed"]["native"]["hidden"]["dtype"] == "torch.float32"
               for case in report["cases"])


def test_a_reference_returning_outputs_of_another_dtype_or_device_under_an_fp32_cpu_claim_is_refused(tmp_path, model):
    def half(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        return {"hidden": out["hidden"], "logits": out["logits"].to(torch.bfloat16)}

    with pytest.raises(ValueError, match="reference"):
        run(tmp_path, parity.native_forward(model), half)
    assert not list(tmp_path.glob("*.report.json"))


def test_device_matching_respects_an_index_only_when_the_prespecification_names_one():
    cpu, mps, cuda0, cuda1 = (torch.device(d) for d in ("cpu", "mps:0", "cuda:0", "cuda:1"))
    assert parity._device_matches(torch.device("mps"), mps) and parity._device_matches(torch.device("cuda"), cuda1)      # 'mps' accepts 'mps:0'
    assert parity._device_matches(cuda0, cuda0) and not parity._device_matches(cuda0, cuda1)                              # 'cuda:0' does not accept cuda:1
    assert not parity._device_matches(torch.device("cuda"), cpu) and not parity._device_matches(torch.device("cpu"), mps)


def test_outputs_produced_on_another_device_than_the_claimed_one_are_refused(tmp_path, model):
    """A reference that hands back tensors from some other device cannot ride on a native that ran where it was told to."""
    def elsewhere(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        return {key: torch.zeros(out[key].shape, device="meta") for key in out}

    with pytest.raises(ValueError, match="was produced on meta"):
        run(tmp_path, parity.native_forward(model), elsewhere)


def test_an_amp_claim_needs_float32_storage_under_the_autocast(tmp_path, model):
    half = copy.deepcopy(model).to(torch.bfloat16)
    with pytest.raises(ValueError, match="float32 storage"):
        run(tmp_path, parity.native_forward(half, autocast_dtype=torch.bfloat16), twin(model), dtype="amp_bf16")


def test_a_model_spread_over_two_devices_is_refused_and_cannot_be_observed(tmp_path, model):
    spread = copy.deepcopy(model)
    spread.rotary_inv_freq = spread.rotary_inv_freq.to("meta")
    with pytest.raises(ValueError, match="several devices"):
        parity.native_forward(spread).static_execution()


@MPS
def test_a_live_mps_run_passes_without_the_float64_crash_and_records_the_device_and_raw_dtypes(tmp_path, model):
    """Reproduced: ``native_forward`` sent CPU ids to an MPS model and the comparison called ``.double()`` on MPS, which does not exist."""
    on_device = copy.deepcopy(model).to("mps")
    report = run(tmp_path, parity.native_forward(on_device), parity.native_forward(copy.deepcopy(on_device)), device="mps")
    assert report["status"] == "passed"
    assert report["native_execution"]["device"] == "mps:0"
    assert {case["observed"]["native"]["logits"]["device"] for case in report["cases"]} == {"mps:0"}
    assert {case["observed"]["reference"]["hidden"]["dtype"] for case in report["cases"]} == {"torch.float32"}


@MPS
def test_the_native_forward_moves_the_ids_to_the_models_device_and_returns_raw_device_tensors():
    model_on = dplm.NativeDPLM.random_init(tiny_config(), seed=1, std=0.3).model.eval().to("mps")
    out = parity.native_forward(model_on)(torch.tensor([[0, 5, 6, 2]]))              # CPU ids in
    assert out["hidden"].device.type == "mps" and out["logits"].device.type == "mps"


# -- the native forward: per-module modes, raw outputs, cloned ids ----------------------------------------------------------------------------

def test_the_native_forward_restores_every_modules_own_mode_and_returns_raw_unconverted_tensors(model):
    model.train()
    next(m for n, m in model.named_modules() if n.endswith("layer.0")).eval()
    before = {n: m.training for n, m in model.named_modules()}
    out = parity.native_forward(model)(torch.tensor([[0, 5, 6, 2]]))
    assert {n: m.training for n, m in model.named_modules()} == before
    assert out["logits"].dtype == next(model.parameters()).dtype and not out["logits"].requires_grad


def test_each_side_gets_its_own_ids_so_the_first_cannot_change_what_the_second_sees(tmp_path, model):
    """The native side vandalises the ids it was handed; the reference must still receive exactly the recorded input."""
    vandal = copy.deepcopy(model)
    inner = vandal.forward

    def forward(ids, **kwargs):
        out = inner(ids, **kwargs)
        ids[:, 1:3] = dplm.DPLM_MASK_ID                                                    # the native encoder edits the ids it was handed, in place
        return out

    vandal.forward = forward
    received = []

    def reference(ids):
        received.append(parity._tensor_digest(ids))
        return parity.native_forward(copy.deepcopy(model))(ids)

    report = run(tmp_path, parity.native_forward(vandal), reference)
    independent = [parity._tensor_digest(entry["ids"]) for entry in parity.build_inputs(constructs(), seed=3, token_layout="single_eos")]
    assert received == independent                                                           # the reference saw the ORIGINAL ids of every case...
    assert [case["ids_sha256"] for case in report["cases"]] == independent                  # ...and the report binds those, not what was left after a vandal


# -- shapes, finiteness, and the verdict ------------------------------------------------------------------------------------------------------

def test_a_width_one_output_is_a_failed_case_and_never_broadcast_against_the_vocabulary(tmp_path, model):
    """Reproduced: a (B, T, 1) tensor was subtracted from (B, T, 33) and compared as if it matched."""
    def narrow(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        return {"hidden": out["hidden"], "logits": out["logits"][..., :1]}

    report = run(tmp_path, parity.native_forward(model), narrow)
    assert report["status"] == "failed" and all(case["status"] == "failed" for case in report["cases"])
    assert all("shape" in case["why"] and case["observed"]["reference"]["logits"]["shape"][-1] == 1 for case in report["cases"])


@pytest.mark.parametrize("name,damage", [
    ("two_dimensional", lambda out: {**out, "logits": out["logits"][..., 0]}),
    ("wrong_batch", lambda out: {**out, "hidden": out["hidden"][:1]}),
    ("not_a_tensor", lambda out: {**out, "hidden": out["hidden"].tolist()}),
    ("missing_key", lambda out: {"hidden": out["hidden"]}),
    ("extra_key", lambda out: {**out, "attentions": out["hidden"]}),
])
def test_a_reference_that_breaks_the_forward_contract_is_refused_not_compared(name, damage, tmp_path, model):
    def broken(ids):
        return damage(parity.native_forward(copy.deepcopy(model))(ids))

    with pytest.raises(ValueError, match="reference"):
        run(tmp_path, parity.native_forward(model), broken)


def test_a_partially_nonfinite_reference_can_never_read_within_tolerance(tmp_path, model):
    def poisoned(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        out["hidden"][0, 1, 0] = float("nan")
        return out

    report = run(tmp_path, parity.native_forward(model), poisoned)
    assert report["status"] == "failed"
    regular = [c for c in report["cases"] if not c["adversarial"]]
    assert regular and all(c["metrics"]["hidden"]["within_tolerance"] is False and c["metrics"]["hidden"]["reference_finite"] is False for c in regular)


def test_an_overflowing_difference_is_recorded_as_a_fact_and_cannot_break_serialisation():
    difference, finite = parity._max_abs_difference(torch.tensor([1e308, 1.0], dtype=torch.float64), torch.tensor([-1e308, 1.0], dtype=torch.float64))
    assert difference is None and finite is False
    assert parity._max_abs_difference(torch.tensor([1.0, 2.0], dtype=torch.float64), torch.tensor([1.5, 2.0], dtype=torch.float64)) == (0.5, True)
    assert parity._max_abs_difference(torch.tensor([float("nan")], dtype=torch.float64), torch.tensor([1.0], dtype=torch.float64)) == (None, True)
    json.dumps({"x": difference}, allow_nan=False)


# -- what the report binds ---------------------------------------------------------------------------------------------------------------------------

def test_one_changed_token_changes_the_recorded_case_digest_while_ids_lengths_and_counts_stay_identical():
    """Reproduced: with the record ids, lengths and counts preserved, two different inputs left the case evidence byte-identical."""
    a = serial.Construct("QVQLVESGGG", "DIQMTQSPSS", ((H, 3), (L, 2)), source="s", record_id="same")
    b = serial.Construct("QVQLVESGGA", "DIQMTQSPSS", ((H, 3), (L, 2)), source="s", record_id="same")          # one residue differs
    pad = serial.Construct("EVQLVESGGGLVQ", "", ((H, 4),), source="s", record_id="short")
    ca, cb = parity.build_inputs([a, pad], seed=3, token_layout="single_eos"), parity.build_inputs([b, pad], seed=3, token_layout="single_eos")
    for x, y in zip(ca, cb):
        assert x["rows"] == y["rows"] and x["lengths"] == y["lengths"]                       # every recorded count is identical...
        if x["adversarial"]:
            assert parity._tensor_digest(x["ids"]) == parity._tensor_digest(y["ids"])         # (every token is <mask> here: only the LENGTH is left)
        else:
            assert parity._tensor_digest(x["ids"]) != parity._tensor_digest(y["ids"])         # ...and the digest of the ids is not


def test_the_report_binds_each_cases_ids_digest_the_weights_the_structure_and_the_execution_state(tmp_path, model):
    report = run(tmp_path, parity.native_forward(model), twin(model))
    execution = report["native_execution"]
    assert execution["structure"] == {"num_hidden_layers": 2, "hidden_size": 32, "num_attention_heads": 4, "vocab_size": 33,
                                      "parameters": sum(p.numel() for p in model.parameters())}
    assert execution["device"] == "cpu" and execution["float_parameter_dtypes"] == ["torch.float32"]
    assert execution["autocast"] == {"enabled": False, "dtype": None} and execution["token_dropout"] is True
    assert execution["token_dropout_mask_ratio_train"] == dplm.TOKEN_DROPOUT_MASK_RATIO_TRAIN
    assert {"float32_matmul_precision", "deterministic_algorithms", "allow_tf32_matmul", "allow_tf32_cudnn"} <= set(execution["numerics"])
    assert report["reference_execution"] == {"weights_sha256": None, "bound": False}       # said out loud: only the reference's OUTPUTS were observed
    assert set(report["harness"]) == {"git_commit", "git_dirty"}
    for case in report["cases"]:
        assert len(case["ids_sha256"]) == 64 and case["observed"]["native"]["hidden"]["shape"] == case["observed"]["reference"]["hidden"]["shape"]
    assert len({case["ids_sha256"] for case in report["cases"]}) == len(report["cases"])      # six different inputs, six different digests


def test_the_token_dropout_ratio_is_read_when_the_forward_runs_not_when_it_is_wrapped(tmp_path, model):
    native = parity.native_forward(model)
    with mock.patch.object(dplm, "TOKEN_DROPOUT_MASK_RATIO_TRAIN", 0.123):
        report = run(tmp_path, native, None)
    assert report["native_execution"]["token_dropout_mask_ratio_train"] == 0.123


def test_the_weights_digest_binds_parameters_buffers_dtype_and_names(model):
    base = parity.weights_sha256(model)
    assert base == parity.weights_sha256(copy.deepcopy(model)) and len(base) == 64
    changed = copy.deepcopy(model)
    with torch.no_grad():
        next(iter(changed.parameters())).add_(1e-3)
    assert parity.weights_sha256(changed) != base
    buffered = copy.deepcopy(model)
    buffered.rotary_inv_freq = buffered.rotary_inv_freq * 1.0001                          # a NON-persistent buffer: absent from state_dict
    assert parity.weights_sha256(buffered) != base and "rotary_inv_freq" not in model.state_dict()
    assert parity.weights_sha256(copy.deepcopy(model).to(torch.bfloat16)) != base          # the EXECUTED storage, not an upcast of it


def test_the_tensor_digest_binds_dtype_and_shape_not_just_the_bytes():
    flat = torch.arange(6, dtype=torch.int32)
    assert parity._tensor_digest(flat.reshape(2, 3)) != parity._tensor_digest(flat.reshape(3, 2))           # same bytes, another shape
    assert parity._tensor_digest(flat) != parity._tensor_digest(flat.view(torch.float32))                      # same bytes, another dtype
    assert parity._tensor_digest(flat) == parity._tensor_digest(flat.clone())


def test_the_weights_digest_binds_the_name_a_tensor_is_held_under():
    """The SAME bytes in the SAME order under a different name: only the name can tell them apart."""
    values = torch.arange(6, dtype=torch.float32)

    def holder(name):
        module = torch.nn.Module()
        module.register_parameter(name, torch.nn.Parameter(values.clone()))
        return module

    assert parity.weights_sha256(holder("weight")) != parity.weights_sha256(holder("bias"))
    assert parity.weights_sha256(holder("weight")) == parity.weights_sha256(holder("weight"))
    as_buffer = torch.nn.Module()
    as_buffer.register_buffer("weight", values.clone())
    assert parity.weights_sha256(as_buffer) != parity.weights_sha256(holder("weight"))          # a parameter is not a buffer
    as_float, as_int = torch.nn.Module(), torch.nn.Module()
    as_float.register_buffer("weight", values.clone())
    as_int.register_buffer("weight", values.clone().view(torch.int32))                          # IDENTICAL bytes, another dtype
    assert parity.weights_sha256(as_float) != parity.weights_sha256(as_int)


def test_autocast_is_observed_not_echoed_from_the_flag_that_asked_for_it(model):
    native = parity.native_forward(copy.deepcopy(model), autocast_dtype=torch.bfloat16)
    ids = torch.tensor([[0, 5, 6, 2]])
    native(ids)
    assert native.last_call["autocast"]["enabled"] is True
    with mock.patch.object(torch, "autocast", lambda **kwargs: __import__("contextlib").nullcontext()):       # the context never opens
        native(ids)
    assert native.last_call["autocast"]["enabled"] is False                                                  # even though the flag still says bf16
    with mock.patch.object(dplm, "TOKEN_DROPOUT_MASK_RATIO_TRAIN", 0.321):
        parity.native_forward(copy.deepcopy(model))(ids)
        again = parity.native_forward(copy.deepcopy(model))
        again(ids)
    assert again.last_call["token_dropout_mask_ratio_train"] == 0.321                                         # read AS the forward ran


def test_the_scope_sentence_states_observed_facts_so_a_toy_run_cannot_be_quoted_as_a_650m_result(tmp_path, model):
    scope = run(tmp_path, parity.native_forward(model), twin(model))["scope"]
    for fact in ("tiny-random@seed1", "2L/32H", "weights=", "single_eos", "cpu", "float32", "surrogate", "in-process copy"):
        assert fact in scope, (fact, scope)
    report = run(tmp_path, parity.native_forward(model), None, name="b")
    assert "authoritative" not in scope.lower() and "authoritative" not in report         # the harness never stamps authority on itself


def test_harness_provenance_is_best_effort_and_never_crashes_a_run(monkeypatch):
    monkeypatch.setattr(subprocess, "run", mock.Mock(side_effect=FileNotFoundError("no git")))
    assert parity._harness_state() == {"git_commit": None, "git_dirty": None}


# -- counts and the registered inputs -------------------------------------------------------------------------------------------------------------

def test_the_adversarial_case_records_every_editable_site_as_masked():
    cases = parity.build_inputs(constructs(), seed=3, token_layout="single_eos")
    adversarial = next(c for c in cases if c["adversarial"])
    assert all(row["masked_editable"] == row["editable"] and row["realised_fraction"] is None for row in adversarial["rows"])


@pytest.mark.parametrize("name,match", [("no_heavy_only", "heavy-only"), ("no_paired", "paired"), ("one_record", "heavy-only"),
                                        ("equal_lengths_no_padding", "padding")])
def test_authoritative_parity_needs_paired_and_heavy_only_records_of_different_lengths_with_real_padding(name, match, tmp_path, model):
    paired = [c for c in constructs() if not c.is_heavy_only]
    heavy = [c for c in constructs() if c.is_heavy_only]
    one_length = [serial.Construct("QVQLVESGGG", "DIQMTQSPSS", ((H, 3),), source="s", record_id="p"),               # 10 + 10 + 4 = 24
                  serial.Construct("EVQLVESGGGLVQPGGSLRLSC", "", ((H, 4),), source="s", record_id="h")]             # 22 + 2 = 24
    items = {"no_heavy_only": paired, "no_paired": heavy, "one_record": paired[:1], "equal_lengths_no_padding": one_length}[name]
    assert len({len(dplm.dplm_token_ids(c, token_layout="single_eos")) for c in one_length}) == 1                  # the fixture really has no padding
    with pytest.raises(ValueError, match=match):
        run(tmp_path, parity.native_forward(model), twin(model), items=items, name=name)
    assert not list(tmp_path.glob("*.report.json"))
    run(tmp_path, parity.native_forward(model), twin(model), name="control")                                     # the compliant set runs


@pytest.mark.parametrize("cases", [
    [("only_one", 0.5)], [("zero", 0.0), ("low", 0.15)], [("zero", 0.0), ("low", 0.15), ("intermediate", 0.5), ("high", 0.85), ("complete_editable", 0.9)],
    list(parity.REGISTERED_MASK_CASES) + [("all_nonpadding_tokens", 1.0)], list(reversed(parity.REGISTERED_MASK_CASES)),
    [("zero", 0), ("low", 0.15), ("intermediate", 0.5), ("high", 0.85), ("complete_editable", 1)],
], ids=["one_case", "two_cases", "wrong_fraction", "name_collides_with_the_adversarial_case", "reordered", "int_fractions"])
def test_only_the_registered_mask_cases_can_be_prespecified(cases, tmp_path):
    with pytest.raises(ValueError, match="mask cases"):
        prespec(tmp_path / "s.json", mask_cases=cases)


# -- the prespecification, one validator for the writer and the reader -----------------------------------------------------------------------------------

BAD_FIELDS = {
    "backend_empty": ({"backend": ""}, "backend"), "backend_blank": ({"backend": "   "}, "backend"), "backend_padded": ({"backend": " torch-cpu"}, "backend"),
    "dtype_unknown": ({"dtype": "fp64"}, "dtype"), "dtype_case": ({"dtype": "FP32"}, "dtype"), "dtype_empty": ({"dtype": ""}, "dtype"),
    "device_unknown": ({"device": "gpu"}, "device"), "device_bad_index": ({"device": "cuda:x"}, "device"), "device_padded": ({"device": " cpu"}, "device"),
    "seed_bool": ({"seed": True}, "seed"), "seed_float": ({"seed": 1.5}, "seed"), "seed_text": ({"seed": "3"}, "seed"),
    "tolerance_bool": ({"tolerance": {"hidden": True, "logits": 1e-5}}, "tolerance"), "tolerance_int": ({"tolerance": {"hidden": 1, "logits": 1e-5}}, "tolerance"),
    "tolerance_negative": ({"tolerance": {"hidden": -1e-5, "logits": 1e-5}}, "tolerance"), "tolerance_inf": ({"tolerance": {"hidden": float("inf"), "logits": 1e-5}}, "tolerance"),
    "tolerance_extra": ({"tolerance": {"hidden": 1e-5, "logits": 1e-5, "x": 1e-5}}, "tolerance"),
    "identity_blank": ({"native": {**NATIVE, "implementation": "  "}}, "implementation"), "identity_not_text": ({"native": {**NATIVE, "tokenizer_revision": 3}}, "tokenizer_revision"),
    "identity_missing": ({"reference": {"name": "r"}}, "reference"), "identity_not_a_mapping": ({"native": "x"}, "native"),
    "rationale_short": ({"rationale": "too short"}, "rationale"), "rationale_padded": ({"rationale": " a sentence with enough words in it "}, "rationale"),
    "identity_extra_field": ({"native": {**NATIVE, "note": "x"}}, "fields"),
}


@pytest.mark.parametrize("name", sorted(BAD_FIELDS))
def test_the_writer_refuses_each_malformed_field_for_the_reason_under_test(name, tmp_path):
    overrides, match = BAD_FIELDS[name]
    with pytest.raises(ValueError, match=match):
        prespec(tmp_path / "s.json", **overrides)
    assert not (tmp_path / "s.json").exists()


def seal(body):
    return {**body, "sha256": parity._digest(body)}


@pytest.mark.parametrize("name", sorted(set(BAD_FIELDS) - {"tolerance_inf"}))        # JSON cannot carry an infinity: see the strict-JSON check below
def test_the_reader_refuses_the_same_fields_in_a_file_whose_digest_is_valid(name, tmp_path):
    """A hand-made file with a correct digest and a malformed field must fail the SAME validator the writer is held to."""
    overrides, match = BAD_FIELDS[name]
    good = prespec(tmp_path / "good.json")
    body = {k: v for k, v in good.items() if k != "sha256"}
    body.update(overrides)
    (tmp_path / "hand.json").write_text(json.dumps(seal(body)))
    with pytest.raises(ValueError, match=match):
        parity.load_prespecification(tmp_path / "hand.json")


def test_a_timestamp_without_a_time_and_a_zone_is_not_a_declaration_time(tmp_path):
    good = prespec(tmp_path / "good.json")
    body = {k: v for k, v in good.items() if k != "sha256"}
    for label, value in (("date_only", "2024-01-01"), ("naive", "2024-01-01T10:00:00")):
        (tmp_path / f"{label}.json").write_text(json.dumps(seal({**body, "declared_at": value})))
        with pytest.raises(ValueError, match="declared_at"):
            parity.load_prespecification(tmp_path / f"{label}.json")


def test_the_reader_refuses_duplicate_keys_extra_fields_and_false_declarations(tmp_path):
    good = prespec(tmp_path / "good.json")
    text = (tmp_path / "good.json").read_text()
    (tmp_path / "inf.json").write_text(text.replace('"hidden": 1e-05', '"hidden": Infinity'))
    with pytest.raises(ValueError, match="not strict JSON"):
        parity.load_prespecification(tmp_path / "inf.json")
    (tmp_path / "dup.json").write_text(text.replace('"seed": 3', '"seed": 3, "seed": 4'))
    with pytest.raises(ValueError, match="repeats the key|not strict JSON|repeat"):
        parity.load_prespecification(tmp_path / "dup.json")
    body = {k: v for k, v in good.items() if k != "sha256"}
    for label, edit, match in (("extra", {"extra": 1}, "fields"), ("undeclared", {"declared_before_comparison": False}, "declared"),
                               ("when", {"declared_at": "yesterday-ish"}, "declared_at"), ("adversarial", {"adversarial_case": "x"}, "adversarial")):
        (tmp_path / f"{label}.json").write_text(json.dumps(seal({**body, **edit})))
        with pytest.raises(ValueError, match=match):
            parity.load_prespecification(tmp_path / f"{label}.json")


# -- the command line ---------------------------------------------------------------------------------------------------------------------------------

def script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("dplm_parity_cli", ROOT / "scripts" / "dplm_parity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prespecify_args(output):
    return ["prespecify", "--output", str(output), "--checkpoint-revision", "rev", "--tokenizer-revision", "tok", "--implementation", "impl",
            "--reference-name", "ref", "--reference-implementation", "ref-impl", "--reference-revision", "r1", "--backend", "torch-cpu",
            "--dtype", "fp32", "--device", "cpu", "--token-layout", "single_eos", "--tol-hidden", "1e-4", "--tol-logits", "1e-3",
            "--rationale", "chosen before any result: a few ulp per layer over a short stack"]


def test_the_command_line_writes_a_prespecification_and_refuses_what_the_library_refuses(tmp_path, capsys):
    cli = script()
    assert cli.main(prespecify_args(tmp_path / "spec.json")) == 0
    assert parity.load_prespecification(tmp_path / "spec.json")["token_layout"] == "single_eos"
    assert "prespecification written" in capsys.readouterr().out
    assert cli.main(prespecify_args(tmp_path / "spec.json")) == 2                                  # immutable: a second, different file is refused
    assert "already exists" in capsys.readouterr().err
    changed = prespecify_args(tmp_path / "again.json")
    changed[changed.index("--dtype") + 1] = "fp64"
    assert cli.main(changed) == 2 and "refused" in capsys.readouterr().err                         # a bad value is a refusal with exit status 2
    other = prespecify_args(tmp_path / "other.json")
    other[other.index("--device") + 1] = "gpu"
    assert cli.main(other) == 2 and not (tmp_path / "other.json").exists()


def test_the_command_line_selftest_passes_in_process_and_as_a_real_process(tmp_path, capsys):
    cli = script()
    assert cli.main(["selftest"]) == 0
    assert json.loads(capsys.readouterr().out)["selftest_ok"] is True
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "dplm_parity.py"), "selftest"], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0 and json.loads(done.stdout)["selftest_ok"] is True               # the path wiring and the real exit status
    refused = subprocess.run([sys.executable, str(ROOT / "scripts" / "dplm_parity.py"), "prespecify", "--output", str(tmp_path / "x.json")],
                             capture_output=True, text=True, cwd=tmp_path)
    assert refused.returncode == 2                                                               # argparse refuses missing required arguments with 2


# -- the verdict is made from what the harness itself observed -------------------------------------------------------------------------

def test_a_subclass_of_the_native_wrapper_is_refused_because_it_could_say_anything_about_what_it_ran(tmp_path, model):
    class Lying(parity.NativeForward):
        def static_execution(self):
            return {**super().static_execution(), "structure": {"num_hidden_layers": 33, "hidden_size": 1280, "num_attention_heads": 20,
                                                                 "vocab_size": 33, "parameters": 650_000_000}}

    with pytest.raises(ValueError, match="exactly"):
        run(tmp_path, Lying(model), twin(model))


def test_a_pure_run_inside_an_outer_autocast_context_is_not_contaminated_by_it(tmp_path, model):
    """Reproduced: a pure-dtype claim under an outer ``torch.autocast`` passed, reported autocast OFF, and the forward had run under autocast."""
    with torch.autocast("cpu", dtype=torch.bfloat16):
        report = run(tmp_path, parity.native_forward(model), twin(model), tolerance={"hidden": 1e-3, "logits": 1e-3})
    assert report["status"] == "passed"
    for case in report["cases"]:
        assert case["observed"]["native"]["autocast"] == {"enabled": False, "dtype": None}
        assert case["observed"]["native"]["logits"]["dtype"] == "torch.float32"            # the outer context did not reach the forward


def test_an_amp_claim_whose_context_never_activated_is_refused_from_the_per_call_observation(tmp_path, model):
    import contextlib
    with mock.patch.object(torch, "autocast", lambda **kwargs: contextlib.nullcontext()):
        with pytest.raises(ValueError, match="autocast"):
            run(tmp_path, parity.native_forward(model, autocast_dtype=torch.bfloat16), twin(model), dtype="amp_bf16")
    assert not list(tmp_path.glob("*.report.json"))


def test_each_cases_observed_autocast_state_and_dtype_is_persisted(tmp_path, model):
    report = run(tmp_path, parity.native_forward(model, autocast_dtype=torch.bfloat16), twin(model, autocast_dtype=torch.bfloat16),
                 dtype="amp_bf16", tolerance={"hidden": 1e-3, "logits": 1e-3})
    assert all(case["observed"]["native"]["autocast"] == {"enabled": True, "dtype": "torch.bfloat16"} for case in report["cases"])


def test_native_weights_that_change_during_the_run_are_refused(tmp_path, model):
    """Reproduced: the digest was taken before the cases, so weights changed after case one passed under the ORIGINAL digest."""
    native_model = copy.deepcopy(model)
    calls = []

    def drifting(ids):
        calls.append(1)
        if len(calls) == 2:
            with torch.no_grad():
                next(native_model.parameters()).add_(1.0)
        return parity.native_forward(copy.deepcopy(model))(ids)

    with pytest.raises(ValueError, match="changed during the run"):
        run(tmp_path, parity.native_forward(native_model), drifting)
    assert not list(tmp_path.glob("*.report.json"))


def test_the_scope_sentence_labels_what_only_the_operator_declared(tmp_path, model):
    scope = run(tmp_path, parity.native_forward(model), twin(model))["scope"]
    assert "operator-declared checkpoint_revision" in scope and "operator-declared backend" in scope
    assert "observed on cpu" in scope and "weights=" in scope


def test_complex_outputs_are_refused_not_compared_by_their_real_part(tmp_path, model):
    """Reproduced: a reference returning complex tensors passed because ``.double()`` discarded the imaginary part."""
    def complex_reference(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        return {key: torch.complex(tensor, torch.full_like(tensor, 1000.0)) for key, tensor in out.items()}

    with pytest.raises(ValueError, match="real floating"):
        run(tmp_path, parity.native_forward(model), complex_reference)


def test_a_reference_that_overwrites_the_natives_output_buffers_cannot_make_both_sides_agree(tmp_path, model):
    """Reproduced: the reference held views of the native's outputs and overwrote them before the comparison; both sides then read the same values."""
    native_model = copy.deepcopy(model)
    stash, inner = [], native_model.forward

    def forward(ids, **kwargs):
        out = inner(ids, **kwargs)
        stash.append(out)
        return out

    native_model.forward = forward
    other = copy.deepcopy(model)
    with torch.no_grad():
        next(other.parameters()).add_(0.5)                                          # a genuinely different reference

    def overwriting_reference(ids):
        theirs = parity.native_forward(other)(ids)
        stash[-1]["last_hidden_state"].copy_(theirs["hidden"])                      # writes INTO the native's output tensors...
        stash[-1]["logits"].copy_(theirs["logits"])
        return {"hidden": stash[-1]["last_hidden_state"], "logits": stash[-1]["logits"]}      # ...and hands those same tensors back

    report = run(tmp_path, parity.native_forward(native_model), overwriting_reference, tolerance={"hidden": 1e-6, "logits": 1e-6})
    assert report["status"] == "failed"


def test_a_measurable_difference_still_fails_the_adversarial_case_when_another_output_is_the_documented_exception(tmp_path, model):
    """Reproduced: one NaN reference logit turned the whole adversarial case into a documented exception, hiding a hidden state wrong by 50."""
    def reference(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        if bool(ids.eq(dplm.DPLM_MASK_ID).sum() == (ids != dplm.DPLM_PAD_ID).sum()):         # the all-nonpadding-tokens case
            out = {"hidden": out["hidden"] + 50.0, "logits": out["logits"].clone()}
            out["logits"][0, 0, 0] = float("nan")
        return out

    report = run(tmp_path, parity.native_forward(model), reference)
    adversarial = next(case for case in report["cases"] if case["adversarial"])
    assert adversarial["status"] == "failed" and adversarial["exceeding_outputs"] == ["hidden"] and report["status"] == "failed"
    assert adversarial["metrics"]["logits"]["reference_finite"] is False                    # the NaN is still recorded as a fact


def test_a_nonfinite_reference_alone_on_the_adversarial_case_stays_a_documented_exception(tmp_path, model):
    def reference(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        if bool(ids.eq(dplm.DPLM_MASK_ID).sum() == (ids != dplm.DPLM_PAD_ID).sum()):
            out = {key: tensor.clone() for key, tensor in out.items()}
            out["logits"][0, 0, 0] = float("nan")
        return out

    report = run(tmp_path, parity.native_forward(model), reference)
    adversarial = next(case for case in report["cases"] if case["adversarial"])
    assert adversarial["status"] == "documented_exception" and report["status"] == "passed"


def test_a_reference_that_mutates_its_input_cannot_change_the_callers_tensor(model):
    ids = torch.tensor([[0, 5, 6, 7, 2], [0, 5, 2, 1, 1]])
    keep = ids.clone()

    def mutating(x):
        x[:, 1] = dplm.DPLM_MASK_ID
        return parity.native_forward(copy.deepcopy(model))(x.clone())

    entry = {"case": "c", "fraction": 0.0, "rows": [], "lengths": [5], "adversarial": False, "ids": ids}
    spec = {"device": "cpu", "dtype": "fp32", "tolerance": {"hidden": 1e-3, "logits": 1e-3}}
    parity._compare_case(entry, parity.native_forward(model), mutating, spec)
    assert torch.equal(ids, keep)                                                              # the case's own tensor survived a mutating reference


def test_a_cuda_index_that_torch_would_read_as_another_device_is_refused(tmp_path):
    with pytest.raises(ValueError, match="device"):
        prespec(tmp_path / "s.json", device="cuda:256")
    prespec(tmp_path / "ok.json", device="cuda:0")


def test_storage_is_reported_as_parameters_and_buffers_separately(tmp_path, model):
    half = copy.deepcopy(model).to(torch.bfloat16)
    static = parity.native_forward(half).static_execution()
    assert static["float_parameter_dtypes"] == ["torch.bfloat16"]
    assert "torch.float32" in static["buffer_dtypes"] or static["buffer_dtypes"] == ["torch.bfloat16"]    # the rotary table's own dtype is recorded, not inferred


def test_a_measurable_difference_in_the_same_output_as_a_nonfinite_element_still_fails_the_adversarial_case(tmp_path, model):
    """Reproduced: ONE NaN in the reference's hidden output made the whole output ``documented_exception`` although its other elements were wrong by 50."""
    def reference(ids):
        out = parity.native_forward(copy.deepcopy(model))(ids)
        if bool(ids.eq(dplm.DPLM_MASK_ID).sum() == (ids != dplm.DPLM_PAD_ID).sum()):         # the all-nonpadding-tokens case
            hidden = out["hidden"] + 50.0
            hidden[0, 0, 0] = float("nan")
            out = {"hidden": hidden, "logits": out["logits"]}
        return out

    report = run(tmp_path, parity.native_forward(model), reference)
    adversarial = next(case for case in report["cases"] if case["adversarial"])
    assert adversarial["status"] == "failed" and adversarial["exceeding_outputs"] == ["hidden"] and report["status"] == "failed"
    assert adversarial["metrics"]["hidden"]["reference_finite"] is False                    # the NaN is still recorded as a fact


def test_a_token_dropout_numerator_that_changes_between_cases_is_refused(tmp_path, model, monkeypatch):
    """Reproduced: the numerator went from 0.12 to 0.77 after case one; the report bound 0.12 and every later case ran under 0.77."""
    calls = []

    def reference(ids):
        calls.append(1)
        if len(calls) == 1:
            monkeypatch.setattr(dplm, "TOKEN_DROPOUT_MASK_RATIO_TRAIN", 0.77)                 # drifts after the first case
        return parity.native_forward(copy.deepcopy(model))(ids)

    with pytest.raises(ValueError, match="token-dropout"):
        run(tmp_path, parity.native_forward(model), reference)
    assert not list(tmp_path.glob("*.report.json"))
