"""Direction invariance for paired-antigen agreement statistics."""
import pytest

from smallAntibodyGen.evaluation.paired_antigen import PairedMeasurement, evaluate_arm


def test_paired_antigen_direction_change_preserves_all_agreement_statistics():
    measurements = [PairedMeasurement(str(i), float(i), float(i * i + 1),
                                      float(i * i + 1 - i)) for i in range(8)]
    a = {m.variant: m.measured_a for m in measurements}
    b = {m.variant: m.measured_b for m in measurements}
    kwargs = dict(arm="synthetic", measurements=measurements, score_semantics="synthetic",
                  permutations=30, bootstrap=30, seed=7)
    lower = evaluate_arm(**kwargs, scores_a=a, scores_b=b, score_direction="lower_is_tighter")
    higher = evaluate_arm(**kwargs, scores_a={k: -v for k, v in a.items()},
                          scores_b={k: -v for k, v in b.items()}, score_direction="higher_is_tighter")
    assert lower["agreement_primary"] == higher["agreement_primary"]
    assert lower["within_condition"] == higher["within_condition"]
    assert higher["within_condition"]["condition_a"] == pytest.approx(1)
    assert higher["within_condition"]["condition_b"] == pytest.approx(1)
