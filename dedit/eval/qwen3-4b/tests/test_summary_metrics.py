import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from summarize import compare_metrics, metrics_from_rows  # noqa: E402


def row(lengths, baseline_tpot, spec_tpot):
    return {
        "acceptance_lengths": lengths,
        "k_draft": 31,
        "baseline_tpot_s": baseline_tpot,
        "spec_tpot_s": spec_tpot,
        "output_matches_baseline": True,
        "spec_output_tokens": 128,
        "target_verifications": len(lengths),
    }


def test_metrics_and_comparison() -> None:
    p1 = metrics_from_rows([row([1, 3], 0.04, 0.02)])
    p2 = metrics_from_rows([row([2, 4], 0.04, 0.016)])
    assert math.isclose(p1["tau"], 2.0)
    assert math.isclose(p2["tau"], 3.0)
    assert math.isclose(p1["spec_tok_s"], 50.0)
    assert math.isclose(p2["spec_tok_s"], 62.5)
    delta = compare_metrics(p2, p1)
    assert math.isclose(delta["delta_tau"], 1.0)
    assert math.isclose(delta["relative_spec_tok_s"], 0.25)


if __name__ == "__main__":
    test_metrics_and_comparison()
    print("summary metric tests passed")
