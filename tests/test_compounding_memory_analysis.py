"""Check that cumulative effort includes both evidence-curation calls."""

import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "examples/research/analyze_compounding_memory.py"
spec = importlib.util.spec_from_file_location("analyze_compounding_memory", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def _phase(number, task, arms):
    rows = []
    for name, calls, tokens in arms:
        rows.append({"condition": name, "status": "terminal", "accepted": True,
                     "physical_calls": calls, "reported_tokens": tokens,
                     "candidate_iterations": 1})
    return {"phase": number, "task": task, "completed_trials": len(rows),
            "registered_trials": len(rows), "rows": rows}


def test_curation_cost_is_counted_in_both_comparisons():
    first = _phase(1, "first", [("neutral", 4, 100), ("memory", 8, 200)])
    second = _phase(2, "second", [("neutral", 12, 300), ("prior", 12, 300),
                                   ("memory", 4, 80)])
    curation = [
        {"physical_calls": {"consumed_calls": 1}, "reported_tokens": 20},
        {"physical_calls": {"consumed_calls": 1}, "reported_tokens": 30},
    ]
    result = module.analyze(first, second, curation)
    assert result["memory_vs_neutral_cumulative_call_saving_after_curation"] == 2
    assert result["memory_vs_neutral_cumulative_token_saving_after_curation"] == 70
    assert result["phase2_memory_vs_prior_call_saving_after_new_curation"] == 7
    assert result["phase2_memory_vs_prior_token_saving_after_new_curation"] == 190
