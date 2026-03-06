import os

import pytest

from attention_atlas.benchmarks.acceptance import run_acceptance_benchmark


def test_acceptance_benchmark_smoke(test_client):
    result = run_acceptance_benchmark(test_client)
    assert result["tokens"] > 0
    assert result["total_wall_ms"] > 0
    assert "acceptance" in result


@pytest.mark.performance
def test_acceptance_thresholds(test_client):
    if os.getenv("ATTN_RUN_PERF", "0") != "1":
        pytest.skip("set ATTN_RUN_PERF=1 to enforce strict performance gates")

    result = run_acceptance_benchmark(test_client)
    assert result["acceptance"]["overhead_median_under_5pct"]
    assert result["acceptance"]["overhead_p95_under_10pct"]
    assert result["acceptance"]["stream_p95_under_250ms"]
    assert result["acceptance"]["replay_under_2s"]
