from __future__ import annotations

import json
import os
import tempfile

from fastapi.testclient import TestClient

from attention_atlas.benchmarks.acceptance import run_acceptance_benchmark


if __name__ == "__main__":
    tmp_dir = tempfile.mkdtemp(prefix="attentionatlas-bench-")
    os.environ["ATTN_DATABASE_URL"] = f"sqlite+aiosqlite:///{tmp_dir}/bench.db"
    trace_dir = f"{tmp_dir}/traces"
    os.makedirs(trace_dir, exist_ok=True)
    os.environ["ATTN_TRACE_DIR"] = trace_dir

    from attention_atlas.core.config import get_settings

    get_settings.cache_clear()
    from attention_atlas.main import app

    with TestClient(app) as client:
        result = run_acceptance_benchmark(client)
    print(json.dumps(result, indent=2))
