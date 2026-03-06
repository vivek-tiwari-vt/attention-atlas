import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="session")
def test_client(tmp_path_factory):
    tmp_dir = tmp_path_factory.mktemp("attentionatlas")
    db_path = tmp_dir / "test.db"
    trace_dir = tmp_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    os.environ["ATTN_DATABASE_URL"] = f"sqlite+aiosqlite:///{db_path}"
    os.environ["ATTN_TRACE_DIR"] = str(trace_dir)

    from attention_atlas.core.config import get_settings

    get_settings.cache_clear()

    from attention_atlas.main import app

    with TestClient(app) as client:
        yield client
