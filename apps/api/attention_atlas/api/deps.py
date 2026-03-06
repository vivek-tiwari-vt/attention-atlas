from starlette.requests import HTTPConnection

from attention_atlas.services.retention import RetentionService
from attention_atlas.services.session_manager import SessionManager
from attention_atlas.services.storage import TraceStorage
from attention_atlas.services.stream import RuntimeHub


def get_session_manager(conn: HTTPConnection) -> SessionManager:
    return conn.app.state.session_manager


def get_runtime_hub(conn: HTTPConnection) -> RuntimeHub:
    return conn.app.state.runtime_hub


def get_trace_storage(conn: HTTPConnection) -> TraceStorage:
    return conn.app.state.trace_storage


def get_retention_service(conn: HTTPConnection) -> RetentionService:
    return conn.app.state.retention_service
