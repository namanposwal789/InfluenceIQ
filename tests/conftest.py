"""
Shared pytest fixtures. Runs before any project import, so the SQLAlchemy engine binds to a temp
SQLite file (database/influenceiq.db is never opened) and no real Meta credentials are loaded.
"""
import os
import shutil
import tempfile
from pathlib import Path
from unittest import mock

_TMP = Path(tempfile.mkdtemp(prefix="influenceiq_tests_"))
os.environ["INFLUENCEIQ_DB_PATH"] = str(_TMP / "test.db")
os.environ["META_GRAPH_ACCESS_TOKEN"] = ""  # set before config imports, so load_dotenv cannot fill them from .env
os.environ["IG_BUSINESS_ACCOUNT_ID"] = ""

import pytest
from config import DATABASE_PATH, DATABASE_DIR
from database.database import engine, ScopedSession
from database.models import Base
from database.crud import bootstrap_database

assert DATABASE_PATH.parent == _TMP and DATABASE_PATH != DATABASE_DIR / "influenceiq.db"


@pytest.fixture
def db():
    """Fresh, seeded temp database for each test."""
    ScopedSession.remove()
    Base.metadata.drop_all(engine)
    bootstrap_database()
    yield engine
    ScopedSession.remove()


@pytest.fixture
def client(db):
    from backend.app import create_app
    app = create_app()
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(autouse=True)
def no_network():
    """Tests never reach graph.facebook.com; individual tests patch requests.get with canned responses."""
    from backend.services import instagram_service
    with mock.patch.object(instagram_service.requests, "get", side_effect=AssertionError("network call in tests")):
        yield


def pytest_sessionfinish(session, exitstatus):
    engine.dispose()
    shutil.rmtree(_TMP, ignore_errors=True)
