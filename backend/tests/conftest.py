"""Authenticated sessions for feature tests."""
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database import Base, get_db
from app.main import app
from app.models import User
from app.security import create_session


@pytest.fixture
def test_sessions(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'features.db').as_posix()}")
    Base.metadata.create_all(engine)
    sessions = sessionmaker(engine)

    def database():
        with sessions() as db:
            yield db

    app.dependency_overrides[get_db] = database
    try:
        yield sessions
    finally:
        app.dependency_overrides.pop(get_db)
        engine.dispose()


@pytest.fixture
def signed_in(client, test_sessions):
    with test_sessions() as db:
        user = User(email="test@example.org", name="Tester", password_hash="unused", is_verified=True)
        db.add(user)
        db.flush()
        token = create_session(db, user)
    client.cookies.set(settings.session_cookie_name, token)
    try:
        yield client
    finally:
        client.cookies.clear()
