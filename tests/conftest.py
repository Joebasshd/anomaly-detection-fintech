import pytest
from sqlalchemy.orm import sessionmaker

from app.bootstrap import load_history, load_or_train_scorer
from app.config import Settings
from app.database import build_engine


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    return tmp_path_factory.mktemp("model") / "model.joblib"


@pytest.fixture
def settings(tmp_path, model_path):
    return Settings(
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        model_path=model_path,
        simulator_autostart=False,
        worker_poll_seconds=0.01,
        snapshot_seconds=0,
    )


@pytest.fixture
def sessions(settings):
    engine = build_engine(settings.database_url)
    sessions = sessionmaker(engine)
    load_history(sessions, settings.history_csv)
    yield sessions
    engine.dispose()


@pytest.fixture
def scorer(sessions, settings):
    return load_or_train_scorer(sessions, settings.model_path)
