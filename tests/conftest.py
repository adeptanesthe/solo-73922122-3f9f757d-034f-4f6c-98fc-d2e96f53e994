"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app, store, loans
import app.main as main_mod


@pytest.fixture
def client():
    with store.lock:
        store.reset()
        loans.reset()
    main_mod._last_result = None
    with TestClient(app) as c:
        yield c
    with store.lock:
        store.reset()
        loans.reset()
    main_mod._last_result = None
