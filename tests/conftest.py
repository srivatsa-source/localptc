"""Shared pytest fixtures ensuring no stray warm sandbox containers remain after tests."""

from __future__ import annotations

import pytest

from api.ptc.sandbox_runner import warm_sandbox_pool


@pytest.fixture(autouse=True)
async def _cleanup_global_warm_pool():
    warm_sandbox_pool.reset_for_reuse()
    yield
    await warm_sandbox_pool.shutdown()
