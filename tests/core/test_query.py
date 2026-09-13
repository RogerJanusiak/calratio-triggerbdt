import pytest

from core.config import FetchConfig
from core.query import deliver_all


async def _fake_deliver_all_async(fake_results):
    return fake_results


def test_deliver_all_returns_the_delivered_results(monkeypatch):
    fake_results = {"0001_JZ4": ["file1.root"]}
    monkeypatch.setattr(
        "core.query._deliver_all_async",
        lambda samples, config: _fake_deliver_all_async(fake_results),
    )

    result = deliver_all(samples=[], config=FetchConfig())

    assert result == fake_results


def test_deliver_all_raises_when_servicex_returns_nothing(monkeypatch):
    monkeypatch.setattr(
        "core.query._deliver_all_async",
        lambda samples, config: _fake_deliver_all_async({}),
    )

    with pytest.raises(ValueError):
        deliver_all(samples=[], config=FetchConfig())
