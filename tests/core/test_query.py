import pytest

from core.config import FetchConfig
from core.query import deliver_all


def test_deliver_all_returns_the_delivered_results(monkeypatch):
    fake_results = {"0001_JZ4": ["file1.root"]}
    monkeypatch.setattr(
        "core.query.deliver",
        lambda spec, progress_bar, fail_if_incomplete: fake_results,
    )

    result = deliver_all(samples=[], config=FetchConfig())

    assert result == fake_results


def test_deliver_all_raises_when_servicex_returns_nothing(monkeypatch):
    monkeypatch.setattr(
        "core.query.deliver",
        lambda spec, progress_bar, fail_if_incomplete: {},
    )

    with pytest.raises(ValueError):
        deliver_all(samples=[], config=FetchConfig())
