import pytest

from calratiobdt.core.config import FetchConfig
from calratiobdt.core.query import deliver_all


def test_deliver_all_returns_the_delivered_results(monkeypatch):
    fake_results = {"0001_JZ4": ["file1.root"]}
    monkeypatch.setattr(
        "calratiobdt.core.query.deliver",
        lambda spec, progress_bar, fail_if_incomplete: fake_results,
    )

    result = deliver_all(samples=[], config=FetchConfig())

    assert result == fake_results


def test_deliver_all_keeps_partial_datasets(monkeypatch):
    seen = {}

    def fake_deliver(spec, progress_bar, fail_if_incomplete):
        seen["fail_if_incomplete"] = fail_if_incomplete
        return {"0001_JZ4": ["file1.root"]}

    monkeypatch.setattr("calratiobdt.core.query.deliver", fake_deliver)

    deliver_all(samples=[], config=FetchConfig())

    assert seen["fail_if_incomplete"] is False


def test_deliver_all_raises_when_servicex_returns_nothing(monkeypatch):
    monkeypatch.setattr(
        "calratiobdt.core.query.deliver",
        lambda spec, progress_bar, fail_if_incomplete: {},
    )

    with pytest.raises(ValueError):
        deliver_all(samples=[], config=FetchConfig())
