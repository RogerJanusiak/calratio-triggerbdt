import pytest

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.core.query import deliver_all


def test_deliver_all_returns_the_delivered_results(monkeypatch):
    fake_results = {"0001_JZ4": ["file1.root"]}
    monkeypatch.setattr(
        "calratiotriggerbdt.core.query.deliver",
        lambda spec, progress_bar, fail_if_incomplete: fake_results,
    )

    result = deliver_all(samples=[], config=FetchConfig())

    assert result == fake_results


def test_deliver_all_keeps_partial_datasets(monkeypatch):
    seen = {}

    def fake_deliver(spec, progress_bar, fail_if_incomplete):
        seen["fail_if_incomplete"] = fail_if_incomplete
        return {"0001_JZ4": ["file1.root"]}

    monkeypatch.setattr("calratiotriggerbdt.core.query.deliver", fake_deliver)

    deliver_all(samples=[], config=FetchConfig())

    assert seen["fail_if_incomplete"] is False


def test_deliver_all_raises_when_servicex_returns_nothing(monkeypatch):
    monkeypatch.setattr(
        "calratiotriggerbdt.core.query.deliver",
        lambda spec, progress_bar, fail_if_incomplete: {},
    )

    with pytest.raises(ValueError):
        deliver_all(samples=[], config=FetchConfig())


def test_delivery_summarizes_failures_and_cancellations(monkeypatch, caplog, capsys):
    import logging

    logger = logging.getLogger("servicex.query_core")

    def deliver_with_failures(*args, **kwargs):
        for name, count in [("JZ1", 501), ("JZ1", 501), ("JZ2", 9), ("JZ3", 3)]:
            logger.error(f'Transform "{name}" completed with failures: {count}/600 files failed.')
            logger.error("A list of failed files is at [link=example]this link[/link]")
            logger.error("Transform Request id: request-id")
            logger.error(f"More information of '{name}' HERE")
            logger.error("Will continue to download what is available")
        logger.warning('Request "signal" canceled: 12/15 files completed')
        canceled = 'Request "signal" was canceled'
        logger.error(canceled + "\nMore logfiles of 'signal' HERE")
        try:
            raise RuntimeError(canceled)
        except RuntimeError:
            logging.getLogger("asyncio").exception("Exception in callback")
        logger.warning("An unrelated warning")
        return {"JZ1": ["good.root"]}

    monkeypatch.setattr("calratiotriggerbdt.core.query.deliver", deliver_with_failures)
    assert deliver_all([], FetchConfig()) == {"JZ1": ["good.root"]}
    assert capsys.readouterr().err.strip() == "ServiceX: 513 files failed across 3 datasets, 1 dataset canceled."
    assert caplog.messages == ["An unrelated warning"]


def test_strict_delivery_keeps_exception_and_restores_logging(monkeypatch, capsys):
    import logging

    logger = logging.getLogger("servicex.query_core")
    original_filters = list(logger.filters)

    def strict_failure(*args, **kwargs):
        logger.error('Transform "JZ1" completed with failures: 1/2 files failed.Will not cache.')
        raise ValueError("Incomplete delivery")

    monkeypatch.setattr("calratiotriggerbdt.core.query.deliver", strict_failure)
    with pytest.raises(ValueError, match="Incomplete delivery"):
        deliver_all([], FetchConfig(), fail_if_incomplete=True)
    assert capsys.readouterr().err.strip() == "ServiceX: 1 file failed across 1 dataset."
    assert logger.filters == original_filters
