import logging
from contextlib import contextmanager

from servicex import Sample, ServiceXSpec, deliver

from core.config import FetchConfig


@contextmanager
def _defer_transform_errors():
    """
    Buffer servicex.query_core's own log records (transform failure
    notices, failed-file links, request ids) instead of letting them print
    live - query_core.py logs them straight to its own handler mid-transform,
    which interleaves with (and garbles) the live Transform/Download bars.
    Replayed through the normal logging path once the fetch is done.
    """
    logger = logging.getLogger("servicex.query_core")
    original_handlers = logger.handlers
    original_propagate = logger.propagate

    buffered: list[logging.LogRecord] = []

    class _Buffer(logging.Handler):
        def emit(self, record):
            buffered.append(record)

    logger.handlers = [_Buffer()]
    logger.propagate = False
    try:
        yield
    finally:
        logger.handlers = original_handlers
        logger.propagate = original_propagate
        for record in buffered:
            logger.handle(record)


def deliver_all(samples: list[Sample], config: FetchConfig) -> dict:
    """
    Submit every dataset's Sample concurrently, showing one aggregated
    Transform bar and one aggregated Download bar across the whole batch.

    Needs servicex's "compact" progress_bar fix for local-file delivery
    (ssl-hep/ServiceX_frontend PR #757, not yet in a PyPI release) - on
    older servicex, this still works but renders one Transform/Download
    bar pair per sample instead of one pair overall.
    """
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    with _defer_transform_errors():
        result = deliver(spec, progress_bar="compact", fail_if_incomplete=True)
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result
