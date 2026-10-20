import logging
from contextlib import contextmanager

from servicex import Sample, ServiceXSpec, deliver

from core.config import FetchConfig


@contextmanager
def _defer_transform_errors():
    """Buffer servicex.query_core's log records until the transform is done,
    so they don't interleave with the live progress bars."""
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
    """Submit every dataset's Sample to ServiceX concurrently and return the
    delivered results, keyed by sample name. A dataset where some files fail in
    ServiceX is delivered with the files that did transform rather than
    aborting the run."""
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    with _defer_transform_errors():
        result = deliver(spec, progress_bar="compact", fail_if_incomplete=False)
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result
