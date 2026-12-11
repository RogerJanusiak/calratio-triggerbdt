import logging
from contextlib import contextmanager

from servicex import Sample, ServiceXSpec, deliver
from servicex import dataset as sx_dataset

from core.config import FetchConfig


def servicex_dataset(dataset: str, config: FetchConfig):
    """The ServiceX dataset identifier for one DID.

    A dataset with an entry in `config.file_lists` is read from exactly those
    file URLs (limited to its `num_files`), so ServiceX cannot pick a replica
    it is unable to open. Everything else is looked up through Rucio as usual."""
    num_files = config.num_files_for(dataset)
    files = config.file_lists.get(dataset)
    if files is None:
        return sx_dataset.Rucio(dataset, num_files=num_files)
    return sx_dataset.FileList(files[:num_files] if num_files else files)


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


def deliver_all(
    samples: list[Sample], config: FetchConfig, *, fail_if_incomplete: bool = False, progress_bar="compact"
) -> dict:
    """Submit every dataset's Sample to ServiceX concurrently and return the
    delivered results, keyed by sample name. By default, a dataset where some files fail in
    ServiceX is delivered with the files that did transform rather than
    aborting the run."""
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    with _defer_transform_errors():
        result = deliver(spec, progress_bar=progress_bar, fail_if_incomplete=fail_if_incomplete)
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result
