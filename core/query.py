import asyncio

from servicex import Sample, ServiceXSpec
from servicex.expandable_progress import ExpandableProgress
from servicex.servicex_client import _build_datasets, _output_handler

from core.config import FetchConfig


class _AggregatingProgress(ExpandableProgress):
    """
    Fixes a servicex bug in overall_progress aggregation: query_core.py right-
    pads each dataset's "Download" task title to match *that dataset's own*
    "<title>: Transform" length, so the padded string is different per
    dataset. ExpandableProgress only normalizes titles ending in "Transform"
    into one shared bucket; it never normalizes "Download" the same way, so
    the Download bucket only ever sums tasks whose padding happens to match -
    the overall bar's total/completed jumps between different dataset
    subsets instead of summing all of them. Stripping the padding before it
    reaches the bucketing logic fixes it (harmless no-op for "Transform",
    which was never padded).
    """

    def add_task(self, param, start, total):
        return super().add_task(param.strip(), start, total)

    def update(self, task_id, task_type, total=None, completed=None, **fields):
        return super().update(task_id, task_type.strip(), total=total, completed=completed, **fields)

    def advance(self, task_id, task_type):
        return super().advance(task_id, task_type.strip())


async def _deliver_all_async(samples: list[Sample], config: FetchConfig) -> dict:
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    datasets = await _build_datasets(
        spec, config_path=None, servicex_name=None, fail_if_incomplete=True, cache_dir=None
    )

    with _AggregatingProgress(display_progress=True, overall_progress=True) as progress:
        results = await asyncio.gather(
            *(
                d.submit_and_download(signed_urls_only=False, expandable_progress=progress)
                for d in datasets
            ),
            return_exceptions=True,
        )

    return _output_handler(spec, datasets, results)


def deliver_all(samples: list[Sample], config: FetchConfig) -> dict:
    """
    Submit every dataset's Sample concurrently, aggregating one Transform bar
    and one Download bar across the whole batch.

    This bypasses servicex.deliver()'s public API (which only exposes a
    progress_bar= enum, no way to inject our own aggregator) and calls its
    private internals (_build_datasets, submit_and_download) directly, using
    our own correctly-configured ExpandableProgress(overall_progress=True).

    Why: servicex's own progress_bar="compact" silently no-ops for local-file
    delivery (what we use) - only its URL-signing delivery path actually
    aggregates. Query.as_files_async always re-wraps the shared progress
    tracker in a fresh, non-aggregating ExpandableProgress, so "compact" still
    renders one Transform/Download bar pair per sample. Calling
    submit_and_download directly (which as_files_async just thinly wraps)
    skips that broken re-wrap.

    This couples us to servicex's private API - a future servicex release
    could change or remove these functions with no deprecation warning.
    """
    result = asyncio.run(_deliver_all_async(samples, config))
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result
