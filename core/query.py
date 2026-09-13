from servicex import Sample, ServiceXSpec, deliver

from core.config import FetchConfig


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

    result = deliver(spec, progress_bar="compact", fail_if_incomplete=True)
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result
