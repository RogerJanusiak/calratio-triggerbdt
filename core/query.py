from servicex import Sample, ServiceXSpec, deliver
from servicex import dataset as sx_dataset

from core.config import FetchConfig


def servicex_dataset(dataset: str, config: FetchConfig):
    num_files = config.num_files_for(dataset)
    files = config.file_lists.get(dataset)
    if files is None:
        return sx_dataset.Rucio(dataset, num_files=num_files)
    return sx_dataset.FileList(files[:num_files] if num_files else files)


def deliver_all(
    samples: list[Sample], config: FetchConfig, *, fail_if_incomplete: bool = False, progress_bar="compact"
) -> dict:
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    result = deliver(spec, progress_bar=progress_bar, fail_if_incomplete=fail_if_incomplete)
    if not result:
        raise ValueError("No results downloaded from ServiceX!")
    return result
