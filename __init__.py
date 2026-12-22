"""FiftyOne remote Dataset Zoo entry for AntPlan."""
from pathlib import Path

from .antplan import add_plans, plan_ids, source_dir


def download_and_prepare(dataset_dir, split=None, source=None):
    """Cache a pointer for each split, not a second copy of the drawing files."""
    root = source_dir(source, split)
    cache = Path(dataset_dir) / (split or 'all')
    cache.mkdir(exist_ok=True)
    (cache / 'source.txt').write_text(str(root), encoding='utf-8')
    return None, len(plan_ids(split)), None


def load_dataset(dataset, dataset_dir, split=None):
    cache = Path(dataset_dir) / (split or 'all')
    root = Path((cache / 'source.txt').read_text(encoding='utf-8'))
    add_plans(dataset, root, split)
