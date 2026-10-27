import yaml
from src.common.config import ROOT, params

def dataset_yaml(train='train', val='val', name='dataset', sources=None):
    """Materialise repo-relative split lists as absolute lists + a YOLO data yaml under runs/ (portable artifacts, runtime resolution)."""
    out = ROOT / 'runs/datasets'
    out.mkdir(parents=True, exist_ok=True)
    lists = {}
    for split in {train, val}:
        lines = [p for p in (ROOT / 'data/processed' / f'{split}.txt').read_text().split() if not sources or p.split('/')[4] in sources]
        (out / f'{name}_{split}.txt').write_text('\n'.join(str(ROOT / p) for p in lines) + '\n')
        lists[split] = str(out / f'{name}_{split}.txt')
    y = out / f'{name}.yaml'
    y.write_text(yaml.safe_dump({'path': str(ROOT), 'train': lists[train], 'val': lists[val], 'names': dict(enumerate(params()['classes']))}))
    return str(y)
