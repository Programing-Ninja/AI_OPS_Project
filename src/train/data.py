import yaml
from src.common.config import ROOT, params

def dataset_yaml(train='train', val='val', name='dataset', sources=None, caps=None):
    """Materialise repo-relative split lists as absolute lists + a YOLO data yaml under runs/; caps evenly subsample a source in the train split."""
    out = ROOT / 'runs/datasets'
    out.mkdir(parents=True, exist_ok=True)
    lists = {}
    for split in {train, val}:
        lines = [p for p in (ROOT / 'data/processed' / f'{split}.txt').read_text().split() if not sources or p.split('/')[4] in sources]
        for src, cap in ((caps or {}).items() if split == train else ()):
            sub = [p for p in lines if p.split('/')[4] == src]
            keep = set(sub[::max(1, len(sub) // cap)][:cap])
            lines = [p for p in lines if p.split('/')[4] != src or p in keep]
        (out / f'{name}_{split}.txt').write_text('\n'.join(str(ROOT / p) for p in lines) + '\n')
        lists[split] = str(out / f'{name}_{split}.txt')
    y = out / f'{name}.yaml'
    y.write_text(yaml.safe_dump({'path': str(ROOT), 'train': lists[train], 'val': lists[val], 'names': dict(enumerate(params()['classes']))}))
    return str(y)
