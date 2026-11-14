"""Split lists → YOLO dataset yaml."""

from collections import defaultdict
import yaml
from src.common.config import ROOT, params


def far_cone_frames(lines, n, max_h_px=24, img_h=720):
    """n sim frames with the most cones under max_h_px tall, spread evenly over sessions; cached under runs/datasets.

    The cache file (repo-relative paths) is synced to the remote box, which lacks labels for unsent frames.
    """
    f = ROOT / 'runs/datasets' / f'sim_far_{n}.txt'
    if f.exists():
        return set(f.read_text().split())
    by_sess = defaultdict(list)
    for p in lines:
        rows = (ROOT / p.replace('/images/', '/labels/')).with_suffix('.txt').read_text().split('\n')
        far = sum(1 for r in rows if r.strip() and float(r.split()[4]) * img_h < max_h_px)
        by_sess[p.split('/')[5]].append((far, p))
    per = n // len(by_sess)
    keep = [p for frames in by_sess.values() for _, p in sorted(frames, reverse=True)[:per]]
    f.write_text('\n'.join(sorted(keep)) + '\n')
    return set(keep)


def dataset_yaml(train='train', val='val', name='dataset', sources=None, caps=None):
    """Materialise repo-relative split lists as absolute lists + a YOLO data yaml under runs/.

    caps evenly subsample a source in the train split only.
    """
    out = ROOT / 'runs/datasets'
    out.mkdir(parents=True, exist_ok=True)
    lists = {}
    for split in {train, val}:
        lines = [
            p
            for p in (ROOT / 'data/processed' / f'{split}.txt').read_text().split()
            if not sources or p.split('/')[4] in sources
        ]
        for src, cap in (caps or {}).items() if split == train else ():
            sub = [p for p in lines if p.split('/')[4] == src]
            if isinstance(cap, dict) and cap.get('select') == 'far':  # e.g. {sim: {n: 2000, select: far}}
                keep = far_cone_frames(sub, cap['n'])
            else:
                keep = set(sub[:: max(1, len(sub) // cap)][:cap])
            lines = [p for p in lines if p.split('/')[4] != src or p in keep]
        (out / f'{name}_{split}.txt').write_text('\n'.join(str(ROOT / p) for p in lines) + '\n')
        lists[split] = str(out / f'{name}_{split}.txt')
    y = out / f'{name}.yaml'
    y.write_text(
        yaml.safe_dump(
            {'path': str(ROOT), 'train': lists[train], 'val': lists[val], 'names': dict(enumerate(params()['classes']))}
        )
    )
    return str(y)
