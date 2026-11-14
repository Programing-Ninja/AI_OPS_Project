"""Leakage-safe split: FSOCO val and a held-out sim map as tests, random val, pHash leak guard."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from src.common.config import ROOT, params
from src.common.log import get_logger
from src.common.metrics import stage_metrics
from src.data.scene_stats import hamming_to, hash_matrix

log = get_logger('split')
P = params('split')
CLASSES = params()['classes']
OUT = ROOT / 'data/processed'


def assign(df, seed):
    """test_fsoco = original FSOCO val (the baseline's held-out set); test_sim = one whole held-out map; val = random val_frac of the rest."""
    rng = np.random.default_rng(seed)
    df['split'] = 'train'
    df.loc[(df.source == 'fsoco') & (df.hint == 'test'), 'split'] = 'test_fsoco'
    df.loc[(df.source == 'sim') & df.session.str.startswith(P['sim_test_map'] + '_'), 'split'] = 'test_sim'
    pool = df.index[df.split == 'train']
    df.loc[rng.choice(pool, int(len(pool) * P['val_frac']), replace=False), 'split'] = 'val'
    return df


def drop_leaks(df):
    """Remove train/val frames whose pHash is within leak_phash_dist bits of any test frame of the same source."""
    H, leak = hash_matrix(df.phash), np.zeros(len(df), bool)
    for src in df.source.unique():
        test = np.where((df.source == src) & df.split.str.startswith('test'))[0]
        rest = np.where((df.source == src) & ~df.split.str.startswith('test'))[0]
        for t in test:
            leak[rest[hamming_to(H[rest], H[t]) <= P['leak_phash_dist']]] = True
    return df[~leak], int(leak.sum())


def main():
    """Assign splits and write data/processed."""
    with stage_metrics('split', log):
        df = pd.read_parquet(ROOT / 'data/interim/manifest.parquet')
        df = assign(df[df.ok & ~df.dup].reset_index(drop=True), params()['seed'])
        df, leaks = drop_leaks(df)
        OUT.mkdir(parents=True, exist_ok=True)
        report = {'leaks_dropped': leaks, 'splits': {}}
        for name, g in df.groupby('split'):
            (OUT / f'{name}.txt').write_text('\n'.join(sorted(g.path)) + '\n')
            report['splits'][name] = {
                'frames': len(g),
                **g.groupby('source').size().to_dict(),
                **{c: int(g[f'n_{c}'].sum()) for c in CLASSES},
            }
        df[['frame_id', 'source', 'session', 'path', 'label_path', 'split']].to_parquet(
            OUT / 'splits.parquet', index=False
        )
        (ROOT / 'reports/split.json').write_text(json.dumps(report, indent=1))
        log.info('%s', report)


if __name__ == '__main__':
    main()
