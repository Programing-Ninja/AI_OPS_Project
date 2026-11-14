import numpy as np
import pandas as pd
from src.data.scene_stats import hamming_to, hash_matrix, phash, scene_stats
from src.data.validate import label_errors
from src.data import split as sp
from src.data.ingest_ray import clip_boxes, mark_duplicates

RNG = np.random.default_rng(0)
H = lambda i: f'{i:064x}'  # 256-bit hash with value i: H(0) and H(1) differ by one bit
IMG = RNG.integers(0, 255, (360, 640, 3), dtype=np.uint8)


def test_scene_stats_black_and_blur():
    black = scene_stats(np.zeros((360, 640, 3), np.uint8))
    assert black['luma'] == 0 and black['saturation'] == 0
    import cv2

    assert scene_stats(cv2.GaussianBlur(IMG, (15, 15), 5))['blur'] < scene_stats(IMG)['blur']


def test_phash_stable_under_small_change_and_differs_for_other_images():
    g = IMG[..., 0]
    noisy = np.clip(g.astype(int) + RNG.integers(-3, 4, g.shape), 0, 255).astype(np.uint8)
    d = lambda a, b: int(hamming_to(hash_matrix([a]), hash_matrix([b])[0])[0])
    assert d(phash(g), phash(noisy)) <= 16
    assert d(phash(g), phash(RNG.integers(0, 255, g.shape, dtype=np.uint8))) > 64


def test_mark_duplicates_within_session_only():
    df = pd.DataFrame({'ok': True, 'session': ['a', 'a', 'b'], 'hint': '', 'phash': [H(0), H(1), H(0)]})
    assert mark_duplicates(df).dup.tolist() == [False, True, False]


def test_mark_duplicates_never_drops_test_frames():
    df = pd.DataFrame({'ok': True, 'session': 'a', 'hint': ['', 'test', 'test'], 'phash': [H(0), H(1), H(3)]})
    assert mark_duplicates(df).dup.tolist() == [True, False, False]


def test_label_errors():
    assert label_errors('0 0.5 0.5 0.1 0.1\n3 0.1 0.9 0.05 0.1\n') == 0
    assert label_errors('7 0.5 0.5 0.1 0.1\n0 1.5 0.5 0.1 0.1\n0 0.5 0.5 0 0.1\n0 0.98 0.5 0.1 0.1\n1 0.5 0.5\n') == 5


def manifest():
    rows = [
        ('fsoco', 'amz', 'test', H(0)),
        ('fsoco', 'amz', '', H(1)),
        ('fsoco', 'ka', '', 'f' * 64),
        ('sim', 'CompetitionMap2_fog', '', H(2**128 - 1)),
        ('sim', 'TrainingMap_clear', '', H(2**256 - 2**128)),
    ] + [('sim', 'TrainingMap_rain', '', H(2**64 * i)) for i in range(1, 20)]
    return pd.DataFrame(rows, columns=['source', 'session', 'hint', 'phash'])


def test_split_assignment_rules():
    df = sp.assign(manifest(), 0)
    assert (
        df.split[0] == 'test_fsoco'
        and df.split[3] == 'test_sim'
        and (df.split == 'val').sum() == int(22 * sp.P['val_frac'])
    )
    assert set(df.split[df.session == 'CompetitionMap2_fog']) == {'test_sim'}


def test_leak_guard_drops_near_duplicate_of_test_frame():
    df, n = sp.drop_leaks(sp.assign(manifest(), 0))
    assert n >= 1 and H(1) not in set(df.phash[df.source == 'fsoco'])


def test_clip_boxes_spilling_box_clipped_and_degenerate_dropped():
    b, n = clip_boxes(np.array([[0, 0.5, 0.0024, 0.1, 0.117], [1, 0.5, 0.5, 0.1, 0.1], [2, 1.2, 0.5, 0.1, 0.1]]))
    assert n == 2 and len(b) == 2 and b[0, 2] - b[0, 4] / 2 >= 0 and np.allclose(b[1], [1, 0.5, 0.5, 0.1, 0.1])
