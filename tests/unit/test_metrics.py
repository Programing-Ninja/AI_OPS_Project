import numpy as np
from src.train.metrics import ap50_by_size, average_precision, iou

G = [np.array([[0, 10, 10, 20, 20], [1, 100, 100, 140, 180]], float)]  # one 10 px-tall blue, one 80 px-tall yellow


def test_iou():
    assert np.isclose(iou(np.array([0, 0, 10, 10.0]), np.array([[0, 0, 10, 10.0], [5, 0, 15, 10.0]])), [1, 1 / 3]).all()


def test_perfect_predictions_ap_one_in_their_bins():
    P = [np.array([[0, 0.9, 10, 10, 20, 20], [1, 0.8, 100, 100, 140, 180]], float)]
    r = ap50_by_size(P, G, 2)
    assert r['tiny'] == 1 and r['large'] == 1 and np.isnan(r['small'])


def test_missed_and_false_positive():
    P = [
        np.array([[1, 0.9, 100, 100, 140, 180], [1, 0.95, 300, 300, 340, 380]], float)
    ]  # tiny blue missed, large FP ranked first
    r = ap50_by_size(P, G, 2)
    assert r['tiny'] == 0 and np.isclose(r['large'], 0.5)


def test_average_precision_ordering():
    assert (
        average_precision([1, 0], np.array([0.9, 0.1]), 1) == 1
        and average_precision([0, 1], np.array([0.9, 0.1]), 1) == 0.5
    )
