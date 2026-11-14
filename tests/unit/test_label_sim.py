import numpy as np
import pytest
from src.data.label_sim import project_cones, to_yolo

CAM = {'width': 1280, 'height': 720, 'fov_deg': 90}
T, Q = np.array([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0, 0.0]


def proj(x, y=0.0, color='blue', depth=None):
    return project_cones([{'xyz': [x, y], 'color': color}], T, Q, 0.0, CAM, depth)


def test_cone_ahead_projects_to_centre_column():
    ((k, x1, y1, x2, y2),) = proj(10)
    assert k == 0 and (x1 + x2) / 2 == pytest.approx(640, abs=2) and y2 == pytest.approx(360 + 64, abs=1)


def test_cone_left_is_left_of_centre():
    assert proj(10, 2)[0][1] < 640


def test_behind_and_outside_fov_dropped():
    assert proj(-5) == [] and proj(5, 50) == []


def test_tiny_box_dropped():
    assert proj(200) == []


def test_truncated_box_dropped():
    assert proj(1.0) == []


def test_occluded_cone_dropped():
    assert proj(10, depth=np.full((180, 320), 3.0)) == [] and len(proj(10, depth=np.full((180, 320), 10.0))) == 1


def test_missing_cone_dropped_when_only_ground_behind():
    assert proj(6, depth=np.full((180, 320), 9.0)) == [] and len(proj(6, depth=np.full((180, 320), 6.1))) == 1


def test_unknown_colour_skipped_and_large_orange_taller():
    assert proj(10, color='unknown') == []
    small, large = proj(10)[0], proj(10, color='large_orange')[0]
    assert large[0] == 3 and (large[4] - large[2]) > (small[4] - small[2])


def test_yolo_format_normalised():
    k, cx, cy, w, h = to_yolo([(1, 0, 0, 640, 360)], 1280, 720).split()
    assert (k, float(cx), float(cy), float(w), float(h)) == ('1', 0.25, 0.25, 0.5, 0.5)
