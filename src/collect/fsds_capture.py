"""FSDS simulator capture: teleport the car along the track and save RGB, depth and poses per scenario."""

import argparse
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
import cv2
import numpy as np
from src.common.config import ROOT, fsds_camera, params
from src.common.log import get_logger

log = get_logger('fsds_capture')
P = params('collect')['sim']
sys.path.insert(0, os.path.expanduser(os.environ.get('FSDS_PYTHON', P['fsds_python'])))
import fsds  # noqa: E402

FSDS_COLOR = {0: 'yellow', 1: 'blue', 2: 'large_orange', 3: 'orange', 4: 'unknown'}


def track_cones(client):
    """Referee cones (UE cm, world) -> ENU metres relative to car start."""
    r = client.getRefereeState()
    s = r.initial_position
    return [{'xyz': [(c['x'] - s.x) / 100, -(c['y'] - s.y) / 100], 'color': FSDS_COLOR[c['color']]} for c in r.cones]


def centre_poses(cones):
    """Midpoints between each blue cone and its nearest yellow; heading is perpendicular to blue->yellow."""
    b = np.array([c['xyz'] for c in cones if c['color'] == 'blue'])
    y = np.array([c['xyz'] for c in cones if c['color'] == 'yellow'])
    yn = y[np.argmin(np.linalg.norm(b[:, None] - y[None], axis=2), axis=1)]
    d = yn - b
    return (b + yn) / 2, np.arctan2(d[:, 0], -d[:, 1])


def sample_pose(rng, mids, heads, cxy):
    """Jittered pose near a track midpoint, resampled until no cone lies inside the car footprint.

    Teleporting the car onto a cone knocks it away and leaves a phantom label.
    """
    hl, hw = P['footprint_m']
    while True:
        k = rng.integers(len(mids))
        lat, lon = rng.uniform(-P['lateral_m'], P['lateral_m']), rng.uniform(-2, 2)
        yaw = heads[k] + math.radians(np.clip(rng.normal(0, P['yaw_std_deg']), -30, 30))
        x = mids[k][0] + lon * math.cos(heads[k]) - lat * math.sin(heads[k])
        y = mids[k][1] + lon * math.sin(heads[k]) + lat * math.cos(heads[k])
        dx, dy = cxy[:, 0] - x, cxy[:, 1] - y
        fx, fy = dx * math.cos(yaw) + dy * math.sin(yaw), -dx * math.sin(yaw) + dy * math.cos(yaw)
        if not np.any((np.abs(fx) < hl) & (np.abs(fy) < hw)):
            return x, y, yaw


def set_pose(client, x, y, z, yaw):
    """Teleport the car and hold it with brake and handbrake."""
    pose = {
        'position': {'x_val': x, 'y_val': y, 'z_val': z},
        'orientation': {'w_val': math.cos(yaw / 2), 'x_val': 0.0, 'y_val': 0.0, 'z_val': math.sin(yaw / 2)},
    }
    client.client.call('simSetVehiclePose', pose, True, 'FSCar')


def set_scenario(client, sc):
    """Apply time of day and weather for a scenario."""
    call = client.client.call
    call(
        'simSetTimeOfDay',
        sc['tod'] is not None,
        f"2026-10-27 {sc['tod']}:00" if sc['tod'] else '',
        False,
        1.0,
        60.0,
        True,
    )
    call('simEnableWeather', True)
    for idx, key in ((0, 'rain'), (1, 'wet'), (7, 'fog')):
        call('simSetWeatherParameter', idx, float(sc[key]))


def grab(client):
    """One RGB + planar depth frame and the camera pose."""
    rgb, dep = client.simGetImages(
        [fsds.ImageRequest('cam', 0, False, False), fsds.ImageRequest('cam', 1, True, False)]
    )
    img = np.frombuffer(rgb.image_data_uint8, np.uint8).reshape(rgb.height, rgb.width, -1)[..., :3]
    depth = np.array(dep.image_data_float, np.float32).reshape(dep.height, dep.width)
    p, q = rgb.camera_position, rgb.camera_orientation
    return img, depth, [p.x_val, p.y_val, p.z_val], [q.w_val, q.x_val, q.y_val, q.z_val]


def capture_session(client, out, map_name, sc_name, sc, n, rng):
    """Capture (or resume) one map/scenario session."""
    out.mkdir(parents=True, exist_ok=True)
    cones = track_cones(client)
    mids, heads = centre_poses(cones)
    cxy = np.array([c['xyz'] for c in cones])
    z0 = client.client.call('simGetVehiclePose', 'FSCar')['position']['z_val']
    jl = out / 'frames.jsonl'
    rows = [r for r in jl.read_text().splitlines(keepends=True) if r.endswith('\n')] if jl.exists() else []
    done = len(rows)  # resume: rows are the source of truth, any later jpgs get overwritten
    if done < n:
        set_scenario(client, sc)
    if not (out / 'session.json').exists():
        meta = {
            'map': map_name,
            'scenario': sc_name,
            **sc,
            'camera': fsds_camera(),
            'cones': cones,
            'n_frames': n,
            'created': time.strftime('%Y-%m-%dT%H:%M:%S'),
        }
        (out / 'session.json').write_text(json.dumps(meta))
    jl.write_text(''.join(rows))
    t0 = time.time()
    with open(jl, 'a', buffering=1) as fh:
        for i in range(n):
            x, y, yaw = sample_pose(rng, mids, heads, cxy)
            if i < done:
                continue  # the rng is still advanced so resumed poses match an uninterrupted run
            set_pose(client, x, y, z0, yaw)
            time.sleep(P['settle_s'])
            img, depth, cam_t, cam_q = grab(client)
            cv2.imwrite(str(out / f'{i:06d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(str(out / f'{i:06d}_depth.png'), (np.clip(depth, 0, P['depth_max_m']) * 1000).astype(np.uint16))
            ground_z = client.client.call('simGetVehiclePose', 'FSCar')['position']['z_val']
            fh.write(json.dumps({'idx': i, 'cam_t': cam_t, 'cam_q': cam_q, 'ground_z': ground_z}) + '\n')
            if i % 100 == 0:
                log.info('%s/%s frame %d/%d (%.2f fps)', map_name, sc_name, i, n, (i + 1) / (time.time() - t0))
    return (n - done) / (time.time() - t0)


def main():
    """CLI entry point."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True)
    ap.add_argument('--scenarios', nargs='*', default=list(P['scenarios']))
    ap.add_argument('--frames', type=int, default=P['frames_per_scenario'])
    ap.add_argument('--out', default=str(ROOT / 'data/raw/sim'))
    ap.add_argument('--port', type=int, default=41451)
    a = ap.parse_args()
    client = fsds.FSDSClient(port=a.port)
    client.confirmConnection()
    client.enableApiControl(True)
    ctl = fsds.CarControls()
    ctl.brake, ctl.handbrake = 1.0, True
    client.setCarControls(ctl)
    rng = np.random.default_rng(zlib.crc32(Path(a.map).name.encode()) + params()["seed"])
    map_name = Path(a.map).name
    for name in a.scenarios:
        try:
            fps = capture_session(
                client, Path(a.out) / f'{map_name}_{name}', map_name, name, P['scenarios'][name], a.frames, rng
            )
            log.info('done %s/%s at %.2f fps', map_name, name, fps)
        except Exception:
            log.exception('session %s/%s failed', map_name, name)
            raise


if __name__ == '__main__':
    main()
