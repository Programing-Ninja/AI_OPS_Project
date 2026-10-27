import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]

def params(section=None):
    p = yaml.safe_load((ROOT / 'params.yaml').read_text())
    return p[section] if section else p

def fsds_camera(name='cam'):
    cam = json.loads((ROOT / 'configs/fsds/settings.json').read_text())['Vehicles']['FSCar']['Cameras'][name]
    rgb, depth = cam['CaptureSettings']
    return {'width': rgb['Width'], 'height': rgb['Height'], 'fov_deg': rgb['FOV_Degrees'], 'depth_size': [depth['Width'], depth['Height']]}
