"""E2E: drive the real UI in headless Chrome over the DevTools protocol.

Upload a frame / a video in the Detect tab, wait for the overlay, check counts and console errors.
"""

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
import httpx
import pytest
import websocket

UI = os.environ.get('UI_URL', 'http://localhost:3000')
ROOT = Path(__file__).resolve().parents[2]
CHROME = shutil.which('google-chrome') or shutil.which('chromium')
try:
    httpx.get(UI, timeout=2)
except httpx.HTTPError:
    pytest.skip('UI not running', allow_module_level=True)


class CDP:
    def __init__(self, ws_url):
        self.ws, self.i, self.events = websocket.create_connection(ws_url, timeout=30), 0, []

    def __call__(self, method, **params):
        self.i += 1
        self.ws.send(json.dumps({'id': self.i, 'method': method, 'params': params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get('id') == self.i:
                return msg.get('result', {})
            self.events.append(msg)

    def js(self, expr):
        return self('Runtime.evaluate', expression=expr, returnByValue=True)['result'].get('value')


@pytest.fixture(scope='module')
def page(tmp_path_factory):
    proc = subprocess.Popen(
        [
            CHROME,
            '--headless=new',
            '--no-sandbox',
            '--disable-gpu',
            '--remote-debugging-port=9333',
            '--remote-allow-origins=*',
            '--window-size=1400,1000',
            f'--user-data-dir={tmp_path_factory.mktemp("chrome")}',
            'about:blank',
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(50):
        try:
            tab = next(t for t in httpx.get('http://localhost:9333/json').json() if t['type'] == 'page')
            break
        except Exception:
            time.sleep(0.2)
    cdp = CDP(tab['webSocketDebuggerUrl'])
    cdp('Runtime.enable')
    cdp('Page.enable')
    cdp('DOM.enable')
    cdp('Page.navigate', url=UI)
    time.sleep(2)
    yield cdp
    proc.terminate()


def test_detect_upload_draws_boxes(page):  # E2E-01
    img = ROOT / open(ROOT / 'data/processed/test_fsoco.txt').read().split()[0]
    node = page('DOM.querySelector', nodeId=page('DOM.getDocument')['root']['nodeId'], selector='#file')['nodeId']
    page('DOM.setFileInputFiles', nodeId=node, files=[str(img)])
    page.js("document.getElementById('file').dispatchEvent(new Event('change'))")
    for _ in range(50):
        if page.js("document.getElementById('overlay').naturalWidth > 0"):
            break
        time.sleep(0.2)
    summary = page.js("document.getElementById('summary').innerText")
    shot = page('Page.captureScreenshot', format='png')['data']
    (ROOT / 'reports/e2e_detect.png').write_bytes(__import__('base64').b64decode(shot))
    errors = [e for e in page.events if e.get('method') == 'Runtime.exceptionThrown']
    assert (
        page.js("document.getElementById('overlay').naturalWidth") > 0 and 'cones' in summary and 'Latency' in summary
    )
    assert page.js("document.getElementById('err').hidden") and not errors


def test_bad_file_shows_error(page):
    node = page('DOM.querySelector', nodeId=page('DOM.getDocument')['root']['nodeId'], selector='#file')['nodeId']
    page('DOM.setFileInputFiles', nodeId=node, files=[str(ROOT / 'params.yaml')])
    page.js("document.getElementById('file').dispatchEvent(new Event('change'))")
    time.sleep(1.5)
    assert not page.js("document.getElementById('err').hidden") and 'request' in page.js(
        "document.getElementById('err').innerText"
    )


def test_video_upload_samples_frames(page):  # video → client-side frame sampling → one /predict per frame
    node = page('DOM.querySelector', nodeId=page('DOM.getDocument')['root']['nodeId'], selector='#file')['nodeId']
    page('DOM.setFileInputFiles', nodeId=node, files=[str(ROOT / 'tests/fixtures/fsoco_clip.webm')])
    page.js("document.getElementById('file').dispatchEvent(new Event('change'))")
    for _ in range(150):
        if page.js("document.getElementById('busy').hidden && document.querySelectorAll('#strip figure').length > 0"):
            break
        time.sleep(0.2)
    n = page.js("document.querySelectorAll('#strip figure').length")
    (ROOT / 'reports/e2e_video.png').write_bytes(
        __import__('base64').b64decode(page('Page.captureScreenshot', format='png')['data'])
    )
    assert n >= 5 and page.js("document.getElementById('err').hidden"), page.js(
        "document.getElementById('err').innerText"
    )
