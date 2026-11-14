"""Jetson edge node: TensorRT FP16 engine behind the same /invocations contract as MLflow serve."""

import base64
import glob
import os
import threading
import time
import cv2
import numpy as np
import tensorrt as trt
from cuda.bindings import runtime as cudart
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Gauge, Histogram, generate_latest

ENGINE = os.environ.get('ENGINE', 'coneops_v1_fp16.engine')
INFER = Histogram(
    'coneops_infer_seconds', 'TensorRT execute time', buckets=[i / 200 for i in range(1, 21)] + [0.2, 0.5, 1]
)
TEMP = Gauge('coneops_jetson_temp_c', 'max thermal zone temperature')
GPU = Gauge('coneops_jetson_gpu_util', 'GPU load 0-1')


class TrtEngine:
    """Static-shape TensorRT engine with pinned host/device buffers bound once (TRT 10 tensor API)."""

    def __init__(self, path):
        self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(open(path, 'rb').read())
        self.ctx, self.stream, self.io = self.engine.create_execution_context(), cudart.cudaStreamCreate()[1], {}
        for i in range(self.engine.num_io_tensors):
            n = self.engine.get_tensor_name(i)
            host = np.empty(tuple(self.engine.get_tensor_shape(n)), trt.nptype(self.engine.get_tensor_dtype(n)))
            dev = cudart.cudaMalloc(host.nbytes)[1]
            self.ctx.set_tensor_address(n, dev)
            self.io[n] = (host, dev, self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.size = next(h for h, _, inp in self.io.values() if inp).shape[2]
        self.lock = threading.Lock()  # one execution context: serialise requests

    def __call__(self, x):
        H2D, D2H = cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost
        with self.lock:
            for h, d, inp in self.io.values():
                if inp:
                    np.copyto(h, x)
                    cudart.cudaMemcpyAsync(d, h.ctypes.data, h.nbytes, H2D, self.stream)
            self.ctx.execute_async_v3(self.stream)
            outs = []
            for h, d, inp in self.io.values():
                if not inp:
                    cudart.cudaMemcpyAsync(h.ctypes.data, d, h.nbytes, D2H, self.stream)
                    outs.append(h)
            cudart.cudaStreamSynchronize(self.stream)
            return outs[0][0].astype(np.float32)  # (300, 6): x1 y1 x2 y2 conf cls (end-to-end head)


def letterbox(img, size):
    """Resize keeping aspect ratio and pad to size x size (pad 114, as in training)."""
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def detect(img, conf):
    """Letterbox, run the engine, filter by confidence and map boxes back."""
    x, r, left, top = letterbox(img, model.size)
    x = np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1)[None], np.float32) / 255
    t = time.perf_counter()
    out = model(x)
    ms = (time.perf_counter() - t) * 1000
    INFER.observe(ms / 1000)
    out = out[out[:, 4] >= conf]
    boxes = (out[:, :4] - [left, top, left, top]) / r
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, img.shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, img.shape[0])
    return {
        'boxes': boxes.round(1).tolist(),
        'scores': out[:, 4].round(4).tolist(),
        'classes': out[:, 5].astype(int).tolist(),
        'infer_ms': round(ms, 2),
    }


model = TrtEngine(ENGINE)
detect(np.zeros((64, 64, 3), np.uint8), 0.25)  # warm-up
app = FastAPI(title='ConeOps jetson-node')


@app.post('/invocations')
async def invocations(request: Request):
    """MLflow scoring format: dataframe_split with image_b64 and conf."""
    try:
        df = (await request.json())['dataframe_split']
        rows = [dict(zip(df['columns'], r)) for r in df['data']]
        imgs = [cv2.imdecode(np.frombuffer(base64.b64decode(r['image_b64']), np.uint8), cv2.IMREAD_COLOR) for r in rows]
        if any(i is None for i in imgs):
            return JSONResponse({'error_code': 'BAD_REQUEST', 'message': 'could not decode image'}, 400)
        return {'predictions': [detect(i, float(r.get('conf', 0.25))) for i, r in zip(imgs, rows)]}
    except (KeyError, ValueError, TypeError) as e:
        return JSONResponse({'error_code': 'BAD_REQUEST', 'message': str(e)}, 400)


@app.get('/ping')
def ping():
    """Liveness probe."""
    return 'ok'


@app.get('/health')
def health():
    """Engine file, input size and TensorRT version."""
    return {'engine': os.path.basename(ENGINE), 'imgsz': model.size, 'trt': trt.__version__}


def sysfs(pattern):
    """Integer values from readable sysfs files matching a glob."""
    vals = []
    for f in glob.glob(pattern):
        try:
            vals.append(int(open(f).read()))
        except (OSError, ValueError):
            pass  # some zones report "No data available"
    return vals


@app.get('/metrics')
def metrics():
    """Prometheus exposition incl. Jetson temperature and GPU load."""
    if t := sysfs('/sys/class/thermal/thermal_zone*/temp'):
        TEMP.set(max(t) / 1000)
    if g := sysfs('/sys/devices/platform/bus@0/*.gpu/load') or sysfs('/sys/devices/platform/*gpu*/load'):
        GPU.set(g[0] / 1000)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
