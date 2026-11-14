"""MLflow pyfunc wrapping the ONNX cone detector (logged as models-from-code)."""

import base64
import os
import time
import cv2
import mlflow.pyfunc
import numpy as np


def letterbox(img, size):
    """Resize keeping aspect ratio and pad to size x size (pad value 114, as in training)."""
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.full((size, size, 3), 114, np.uint8)
    out[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, left, top


def decode(b64):
    """Base64 bytes to a BGR image."""
    img = cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError('could not decode image')
    return img


class ConeModel(mlflow.pyfunc.PythonModel):
    """ONNXRuntime cone detector.

    Input: DataFrame[image_b64, conf]. Output per row: boxes (x1,y1,x2,y2 px of the original image),
    scores, classes, infer_ms.
    """

    def load_context(self, context):
        """Create the ONNX session and start the inference metrics server."""
        self.load(context.artifacts['onnx'])
        from prometheus_client import Histogram, start_http_server

        self.hist = Histogram(
            'coneops_infer_seconds', 'ONNX session.run time', buckets=[i / 200 for i in range(1, 21)] + [0.2, 0.5, 1]
        )
        try:
            start_http_server(int(os.environ.get('METRICS_PORT', 9101)))
        except OSError:
            pass  # port taken (second worker); metrics stay on the first

    def load(self, path):
        """ONNX Runtime session on CUDA if available, else CPU; warm-up."""
        import onnxruntime as ort

        if hasattr(ort, 'preload_dlls'):
            ort.preload_dlls()  # CUDA/cuDNN from the nvidia-* pip wheels, if present
        self.sess = ort.InferenceSession(
            path,
            providers=[
                p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()
            ],
        )
        self.inp, self.provider = self.sess.get_inputs()[0], self.sess.get_providers()[0]
        self.size, self.dtype = self.inp.shape[2], np.float16 if 'float16' in self.inp.type else np.float32
        self.detect(np.zeros((64, 64, 3), np.uint8))  # warm-up (CUDA EP init / cuDNN algo search)
        return self

    def detect(self, img, conf=0.25):
        """Letterbox, run ONNX, filter by confidence and map boxes back."""
        x, r, left, top = letterbox(img, self.size)
        x = (np.ascontiguousarray(x[..., ::-1].transpose(2, 0, 1)[None], np.float32) / 255).astype(self.dtype)
        t = time.perf_counter()
        out = self.sess.run(None, {self.inp.name: x})[0][0].astype(
            np.float32
        )  # (300, 6): x1 y1 x2 y2 conf cls (end2end, NMS-free)
        ms = (time.perf_counter() - t) * 1000
        if hasattr(self, 'hist'):
            self.hist.observe(ms / 1000)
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

    def predict(self, context, model_input, params=None):
        """One detection dict per input row."""
        conf = model_input['conf'] if 'conf' in model_input else [0.25] * len(model_input)
        return [self.detect(decode(b), float(c)) for b, c in zip(model_input['image_b64'], conf)]


mlflow.models.set_model(ConeModel())  # models-from-code: logged by file path, no pickling
