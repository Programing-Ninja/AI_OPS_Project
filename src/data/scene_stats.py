"""Per-image scene statistics shared by ingest, export and the gateway (no train/serve skew)."""

import cv2
import numpy as np


def phash(gray, n=16):
    """n*n-bit perceptual hash as hex: sign of the low-frequency n x n DCT block against its median."""
    d = cv2.dct(cv2.resize(gray, (4 * n, 4 * n), interpolation=cv2.INTER_AREA).astype(np.float32))[:n, :n]
    return np.packbits(d > np.median(d)).tobytes().hex()


def hash_matrix(hexes):
    """Stack hex pHashes into a uint8 matrix for vectorised Hamming distances."""
    return np.array([np.frombuffer(bytes.fromhex(h), np.uint8) for h in hexes])


def hamming_to(H, h):
    """Bit distance from hash row h to every row of H."""
    return np.unpackbits(H ^ h, axis=1).sum(1)


def scene_stats(img):
    """Per-frame features shared by ingestion, drift reference and the serving gateway (no train/serve skew)."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (640, int(640 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA)
    return {
        'luma': float(gray.mean()),
        'saturation': float(cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[..., 1].mean()),
        'blur': float(cv2.Laplacian(small, cv2.CV_64F).var()),
        'phash': phash(gray),
    }
