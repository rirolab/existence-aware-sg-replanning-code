"""Normalize OAK RGB to its already-rectified RGB-aligned depth grid."""
import cv2
import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics


class RGBRectifier:
    def __init__(self, mode="rect"):
        if mode not in ("raw", "rect"):
            raise ValueError("RGB geometry must be raw or rect")
        self.mode = mode
        self._key = None
        self._maps = None

    def prepare(self, bgr, info):
        size = (int(info.width), int(info.height))
        if bgr.shape[:2] != size[::-1]:
            raise ValueError("RGB dimensions do not match CameraInfo")
        k = np.asarray(info.k, dtype=float).reshape(3, 3)
        p = np.asarray(info.p, dtype=float).reshape(3, 4)[:, :3]
        # P describes the rectified pixel grid; some rect publishers only set K.
        if p[0, 0] <= 0 or p[1, 1] <= 0:
            p = k
        intrinsics = CameraIntrinsics.from_matrix(p, width=size[0], height=size[1])
        if self.mode == "rect":
            return bgr, intrinsics  # Never rectify an already-rectified image.
        r = np.asarray(info.r, dtype=float).reshape(3, 3)
        if not np.allclose(r, np.eye(3), atol=1e-6):
            raise ValueError("Nonidentity RGB rectification requires an explicit rectified optical TF")
        if info.distortion_model not in ("plumb_bob", "rational_polynomial"):
            raise ValueError("Unsupported raw RGB distortion model")
        d = np.asarray(info.d, dtype=float)
        key = (size, k.tobytes(), d.tobytes(), r.tobytes(), p.tobytes())
        if key != self._key:
            self._maps = cv2.initUndistortRectifyMap(k, d, r, p, size, cv2.CV_32FC1)
            self._key = key
        return cv2.remap(bgr, *self._maps, cv2.INTER_LINEAR), intrinsics
