"""Fixed-view RGB-D object references and their visibility gates.

A reference keeps the object's surface points, the camera frame it was seen
from and its 2-D mask. Later frames are compared with it only from the same
camera viewpoint; the stored reference depth decides which mask pixels are
still visible, occluded or unknown.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame

# Visible-support grid: the padded mask box is letterboxed to SUPPORT_SIDE
# pixels and split into SUPPORT_CELL-pixel cells.
SUPPORT_SIDE = 448
SUPPORT_CELL = 16


@dataclass(frozen=True)
class ReplayRGBReference:
    object_id: str
    label: str
    points_object: np.ndarray
    reference_colors_rgb: np.ndarray
    transform: np.ndarray

    def reference_points_world(self, transform):
        return self.points_object @ transform[:3, :3].T + transform[:3, 3]


def save_replay_reference(path: str | Path, snapshot: Any, transform: np.ndarray):
    """Export an already-frozen surface reference without updating the map."""
    np.savez_compressed(path, object_id=snapshot.object_id, label=snapshot.label,
                        points_object=snapshot.reference_points_world(np.eye(4)),
                        colors_rgb=snapshot.reference_colors_rgb, T_world_object=transform)


@dataclass(frozen=True)
class MaskViewConfig:
    # Numerical equality tolerances, not learned camera-motion invariance.
    translation_tolerance_m: float = 1e-6
    rotation_tolerance_rad: float = 1e-6
    intrinsics_tolerance: float = 1e-6

    def __post_init__(self):
        if not all(np.isfinite(v) and v >= 0 for v in asdict(self).values()):
            raise ValueError('mask viewpoint tolerances must be finite and nonnegative')


@dataclass(frozen=True)
class RGBReferenceFrame:
    """Owned RGB and camera metadata for map-based visibility; no depth copy."""

    rgb: np.ndarray
    intrinsics: CameraIntrinsics
    pose: CameraPose
    timestamp_s: float
    frame_id: str

    def __post_init__(self):
        rgb = np.array(self.rgb, copy=True)
        if rgb.shape != (self.intrinsics.height, self.intrinsics.width, 3) or rgb.dtype != np.uint8:
            raise ValueError('reference RGB must match camera intrinsics and use uint8')
        if not np.isfinite(self.timestamp_s) or not str(self.frame_id).strip():
            raise ValueError('invalid reference timestamp or camera frame')
        rgb.setflags(write=False)
        object.__setattr__(self, 'rgb', rgb)


@dataclass(frozen=True)
class MaskRGBReference:
    object_id: str
    label: str
    provisional_track_id: int
    source_frame_index: int
    source_rgb_stamp_ns: int
    frame: RGBDFrame | RGBReferenceFrame
    mask: np.ndarray

    def __post_init__(self):
        mask = np.array(self.mask, dtype=bool, copy=True)
        if mask.shape != self.frame.rgb.shape[:2]:
            raise ValueError('reference mask must align with stored RGB-D')
        if not self.object_id or not self.label:
            raise ValueError('reference object identity and label required')
        mask.setflags(write=False)
        object.__setattr__(self, 'mask', mask)


def mask_view_gate(reference: MaskRGBReference, frame: RGBDFrame, config: MaskViewConfig) -> str:
    source = reference.frame
    if source.rgb.shape != frame.rgb.shape:
        return 'image_shape_mismatch'
    if source.frame_id != frame.frame_id:
        return 'camera_frame_mismatch'
    if not np.allclose(source.intrinsics.matrix, frame.intrinsics.matrix,
                       atol=config.intrinsics_tolerance, rtol=0):
        return 'intrinsics_mismatch'
    translation = np.linalg.norm(source.pose.translation-frame.pose.translation)
    # Antisymmetric part + trace avoid arccos amplification near identical poses.
    relative = source.pose.rotation.T @ frame.pose.rotation
    sine = np.linalg.norm([relative[2, 1]-relative[1, 2], relative[0, 2]-relative[2, 0],
                           relative[1, 0]-relative[0, 1]])/2
    cosine = np.clip((np.trace(relative)-1)/2, -1, 1)
    angle = np.arctan2(sine, cosine)
    if translation > config.translation_tolerance_m or angle > config.rotation_tolerance_rad:
        return 'viewpoint_mismatch'
    return 'valid'


def save_mask_rgb_reference(path: str | Path, reference: MaskRGBReference):
    path = Path(path)
    temporary = path.with_name('.'+path.name+'.tmp')
    frame = reference.frame
    has_depth = isinstance(frame, RGBDFrame)
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, schema_version=1 if has_depth else 2,
            kind='fixed_view_dense_rgb_mask_v1' if has_depth else 'fixed_view_rgb_mask_v2',
            object_id=reference.object_id, label=reference.label,
            provisional_track_id=reference.provisional_track_id, source_frame_index=reference.source_frame_index,
            source_rgb_stamp_ns=np.int64(reference.source_rgb_stamp_ns),
            rgb=frame.rgb, K=frame.intrinsics.matrix,
            T_world_camera=frame.pose.T_world_camera, timestamp_s=frame.timestamp_s, frame_id=frame.frame_id,
            mask_packed=np.packbits(reference.mask), mask_shape=reference.mask.shape,
            ground_truth='unverified', identity_status='provisional',
            **({'depth_m': frame.depth_m} if has_depth else {}))
    temporary.replace(path)


def load_mask_rgb_reference(path: str | Path) -> MaskRGBReference:
    with np.load(path, allow_pickle=False) as data:
        schema = int(data['schema_version'])
        kind = str(data['kind'].item())
        if (schema, kind) not in {(1, 'fixed_view_dense_rgb_mask_v1'), (2, 'fixed_view_rgb_mask_v2')}:
            raise ValueError('unsupported mask reference schema')
        rgb = data['rgb']
        metadata = dict(rgb=rgb,
            intrinsics=CameraIntrinsics.from_matrix(data['K'], width=rgb.shape[1], height=rgb.shape[0]),
            pose=CameraPose(data['T_world_camera']), timestamp_s=float(data['timestamp_s']),
            frame_id=str(data['frame_id'].item()))
        frame = (RGBDFrame(**metadata, depth_m=data['depth_m']) if schema == 1
                 else RGBReferenceFrame(**metadata))
        shape = tuple(int(value) for value in data['mask_shape'])
        mask = np.unpackbits(data['mask_packed'], count=int(np.prod(shape))).reshape(shape).astype(bool)
        return MaskRGBReference(str(data['object_id'].item()), str(data['label'].item()),
            int(data['provisional_track_id']), int(data['source_frame_index']), int(data['source_rgb_stamp_ns']), frame, mask)


def support_box(mask, padding=.25):
    """Padded pixel box around a reference mask: (x0, y0, x1, y1)."""
    ys, xs = np.where(mask)
    if not len(xs):
        raise ValueError("empty reference mask")
    h, w = mask.shape
    dx = (xs.max()-xs.min()+1)*padding
    dy = (ys.max()-ys.min()+1)*padding
    return (max(0, int(np.floor(xs.min()-dx))), max(0, int(np.floor(ys.min()-dy))),
            min(w, int(np.ceil(xs.max()+1+dx))), min(h, int(np.ceil(ys.max()+1+dy))))


def _letterbox_mask(mask, box):
    from PIL import Image

    x0, y0, x1, y1 = box
    crop = mask[y0:y1, x0:x1]
    scale = min(SUPPORT_SIDE/crop.shape[1], SUPPORT_SIDE/crop.shape[0])
    nw = max(1, round(crop.shape[1]*scale))
    nh = max(1, round(crop.shape[0]*scale))
    nearest = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
    image = Image.fromarray(crop.astype(np.uint8)*255).resize((nw, nh), nearest)
    out = np.zeros((SUPPORT_SIDE, SUPPORT_SIDE), np.uint8)
    left = (SUPPORT_SIDE-nw)//2
    top = (SUPPORT_SIDE-nh)//2
    out[top:top+nh, left:left+nw] = np.asarray(image)
    return out > 0


def visible_support_cells(mask, box):
    """Cells of the letterboxed mask box that are at least half visible."""
    n = SUPPORT_SIDE // SUPPORT_CELL
    m = _letterbox_mask(mask, box)
    return m.reshape(n, SUPPORT_CELL, n, SUPPORT_CELL).mean(axis=(1, 3)) >= .5
