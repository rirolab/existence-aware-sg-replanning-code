"""Load URDF collision STL files and build deterministic surface-point caches."""

from __future__ import annotations

import hashlib
import json
import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


CACHE_SCHEMA_VERSION = 1


def load_binary_stl(path: Path | str) -> np.ndarray:
    """Return binary STL triangles with shape ``Tx3x3``."""
    path = Path(path)
    data = path.read_bytes()
    if len(data) < 84:
        raise ValueError(f"STL is too short: {path}")
    triangle_count = struct.unpack_from("<I", data, 80)[0]
    expected_size = 84 + triangle_count * 50
    if len(data) != expected_size:
        raise ValueError(
            f"expected binary STL size {expected_size}, got {len(data)}: {path}"
        )
    record_dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertices", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    records = np.frombuffer(data, dtype=record_dtype, count=triangle_count, offset=84)
    triangles = np.asarray(records["vertices"], dtype=np.float64)
    if not np.isfinite(triangles).all():
        raise ValueError(f"STL contains a non-finite vertex: {path}")
    return triangles


def rpy_rotation_matrix(rpy) -> np.ndarray:
    roll, pitch, yaw = [float(value) for value in rpy]
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy = math.sin(yaw), math.cos(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def sample_triangle_surface(
    triangles,
    *,
    spacing_m: float,
    seed: int,
    min_points: int = 500,
    max_points: int = 40_000,
) -> np.ndarray:
    """Uniformly sample a triangle mesh surface at approximately ``spacing_m``."""
    triangles = np.asarray(triangles, dtype=np.float64)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
        raise ValueError("triangles must have shape Tx3x3")
    if not np.isfinite(spacing_m) or spacing_m <= 0.0:
        raise ValueError("spacing_m must be positive and finite")
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    areas = 0.5 * np.linalg.norm(np.cross(edges_a, edges_b), axis=1)
    usable = areas > 1e-14
    if not np.any(usable):
        raise ValueError("mesh contains no non-degenerate triangles")
    triangles = triangles[usable]
    areas = areas[usable]
    total_area = float(np.sum(areas))
    point_count = int(math.ceil(total_area / (spacing_m * spacing_m)))
    point_count = min(max(point_count, min_points), max_points)

    generator = np.random.default_rng(seed)
    chosen = generator.choice(len(triangles), size=point_count, p=areas / total_area)
    selected = triangles[chosen]
    root_u = np.sqrt(generator.random(point_count))
    v = generator.random(point_count)
    points = (
        (1.0 - root_u)[:, None] * selected[:, 0]
        + (root_u * (1.0 - v))[:, None] * selected[:, 1]
        + (root_u * v)[:, None] * selected[:, 2]
    )
    return points.astype(np.float32)


def _vector(attribute: str | None, length: int, default) -> np.ndarray:
    if attribute is None:
        return np.asarray(default, dtype=np.float64)
    values = np.fromstring(attribute, sep=" ", dtype=np.float64)
    if values.shape != (length,) or not np.isfinite(values).all():
        raise ValueError(f"expected {length} finite values, got {attribute!r}")
    return values


def collision_mesh_specs(
    urdf_path: Path | str,
    package_root: Path | str,
    link_names,
) -> list[dict]:
    """Resolve selected URDF collision meshes and their link-local transforms."""
    urdf_path = Path(urdf_path).resolve()
    package_root = Path(package_root).resolve()
    links = {element.attrib["name"]: element for element in ET.parse(urdf_path).getroot().findall("link")}
    specs = []
    for link_name in link_names:
        try:
            collision = links[link_name].find("collision")
        except KeyError as error:
            raise ValueError(f"URDF is missing link {link_name}") from error
        if collision is None:
            raise ValueError(f"link {link_name} has no collision geometry")
        mesh = collision.find("geometry/mesh")
        if mesh is None:
            raise ValueError(f"link {link_name} collision is not a mesh")
        uri = mesh.attrib.get("filename", "")
        prefix = "package://ffw_description/"
        if not uri.startswith(prefix):
            raise ValueError(f"unsupported mesh URI for {link_name}: {uri}")
        mesh_path = package_root / uri[len(prefix) :]
        if not mesh_path.is_file():
            raise FileNotFoundError(f"mesh for {link_name} does not exist: {mesh_path}")
        origin = collision.find("origin")
        xyz = _vector(origin.attrib.get("xyz") if origin is not None else None, 3, [0, 0, 0])
        rpy = _vector(origin.attrib.get("rpy") if origin is not None else None, 3, [0, 0, 0])
        scale = _vector(mesh.attrib.get("scale"), 3, [1, 1, 1])
        specs.append(
            {
                "link_name": link_name,
                "mesh_path": mesh_path,
                "translation": xyz,
                "rotation": rpy_rotation_matrix(rpy),
                "scale": scale,
            }
        )
    return specs


def build_surface_cache(
    urdf_path: Path | str,
    package_root: Path | str,
    link_names,
    *,
    spacing_m: float,
    max_points_per_link: int = 40_000,
) -> dict[str, np.ndarray]:
    cache = {}
    for spec in collision_mesh_specs(urdf_path, package_root, link_names):
        triangles = load_binary_stl(spec["mesh_path"])
        triangles = triangles * spec["scale"][None, None, :]
        triangles = triangles @ spec["rotation"].T + spec["translation"]
        seed = int.from_bytes(
            hashlib.sha256(spec["link_name"].encode("utf-8")).digest()[:8],
            "little",
        )
        cache[spec["link_name"]] = sample_triangle_surface(
            triangles,
            spacing_m=spacing_m,
            seed=seed,
            max_points=max_points_per_link,
        )
    return cache


def save_surface_cache(
    path: Path | str,
    link_points: dict[str, np.ndarray],
    *,
    metadata: dict | None = None,
) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    link_names = list(link_points)
    payload = {
        "schema_version": np.int64(CACHE_SCHEMA_VERSION),
        "link_names": np.asarray(link_names),
        "metadata_json": np.asarray(json.dumps(metadata or {}, sort_keys=True)),
    }
    for index, link_name in enumerate(link_names):
        points = np.asarray(link_points[link_name], dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError(f"invalid points for {link_name}")
        payload[f"points_{index}"] = points
    np.savez_compressed(path, **payload)
    return path


def load_surface_cache(path: Path | str) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as data:
        if int(data["schema_version"]) != CACHE_SCHEMA_VERSION:
            raise ValueError(f"unsupported mesh cache schema: {path}")
        link_names = [str(value) for value in data["link_names"].tolist()]
        points = {
            link_name: np.asarray(data[f"points_{index}"], dtype=np.float32).copy()
            for index, link_name in enumerate(link_names)
        }
        metadata = json.loads(str(np.asarray(data["metadata_json"]).item()))
    return points, metadata
