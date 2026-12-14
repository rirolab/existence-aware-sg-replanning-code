#!/usr/bin/env python3
"""Launch the standalone OAK-D Pro W pipeline with its fixed extrinsic."""

from __future__ import annotations

import argparse
import math
import os

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription, LaunchService
from launch.actions import GroupAction, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node, SetRemap


TRANSFORM_KEY = "base_link_to_oak_rgb_camera_frame"
OAK_TREE_ROOT = "oak-d-base-frame"


def load_extrinsic(path: str) -> tuple[str, list[float], list[float]]:
    with open(path, encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    transform = config["transforms"][TRANSFORM_KEY]
    parent = str(transform["parent_frame"])
    measured_child = str(transform["child_frame"])
    translation = [float(value) for value in transform["translation_m"]]
    quaternion = [float(value) for value in transform["quaternion_xyzw"]]
    if parent != "base_link" or measured_child != "oak_rgb_camera_frame":
        raise ValueError("OAK extrinsic must describe base_link -> oak_rgb_camera_frame")
    if len(translation) != 3 or len(quaternion) != 4:
        raise ValueError("invalid OAK extrinsic dimensions")
    if not all(math.isfinite(value) for value in translation + quaternion):
        raise ValueError("OAK extrinsic contains non-finite values")
    norm = math.sqrt(sum(value * value for value in quaternion))
    if not math.isclose(norm, 1.0, abs_tol=1e-3):
        raise ValueError(f"OAK quaternion is not normalized: {norm:.6f}")
    return parent, translation, quaternion


def build_description(
    params_file: str, extrinsics_file: str, camera_model: str
) -> LaunchDescription:
    camera_launch = os.path.join(
        get_package_share_directory("depthai_ros_driver"),
        "launch",
        "camera.launch.py",
    )
    parent, translation, quaternion = load_extrinsic(extrinsics_file)
    camera = GroupAction(
        actions=[
            SetRemap(src="/robot_description", dst="/oak/robot_description"),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(camera_launch),
                launch_arguments={
                    "name": "oak",
                    "camera_model": camera_model,
                    "params_file": params_file,
                    "rectify_rgb": "true",
                    "pointcloud.enable": "false",
                }.items(),
            ),
        ]
    )
    extrinsic = Node(
        package="tf2_ros",
        executable="static_transform_publisher",
        name="pvsg_oak_extrinsics",
        arguments=[
            "--x",
            str(translation[0]),
            "--y",
            str(translation[1]),
            "--z",
            str(translation[2]),
            "--qx",
            str(quaternion[0]),
            "--qy",
            str(quaternion[1]),
            "--qz",
            str(quaternion[2]),
            "--qw",
            str(quaternion[3]),
            "--frame-id",
            parent,
            "--child-frame-id",
            OAK_TREE_ROOT,
        ],
    )
    return LaunchDescription([camera, extrinsic])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--params-file", required=True)
    parser.add_argument("--extrinsics-file", required=True)
    parser.add_argument("--camera-model", default="OAK-D-PRO-W")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for path in (args.params_file, args.extrinsics_file):
        if not os.path.isfile(path):
            parser.error(f"file does not exist: {path}")
    parent, translation, quaternion = load_extrinsic(args.extrinsics_file)
    if args.check:
        print("OAK-D Pro W launch configuration: PASS")
        print(f"static TF: {parent} -> {OAK_TREE_ROOT}")
        print(f"translation={translation} quaternion_xyzw={quaternion}")
        return 0
    service = LaunchService()
    service.include_launch_description(
        build_description(
            os.path.abspath(args.params_file),
            os.path.abspath(args.extrinsics_file),
            args.camera_model,
        )
    )
    return service.run()


if __name__ == "__main__":
    raise SystemExit(main())
