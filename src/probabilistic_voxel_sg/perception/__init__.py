"""All 2D perception components used before RGB-D voxel mapping.

Layout:
    detection/     GroundingDINO boxes and semantic scores
    segmentation/  MobileSAM masks
    tracking/      MASA and other 2D association backends
    features/      DINOv3 appearance embeddings
    online/        resident model and MASA servers for ROS/live input

``tracking_3d`` deliberately remains outside this package: it consumes the
2D perception result together with depth and estimates a world-space pose.
"""
