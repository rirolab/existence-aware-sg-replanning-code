# Robot mask geometry assets

`configs/geometry/ffw_right_arm_surface_points_fast.npz` (project root relative)
is the runtime surface-point cache for
the URDF/OAK robot-mask provider and the right-gripper evidence runner.

`ffw_description/` contains only the FFW URDF and collision STL files needed to
rebuild that cache. The upstream `ffw_description` package is Apache-2.0; its
package metadata is retained in `ffw_description/package.xml`.

Rebuild the runtime cache after changing the URDF or mesh files:

```bash
/usr/bin/python3 runners/build_robot_mesh_point_cache.py \
  --urdf robot_mask/assets/ffw_description/urdf/ffw_bg2_rev4_follower/ffw_bg2_follower.urdf \
  --package-root robot_mask/assets/ffw_description \
  --output configs/geometry/ffw_right_arm_surface_points_fast.npz \
  --spacing-mm 4.0 \
  --max-points-per-link 15000
```
