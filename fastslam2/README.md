# FastSLAM2 (offline, dual-LiDAR)

A ROS-independent, offline particle-filter SLAM pipeline. It takes a JSON export of raw front/rear LiDAR scans and wheel odometry and produces an estimated trajectory plus an occupancy-grid map.

Base algorithm adapted from [xiaofeng419/SLAM-2D-LIDAR-SCAN](https://github.com/xiaofeng419/SLAM-2D-LIDAR-SCAN) (single-LiDAR FastSLAM2). This version adds `LidarFusion.py` to support a robot with two LiDARs instead of one.

## Pipeline

`get_scan_points.py` (rosbag → `DualSensorData.json`) → `Fastslam.py` (`main()`), which for every frame:

1. Fuses the raw front/rear scans into one 360° scan (`LidarFusion.process_scan`)
2. Updates every particle's pose estimate via correlation-based scan matching against the map (`ScanMatcher_OGBased.matchScan`)
3. Paints the best particle's scan into the shared occupancy grid (`OccupancyGrid.updateOccupancyGrid`)
4. Resamples particles when the effective particle count drops too low
5. Appends the best particle's pose to the output JSON

## Dual-LiDAR fusion (`LidarFusion.py`)

Each LiDAR returns a flat array of distances; the angle of the `i`-th reading isn't stored explicitly, it's implied by its index:

```
angle_i = angle_min + i * angle_inc
```

`angle_min` is the angle of the first reading and `angle_inc` is the angular step between readings — both fixed properties of the sensor. This angle is in the *LiDAR's own frame*, so each reading is first converted to a local (x, y) point (`r·cos(angle_i)`, `r·sin(angle_i)`), then rotated and translated into the robot's `base_link` frame using that LiDAR's measured mounting rotation and offset (obtained via `tf_echo` on the real robot):

```
x_base = offset_x + cos(rot)*x_local - sin(rot)*y_local
y_base = offset_y + sin(rot)*x_local + cos(rot)*y_local
```

With both scans expressed in the same frame, `process_scan()`:

1. Concatenates the two point clouds
2. Converts back to polar coordinates around the robot's center
3. Bins the points into a uniform 360° angular grid (bin size = the LiDAR's native angular resolution)
4. For bins that received points from both LiDARs (their fields of view overlap), keeps only the **nearest** point — a closer obstacle occludes anything behind it in the same direction, so this matches what a real single 360° LiDAR would have measured
5. Leaves bins with no data as unknown (`inf`)

The result is a synthetic 360° scan that the rest of the (originally single-LiDAR) FastSLAM2 pipeline consumes without any further changes.

## `experiments/`

An alternate implementation where each particle keeps its own independent occupancy grid and scan matcher, instead of all particles sharing one map built from the single best particle. This is closer to the FastSLAM2 paper's actual design (pose *and* map are both per-particle random variables) — see [`experiments/README.md`](experiments/README.md).

## Configuration

See the main [README](../README.md#configuring-your-own-data-paths) for which paths in `config.py` need to be set before running anything here.
