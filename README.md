# Two-Stage SLAM (GMapping + AMCL) vs. End-to-End FastSLAM2

<p align="center">
  <img src="fastslam2/sample_output/trajectory_comparison.png" alt="AMCL ground-truth reference and FastSLAM2 trajectory comparison" width="800">
</p>

<p align="center"><em>Stored comparison result: AMCL is used as the ground-truth reference.</em></p>

This project processes the same recorded rosbag through two pipelines and compares the resulting robot pose trajectories:

- **GMapping + AMCL (two-stage baseline):** builds an occupancy-grid map first, then localizes the same run against that pre-built map.
- **FastSLAM2 with dual-LiDAR fusion:** fuses the front and rear scans, then builds the map and estimates the pose simultaneously in one pass.

Both pipelines ultimately produce a pose trajectory. In this project, the AMCL trajectory is used as the ground-truth reference for comparison with FastSLAM2 in `vision.py`.

## GMapping + AMCL Baseline

The ROS pipeline first uses `scan_merger.py` to fuse the front and rear LiDAR scans into a single `LaserScan`. GMapping consumes this fused scan together with odometry to build an occupancy-grid map, saved as `.pgm`/`.yaml` files. AMCL then loads that pre-built map and replays the same recorded run to estimate the robot pose. Thus, GMapping and AMCL are separate stages: mapping first, localization second.

```mermaid
flowchart LR
  A["Recorded rosbag"] --> B["Dual-LiDAR fusion<br/>(ROS scan_merger.py)"]
  B --> C["GMapping"] --> D["Map (.pgm/.yaml)"] --> E["AMCL"] --> F["AMCL trajectory"]

  A --> G["get_scan_points.py"] --> H["LidarFusion.py"] --> I["FastSLAM2<br/>(mapping + localization)"] --> J["FastSLAM2 trajectory"]

  F --> K["vision.py<br/>trajectory comparison"]
  J --> K
```

## FastSLAM2 and My Contribution

The FastSLAM2 core (occupancy grid, correlation-based scan matching, and particle filter) is adapted from **[xiaofeng419/SLAM-2D-LIDAR-SCAN](https://github.com/xiaofeng419/SLAM-2D-LIDAR-SCAN)**, which targets a single 2D LiDAR with roughly a 250° field of view. FastSLAM2 builds the map and estimates the pose simultaneously.

My main contribution is extending this pipeline to dual-LiDAR data. **[`fastslam2/LidarFusion.py`](fastslam2/LidarFusion.py)** transforms the front and rear scans into the robot's `base_link` frame using their measured mounting offsets/rotations, merges the point clouds, and re-samples them into a synthetic 360° scan. The FastSLAM2 core then consumes this fused scan. I also built the surrounding ROS and offline tooling: the ROS fusion node ([`scan_merger.py`](ros1_ws/src/slam_pkg/scripts/scan_merger.py)), bag-to-JSON extraction ([`get_scan_points.py`](fastslam2/get_scan_points.py)), and `map`-frame pose logging ([`pose_recorder.py`](ros1_ws/src/slam_pkg/scripts/pose_recorder.py)). See [`fastslam2/README.md`](fastslam2/README.md) for the fusion math.

## Repository structure

```
ros1_ws/src/slam_pkg/     ROS1 (catkin) package: AMCL/GMapping launch files,
                           the online scan-fusion node, pose logging, bag filtering
fastslam2/                 Offline, ROS-independent FastSLAM2 implementation
  ├── LidarFusion.py        ★ dual-LiDAR fusion (my contribution)
  ├── OccupancyGrid.py, ScanMatcher_OGBased.py, Fastslam.py   core FastSLAM2
  ├── get_scan_points.py    rosbag → JSON extraction for the offline pipeline
  ├── vision.py              trajectory plotting
  ├── experiments/           a variant where every particle keeps its own map
  │                          (closer to the original FastSLAM2 paper — see its README)
  └── sample_output/         example outputs (poses, map, comparison plot)
```

## Requirements

- ROS1 (Noetic or Melodic) with the `amcl`, `gmapping`, `map_server`, `rosbag`, `tf2_ros` packages, for the `ros1_ws` half
- Python 3 with the packages in [`requirements.txt`](requirements.txt), for the `fastslam2` half (no ROS dependency)

```bash
pip install -r requirements.txt
```

## Configuring your own data paths

This code was written against one specific dataset layout and still has a few paths that need to be pointed at your own data. Nothing here will run out of the box — search for `TODO` to find every spot:

| File | What to set |
|---|---|
| `fastslam2/config.py` | `DATA_ROOT` and the `RECORDING_NAME*` / `SAVEDFILE*` variables — which recording/sub-run each script should use |
| `ros1_ws/src/slam_pkg/launch/amcl.launch`, `gmapping.launch` | `data_dir` / `bag_file` launch args (override with `roslaunch ... data_dir:=/your/path bag_file:=your.bag`) |
| `ros1_ws/src/slam_pkg/scripts/pose_recorder.py` | default `out_file` (normally overridden via the launch file's `out_file` param) |
| `ros1_ws/src/slam_pkg/scripts/clean_map.py` | `input_bag` / `output_bag` |
| `fastslam2/OccupancyGrid.py`, `fastslam2/ScanMatcher_OGBased.py`, `fastslam2/experiments/ScanMatcher_OGBased_test.py` | the demo `main()` at the bottom of each file reads a hardcoded `DualSensorData.json` path — only relevant if you run these files standalone rather than importing them |
| `fastslam2/vision.py` | `comparison_files['FastSLAM2 (dual-LiDAR)']` — point it at your own FastSLAM2 output (the pose JSON written by `Fastslam.py`) |

## Acknowledgements

The FastSLAM2 core in `fastslam2/` (`OccupancyGrid.py`, `ScanMatcher_OGBased.py`, `Fastslam.py`, and their `experiments/` variants) is adapted from [xiaofeng419/SLAM-2D-LIDAR-SCAN](https://github.com/xiaofeng419/SLAM-2D-LIDAR-SCAN). That repository does not declare an explicit license; the modifications here are shared for portfolio/educational purposes with attribution. See [LICENSE](LICENSE) for how this applies to the rest of the code in this repository.

## License

MIT, for the code originated in this repository. See [LICENSE](LICENSE) for details on the parts adapted from a third-party source.
