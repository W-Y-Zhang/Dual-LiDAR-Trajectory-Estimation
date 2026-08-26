# Experiments: per-particle independent maps

`Fastslam.py` (the main version, one level up) uses a **shared map**: at each step, only the single best-weighted particle's scan is painted into one common `OccupancyGrid`, and every particle scores its scan match against that shared map. This is a common simplification — it's cheaper and avoids maintaining N separate grids — but it isn't quite what the FastSLAM2 paper describes.

In the actual FastSLAM2 formulation, both the robot's pose *and* the map are per-particle random variables: each particle carries its own belief about the map, built only from its own trajectory. `Fastslam_test.py` implements this instead:

- `Particle.__init__` now takes `ogParameters`/`smParameters` and builds its **own** `OccupancyGrid` + `ScanMatcher` (see `ScanMatcher_OGBased_test.py`), rather than sharing the `ParticleFilter`'s single instance
- Each particle updates its own map from its own matched scan, so resampling actually resamples "pose + map" pairs together, as the algorithm intends

`Fastslam_interpolation.py` builds on this per-particle-map version and adds timestamp handling for aligning frames — it was a work-in-progress and is included for reference rather than as a finished, documented tool.

## Why keep both

The shared-map version is what actually produced the results in `sample_output/` — it's simpler and was enough to get a working comparison against AMCL/GMapping running on real robot data. This per-particle version is kept separate to show the more theoretically faithful (and more expensive) alternative, without complicating the main pipeline that the rest of the README documents.
