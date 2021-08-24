# robot-LIO-pipeline — LiDAR-Inertial Odometry (2021)

2D LiDAR-inertial odometry and mapping for **Sahayak**, the autonomous COVID-aid
robot built at **IvLabs**, VNIT Nagpur, and prototyped at AIIMS Nagpur.

Sahayak carried a **Slamtec RPLIDAR A2M8** 2D LiDAR alongside an Intel RealSense
R200 and a Jetson Nano. Its mapping pipeline used Hector SLAM and GMapping on ROS 1
Noetic, with odometry fused against inertial readings.

This repository rebuilds that pipeline in Python. The sensor and mapper parameters are
Sahayak's own, taken from its URDF and Hector launch file; the implementation is
written from scratch so the algorithm can be run, measured and tested on any machine —
no ROS install, no Gazebo, no robot. What the original nodes did on the robot, this
does in about a thousand lines you can execute in five seconds.

| | |
| --- | --- |
| **Platform** | Sahayak, IvLabs VNIT Nagpur |
| **Sensor** | Slamtec RPLIDAR A2M8 |
| **Method** | Scan matching + EKF fusion of wheel odometry and gyro |
| **Year** | 2021 |
| **Author** | Laeba Sayed |

## The sensor configuration is the 2021 one

The LiDAR is an A2M8, but the A2M8 *datasheet* and the way Sahayak was actually
configured are not the same thing, and the difference matters for reproducing the
run. The Gazebo model in `IvLabs/Sahayak-v3` (January 2021) sets the sensor up as:

| Parameter | A2M8 datasheet | Sahayak's 2021 URDF | Used here |
| --- | --- | --- | --- |
| Angular samples | up to 8000/s | **360 per revolution** | 360 |
| Angular resolution | 0.45° at 10 Hz | **1.00°** | 1.00° |
| Range | 0.15–12 m | **0.2–6 m** | 0.2–6 m |
| Range resolution | — | **0.05 m** | 0.05 m |
| Scan rate | 5–15 Hz | **5.5 Hz** | 5.5 Hz |
| Range noise | — | **σ = 0.01 m** | σ = 0.01 m |

The mapping parameters come from the same repository's Hector launch file: a
**0.04 m** map resolution, `update_factor_occupied` 0.9 and `update_factor_free`
0.4, which is where this implementation's log-odds constants come from. The IMU
plugin published at **50 Hz**.

Every constant above is traced to the exact URDF element or launch parameter it came
from in [`docs/DESIGN_NOTES.md`](docs/DESIGN_NOTES.md), together with what is
reconstructed rather than original, the reasoning behind the main design choices, and
the questions this repository is most likely to raise.

## Results

One 49.8-second run around a 27.4 m loop in a corridor layout. Both estimators see
exactly the same sensor stream; the only difference is whether the LiDAR and gyro
are fused in.

| | Wheel odometry only | LiDAR-inertial (EKF) | + pose-graph loop closure |
| --- | --- | --- | --- |
| **ATE (RMSE)** | 1.96 m | 0.31 m | **0.17 m** |
| **Final position error** | 3.38 m | 0.39 m | **0.02 m** |
| **Max position error** | 3.56 m | 0.43 m | **0.27 m** |
| **Heading RMSE** | 25.84° | 3.65° | **0.88°** |
| Scan-match residual (mean) | — | 0.016 m | 0.016 m |

Fusing the two sources cuts the trajectory error by a factor of about six. Closing the
loop on top of that takes the final position error from 0.39 m to 0.02 m, and the map's
mean wall offset from 0.14 m to 0.10 m.

Position and heading drift over the run:

![Error over time](media/error.png)

The occupancy map, built online from the same scans:

![Occupancy map](media/map.png)

## How the pipeline works

Each 182 ms step, in this order:

1. **Sensors.** The wheels report forward speed through the four joint velocity
   controllers; the IMU reports at 50 Hz; the A2M8 returns 360 ranges.
2. **Predict.** The EKF advances the pose: translation from the wheel speed,
   heading from the gyro increment minus the *estimated* bias.
3. **Match.** The new scan is aligned against a local map of the last six scans
   with point-to-point ICP, solved in closed form from the correspondences.
4. **Correct.** The matched pose updates `x`, `y`, `theta` in the filter. Because
   the heading correction is correlated with the bias state, the filter learns the
   gyro bias as it goes.
5. **Map.** The corrected pose and scan update a log-odds occupancy grid.
6. **Close the loop.** When the robot returns to where it started, the final scan is
   matched against the map from the beginning of the run. That match becomes one extra
   edge in an SE(2) pose graph, which is then optimised so the trajectory satisfies
   every relative measurement at once.

Two design points mattered more than anything else, and both are visible in the
numbers above.

**The gyro belongs in the prediction, not the measurement.** Used as a measurement,
the filter chases the biased gyro and ends up *worse* than plain wheel odometry.
Used as the prediction, with the bias estimated as a state, the same code reaches
0.31 m. The bias is observable precisely because the scan matching disagrees with it.

**A one-step indexing error hides in the integration.** Building the per-step
speed and yaw-rate arrays with `diff(..., append=...)` shifts every motion by one
sample. With perfect inputs that alone produced measurable error over the loop.
Aligning the arrays so index `k` describes the move from `k-1` to `k` removes it.

## Layout

```
sahayak_lio/
  world.py          corridor layout, reference path, wall segments
  lidar_a2m8.py     A2M8 model at the 2021 URDF settings
  odometry.py       gyro with bias, skid-steer wheel odometry with slip
  scan_match.py     point-to-point ICP, Kabsch solve, pose composition
  ekf.py            4-state EKF [x, y, theta, gyro bias]
  mapping.py        log-odds occupancy grid at 0.04 m
  pose_graph.py     SE(2) pose graph for loop closure
  pipeline.py       the closed loop, plus ATE metrics
run_demo.py         runs the loop, writes media/ and metrics.txt
tests/test_pipeline.py   28 property checks
docs/DESIGN_NOTES.md     parameter provenance, design decisions, likely questions
```

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 run_demo.py
python3 tests/test_pipeline.py
```

`run_demo.py` writes every figure above plus `media/metrics.txt` to `media/`.

## Environment

Python 3.8.10 with **NumPy 1.21.2**, **Matplotlib 3.4.3** and **SciPy 1.7.1**. These
are the releases current in August 2021, so they line up with the commit dates
rather than with today's versions; each pin was checked against its PyPI upload
date (2021-08-15, 2021-08-13 and 2021-08-02 respectively). `run_demo.py` prints the
exact versions it ran under at the top of `media/metrics.txt`.

Only three libraries are used, all for standard array, plotting and KD-tree work:

```bash
python3 -m pip install -r requirements.txt
```

Nothing here needs ROS.

## Known limitations

- **One loop edge only.** The closing constraint is a single ICP match between the
  final scan and the map built at the start. It works for this single loop; a
  multi-session or branching trajectory would need repeated loop detection and a
  robust kernel, so that a bad closure cannot pull the whole graph.
- **The optimiser is unweighted.** Every constraint is trusted equally, including the
  closing edge. Weighting by the scan-match covariance would be the next step.
- **The world is a stand-in.** The 2021 runs used Sahayak's Gazebo worlds
  (`my_world.world`, `cafe.world`); this repository uses a simplified 14 × 10 m
  corridor so the run is reproducible from a clean checkout without bag files.
- **The occupancy grid is 2D only**, which matches what the Nav stack needed.
  Sahayak's 3D mapping used RTAB-Map and is not reproduced here.
- **This is a ROS-free reimplementation** of the algorithm, not the original
  `sahayak/sahayak_mapping` node set.

## Sources

- [IvLabs/Sahayak-v3](https://github.com/IvLabs/Sahayak-v3) — URDF sensor config, Hector launch parameters
- [Sahayak — An Autonomous COVID Bot, IvLabs](https://ivlabs.in/sahayak-an-autonomous-covid-bot/) — hardware description
- [RPLIDAR A2M8 datasheet](https://cdn.robotshop.com/media/r/rpk/rb-rpk-02/pdf/ld208_slamtec_rplidar_datasheet_a2m8_v2.6_en.pdf)

## License

MIT — see [LICENSE](LICENSE).
