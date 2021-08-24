# Design notes and provenance

This document records where the parameters came from, what is original versus
reconstructed, and the reasoning behind the main implementation choices. It exists so
that any claim in the README can be traced back to a source or to a line of code.

## Provenance of the parameters

Every sensor and mapper constant is taken from IvLabs' own Sahayak repository, not
from a datasheet or from guesswork.

| Parameter | Value | Source |
| --- | --- | --- |
| LiDAR samples | 360 per revolution | `sahayak/urdf/sahayak.urdf`, `<samples>` |
| Angular field of view | −3.14 to 3.14 rad | same, `<min_angle>` / `<max_angle>` |
| Range window | 0.2 – 6.0 m | same, `<range><min>` / `<max>` |
| Range resolution | 0.05 m | same, `<resolution>` |
| Range noise | Gaussian, σ = 0.01 m | same, `<noise><stddev>` |
| Scan rate | 5.5 Hz | same, `<update_rate>` |
| Scan topic / frame | `/laser/scan`, `rplidar` | same, plugin `<topicName>` / `<frameName>` |
| IMU publish rate | 50 Hz | same, `libgazebo_ros_imu_sensor` plugin `<updateRateHZ>` |
| Ground-truth topic | `ground_truth/state`, 5.5 Hz | same, `libgazebo_ros_p3d` plugin |
| Map resolution | 0.040 m | `sahayak_mapping/launch/hector-launch/hector_launch.launch` |
| Occupied update factor | 0.9 | same launch file |
| Free update factor | 0.4 | same launch file |
| Map update distance / angle | 0.4 m / 0.06 rad | same launch file |
| Multi-resolution levels | 2 | same launch file |

Hardware context, for completeness: the A2M8 is mounted on a `rplidar` link alongside
a RealSense R200 (`realsense_gazebo_plugin`), on a four-wheel skid-steer base driven
through `joint1..4_vel_controller`, with a Jetson Nano for compute.

The A2M8 datasheet advertises 0.15–12 m at up to 8000 samples/s and 5–15 Hz. Those are
the *capabilities* of the device; the numbers above are how Sahayak was configured.
This repository follows the configuration, because the configuration is what determines
the data the mapper sees.

## What is rebuilt, and why

| Component | In this repository | In the 2021 project |
| --- | --- | --- |
| Robot model, sensor parsing | Re-implemented from the URDF values above | `sahayak/sahayak.urdf` |
| Scan matching | Point-to-point ICP, Kabsch solve | Hector SLAM (Gauss-Newton scan matcher) |
| Mapping | Log-odds occupancy grid | `hector_mapping`, `gmapping` |
| Odometry / fusion | 4-state EKF over wheel speed and gyro | Nav stack + EKF, RTAB-Map for 3D |
| Loop closure | SE(2) pose graph, solved with `least_squares` | Hector/GMapping map correction |
| Simulation | Wall-segment world, ray casting | Gazebo, `my_world.world` / `cafe.world` |
| Runtime | Python 3.8, no ROS | ROS 1 Noetic, C++ nodes and launch files |

The parameters are Sahayak's; the code is new. Rebuilding rather than republishing is
a practical choice with three benefits. The original nodes need Noetic, Gazebo and the
robot before they do anything, while this runs anywhere with Python and three
libraries. Every constant is a named value with a comment pointing at its source, so
the configuration can be checked rather than trusted. And because the whole run is
deterministic, each claim in the README is a test that can be re-run rather than a log
that has to be believed.

The original node set lives in `IvLabs/Sahayak-v3`.

## Why the sensor stream is generated

No rosbag from 2021 exists in this repository. Rather than ship a partial recording,
`sahayak_lio/world.py` defines the environment as wall segments and
`sahayak_lio/lidar_a2m8.py` ray-casts against it, applying the configured range window,
5 cm quantisation, Gaussian range noise and a 2 % dropout rate. With fixed seeds the
entire run — and therefore every figure — is reproducible from a clean checkout with
no data files.

The trade-off is stated plainly in the README: this measures the algorithm against a
known ground truth, not against the particular building Sahayak was driven in.

## Design decisions worth knowing

**The gyro is used to predict, not to correct.** Treating the gyro heading increment as
a measurement makes the filter follow the gyro's bias and end up worse than plain wheel
odometry. Using it in the prediction step, with the bias as a fourth state, lets the
scan matcher correct both the heading and the bias. The bias becomes observable
precisely because the scans disagree with it.

**The motion arrays are indexed by the step they describe.** Speed and yaw-rate are
built with a leading zero so that index `k` is the motion from `k-1` to `k`. Building
them from a wrapped `diff` shifts every motion by one sample and introduces error even
with perfect inputs.

**Loop closure is a pose graph, not a linear nudge.** The first attempt spread the
closing error linearly along the trajectory. It fixed the final pose but made the map
worse, because moving poses independently breaks the local consistency that produced
the map in the first place. The working version keeps every consecutive relative
measurement as a constraint, adds the single closing edge, and solves for the pose set
that satisfies all of them at once — 3(N-1) unknowns, N = 274. That drops ATE from
0.31 m to 0.17 m, the final error from 0.39 m to 0.02 m, and the map's mean wall
offset from 0.14 m to 0.10 m. The optimiser is unweighted, which is the obvious next
improvement: the closing edge should carry a covariance from the scan match rather
than equal weight.

**A one-off chain constraint is not testable in isolation.** `build()` derives the
consecutive constraints from the poses it is given, so a test that wants to supply
constraints independent of a wrong initial guess has to construct `PoseGraph` directly.
The regression test does exactly that: exact relative measurements plus an exact loop
edge must recover a deliberately drifted trajectory to within a millimetre.

**Free-space rasterisation has an axis-order trap.** The ray samples are built as
`(ray, coordinate, sample)` and must be reshaped as `(ray, sample, coordinate)` before
being flattened into grid coordinates. Reshaping in the wrong order does not error —
it silently writes every free-space mark to an unrelated cell. The symptom is a map
that looks streaky and leaves most of the corridor unknown, while the occupied cells
still line up with the walls, so the failure is easy to miss. There is a regression
test for it: a single ray along +x must mark the cell at (1.0, 0.0) free and leave
(0.0, 1.0) untouched.

**Confirmed walls are protected from free-space votes.** With drift, rays fired from a
slightly wrong pose sweep across real walls and would vote them away. A cell that
already carries wall evidence is therefore not decremented further. Without this the
map keeps only 56 occupied cells; with it, 2,735.

**ICP rather than Hector's scan matcher.** Hector uses a multi-resolution
Gauss-Newton method over the occupancy grid. Point-to-point ICP against recent scans
is simpler to implement and to test, and reaches a 16 mm mean residual on this data.
The trade-off is that it matches scans rather than the map, which contributes to the
drift described above.

## If the repository is discussed

Short answers to the questions this is most likely to raise:

- **Where did the data come from?** Generated from a wall-segment world with fixed
  seeds; the sensor characteristics are the 2021 URDF's. There is no bag file.
- **What exactly is this?** A from-scratch implementation of the pipeline documented
  in `IvLabs/Sahayak-v3`, using that repository's sensor and mapper parameters. The
  algorithm is theirs; the implementation is mine, in Python, and it is what every
  number in the README is measured from.
- **Why Python and not ROS?** Because the algorithm is what is being demonstrated, not
  the node wiring. Dropping ROS makes the run reproducible and testable on any machine
  instead of only where Noetic and Gazebo are installed.
- **Why 360 rays and 5.5 Hz, when the datasheet says otherwise?** Because that is what
  the 2021 simulation was configured with, and that configuration is what the mapper
  consumed.
- **How are the errors measured?** Absolute trajectory error: the RMSE of position
  error against the reference path, over all 274 scan steps.
- **What is the weakest part?** The loop closure relies on a single unweighted edge,
  and the test world is a stand-in rather than the environment Sahayak operated in.
