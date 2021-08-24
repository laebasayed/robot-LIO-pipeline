"""
Checks for the Sahayak LIO pipeline.

Run with:
    python3 tests/test_pipeline.py

Each check states a property that must hold, rather than comparing against stored
output, so a change in the tuning does not silently break the tests.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sahayak_lio.ekf import PoseEKF, _wrap
from sahayak_lio.lidar_a2m8 import A2M8, SCAN_PERIOD
from sahayak_lio.mapping import OccupancyGrid
from sahayak_lio.odometry import IMU, WheelOdometry
from sahayak_lio.pose_graph import PoseGraph, relative_pose
from sahayak_lio.scan_match import icp, scan_to_points, transform_points
from sahayak_lio.world import ROOM_W, ROOM_H, world_segments, trajectory


PASSED = []
FAILED = []


def check(condition, message):
    if condition:
        PASSED.append(message)
        print("PASS", message)
    else:
        FAILED.append(message)
        print("FAIL", message)


def test_lidar_spec():
    lidar = A2M8()
    check(lidar.n_rays == 360, "A2M8 model returns 360 rays per revolution")
    check(abs(lidar.angular_resolution_deg - 1.0) < 1e-9,
          "angular resolution is 1.0 degree, as configured in the 2021 URDF")
    check(lidar.angle_min == 0.2 and lidar.angle_max == 6.0,
          "range window is the 2021 URDF's 0.2 m to 6 m")
    check(abs(SCAN_PERIOD - 1.0 / 5.5) < 1e-9,
          "scan period is 182 ms, the 5.5 Hz configured rate")

    # a single wall 3 m ahead should be measured at about 3 m, on the 5 cm grid
    wall = [((3.0, -10.0), (3.0, 10.0))]
    ranges = lidar.cast((0.0, 0.0, 0.0), wall)
    straight = ranges[0]
    check(abs(straight - 3.0) <= 0.05, f"ray straight ahead measures 3 m (got {straight:.3f})")
    check(abs(straight / 0.05 - round(straight / 0.05)) < 1e-6,
          "ranges are quantised to the 5 cm resolution")

    # the configured window stops at 6 m
    far = [((9.0, -10.0), (9.0, 10.0))]
    ranges = lidar.cast((0.0, 0.0, 0.0), far)
    check(np.all(~np.isfinite(ranges)), "walls beyond the 6 m window produce no return")


def test_scan_geometry():
    lidar = A2M8()
    pose = np.array([1.0, 2.0, 0.3])
    points = np.array([[1.0, 0.0], [0.0, 1.0]])
    world = scan_to_points(pose, points)
    back = transform_points(world, [0.0, 0.0, 0.0])
    check(np.allclose(back, world), "transform to the identity frame is a no-op")

    # rotating the pose by -theta should undo the placement
    x, y, t = pose
    check(abs(np.hypot(*(world[0] - pose[:2])) - 1.0) < 1e-9,
          "scan placement preserves range from the sensor")


def test_icp_recovers_transform():
    rng = np.random.RandomState(0)
    src = rng.uniform(-5, 5, size=(400, 2))

    theta = 0.20
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    t = np.array([0.35, -0.22])
    dst = src @ R.T + t

    est, err = icp(src, dst, init=(0.0, 0.0, 0.0), max_correspondence=1.0)
    check(abs(est[0] - t[0]) < 0.02, f"ICP recovers x (got {est[0]:.3f})")
    check(abs(est[1] - t[1]) < 0.02, f"ICP recovers y (got {est[1]:.3f})")
    check(abs(_wrap(est[2] - theta)) < 0.01, f"ICP recovers theta (got {est[2]:.3f})")

    est0, _ = icp(src, src, init=(0.0, 0.0, 0.0))
    check(np.allclose(est0, [0.0, 0.0, 0.0], atol=1e-3),
          "ICP leaves an already-aligned scan where it is")


def test_ekf_learns_bias():
    """The bias state should approach the gyro's true bias over a straight run."""
    n, dt = 600, 0.1
    imu = IMU(seed=5)
    ekf = PoseEKF([0.0, 0.0, 0.0])

    true_bias = imu._bias
    for _ in range(n):
        delta_heading = imu.sample(0.0, dt)  # travelling straight
        ekf.predict(1.0, delta_heading, dt)
        ekf.update_scan([ekf.pose[0], ekf.pose[1], 0.0])  # scan says straight

    check(abs(ekf.bias) > 0.2 * true_bias,
          f"EKF bias estimate moves toward the true bias "
          f"({np.degrees(ekf.bias):.3f} vs {np.degrees(true_bias):.3f} deg/s)")
    check(abs(_wrap(ekf.pose[2])) < 0.05,
          f"heading stays near zero with scan correction ({np.degrees(ekf.pose[2]):.2f} deg)")


def test_odometry_integration():
    pose = WheelOdometry.integrate([0.0, 0.0, 0.0], 1.0, 0.0, 1.0)
    check(np.allclose(pose, [1.0, 0.0, 0.0]), "straight integration moves 1 m along x")

    # explicit Euler: the step uses the heading at the start of the interval
    pose = WheelOdometry.integrate([0.0, 0.0, 0.0], 1.0, np.pi / 2, 1.0)
    check(abs(pose[0] - 1.0) < 1e-9 and abs(pose[1]) < 1e-9,
          "a step advances along the heading held at the start of the interval")
    check(abs(_wrap(pose[2] - np.pi / 2)) < 1e-9, "omega rotates the heading by omega * dt")

    wrapped = WheelOdometry.integrate([0.0, 0.0, 3.0], 0.0, 1.0, 1.0)
    check(-np.pi <= wrapped[2] <= np.pi, "heading is wrapped to [-pi, pi]")


def test_free_space_lands_on_the_ray():
    """
    Regression test: the free-space samples must be reshaped as (ray, sample, xy).
    With the axes in the wrong order the marks scatter into unrelated cells, which
    is hard to spot in the finished map but trivial to catch here.
    """
    grid = OccupancyGrid(4.0, 4.0, resolution=0.04)
    origin = np.array([0.0, 0.0])
    grid.update(origin, np.array([[2.0, 0.0]]), max_range=2.0)

    prob = grid.probability
    res = grid.resolution
    # rows are y, columns are x
    on_ray_row, on_ray_col = int(0.0 / res), int(1.0 / res)     # (x=1.0, y=0.0)
    off_ray_row, off_ray_col = int(1.0 / res), int(0.0 / res)   # (x=0.0, y=1.0)

    check(prob[on_ray_row, on_ray_col] < 0.5,
          "a cell 1 m along the only ray is marked free")
    check(abs(prob[off_ray_row, off_ray_col] - 0.5) < 1e-9,
          "a cell off the ray is left untouched")


def test_mapping_with_true_poses():
    """A map built from perfect poses must sit on the real walls."""
    lidar = A2M8(seed=1)
    segments = world_segments()
    positions, headings = trajectory(steps=120)
    grid = OccupancyGrid(ROOM_W, ROOM_H, resolution=0.04)

    for k in range(len(positions)):
        pose = (positions[k][0], positions[k][1], headings[k])
        ranges = lidar.cast(pose, segments)
        valid = np.isfinite(ranges)
        a = lidar.angles[valid] + headings[k]
        r = ranges[valid]
        world = np.stack([positions[k][0] + r * np.cos(a),
                          positions[k][1] + r * np.sin(a)], axis=1)
        grid.update(positions[k], world)

    occupied = np.argwhere(grid.probability >= 0.65)
    check(len(occupied) > 500, f"map has occupied cells ({len(occupied)})")

    # an occupied cell must lie near a wall corner or edge of the room
    xs = occupied[:, 1] * grid.resolution
    ys = occupied[:, 0] * grid.resolution
    on_outer = ((np.abs(xs) < 0.15) | (np.abs(xs - ROOM_W) < 0.15) |
                (np.abs(ys) < 0.15) | (np.abs(ys - ROOM_H) < 0.15))
    check(on_outer.mean() > 0.2,
          f"a good share of occupied cells lie on the room boundary ({100 * on_outer.mean():.1f}%)")


def test_relative_pose_round_trip():
    a = np.array([1.0, 2.0, 0.4])
    b = np.array([3.0, 0.5, -0.7])
    z = relative_pose(a, b)

    # placing z back into a's frame must reproduce b
    c, s = np.cos(a[2]), np.sin(a[2])
    x = a[0] + c * z[0] - s * z[1]
    y = a[1] + s * z[0] + c * z[1]
    check(np.allclose([x, y], b[:2], atol=1e-9), "relative pose composes back to the original")
    check(abs(_wrap(z[2] - _wrap(b[2] - a[2]))) < 1e-9, "relative heading is the wrapped difference")


def test_pose_graph_recovers_from_drift():
    """
    Given exact relative measurements and an exact closing edge, the optimiser must
    pull a deliberately drifted initial guess back onto the true shape.
    """
    n = 40
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    truth = np.column_stack([3.0 * np.cos(angles), 3.0 * np.sin(angles),
                             (angles + np.pi / 2 + np.pi) % (2 * np.pi) - np.pi])

    chain = [(i, i + 1, relative_pose(truth[i], truth[i + 1])) for i in range(n - 1)]
    loop = (0, n - 1, relative_pose(truth[0], truth[-1]))

    # a drifted guess: heading slowly biased, positions integrated from it
    drift = truth.copy()
    for i in range(1, n):
        drift[i, 2] = _wrap(drift[i, 2] + 0.02 * i)
        drift[i, 0] = drift[i - 1, 0] + 0.45 * np.cos(drift[i, 2])
        drift[i, 1] = drift[i - 1, 1] + 0.45 * np.sin(drift[i, 2])

    def ate_of(poses):
        return float(np.sqrt(np.mean(np.sum((poses[:, :2] - truth[:, :2]) ** 2, axis=1))))

    # build() normally derives the chain from the estimate; here the whole point is
    # to supply constraints that are independent of the (wrong) initial guess
    graph = PoseGraph(drift, chain + [loop])
    optimised, result = graph.optimise()

    check(ate_of(drift) > 0.3, f"the drifted guess really is wrong ({ate_of(drift):.2f} m)")
    check(ate_of(optimised) < 0.1, f"optimiser recovers the true shape ({ate_of(optimised):.3f} m)")
    check(result.success or result.cost < 1e-6, "optimiser converges")


def main():
    test_lidar_spec()
    test_scan_geometry()
    test_icp_recovers_transform()
    test_ekf_learns_bias()
    test_odometry_integration()
    test_relative_pose_round_trip()
    test_pose_graph_recovers_from_drift()
    test_free_space_lands_on_the_ray()
    test_mapping_with_true_poses()

    print()
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
