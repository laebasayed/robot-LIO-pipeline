"""
The LiDAR-inertial odometry pipeline.

One step of the loop, in the order the 2021 Sahayak pipeline ran it:

  1. the wheels report (v, w) and the gyro reports a heading increment;
  2. the EKF predicts the pose from the wheel velocities;
  3. the gyro increment corrects the heading;
  4. the A2M8 scan is matched against a local map of recent scans, which corrects
     x, y and theta together;
  5. the corrected pose and scan are used to update the occupancy grid.

Wheel dead reckoning is run in parallel and kept, so the fused track can be compared
against the pure odometry baseline it is meant to improve on.
"""

import numpy as np

from .ekf import PoseEKF
from .lidar_a2m8 import A2M8, SCAN_PERIOD
from .mapping import OccupancyGrid
from .pose_graph import build as build_graph, relative_pose
from .odometry import IMU, WheelOdometry
from .scan_match import icp, scan_to_points
from .world import ROOM_W, ROOM_H, world_segments, trajectory


class Pipeline:
    def __init__(self, steps=274, dt=SCAN_PERIOD, seed=2021):
        self.dt = dt
        self.steps = steps
        self.lidar = A2M8(seed=seed)
        self.imu = IMU(seed=seed + 1)
        self.odom = WheelOdometry(seed=seed + 2)
        self.segments = world_segments()
        self.grid = OccupancyGrid(ROOM_W, ROOM_H, resolution=0.04)

        self.local_map = None
        self.map_window = 6
        self.last_bias = 0.0
        self.scans = []
        self.first_map = None

    def run(self):
        positions, headings = trajectory(steps=self.steps)
        n = len(positions)
        true_poses = np.column_stack([positions, headings])

        # Per-step motion, aligned so index k describes the move from k-1 to k.
        # Getting this offset wrong silently biases every integration by one step.
        speeds = np.zeros(n)
        yaw_rates = np.zeros(n)
        speeds[1:] = np.linalg.norm(np.diff(positions, axis=0), axis=1) / self.dt
        yaw_rates[1:] = ((np.diff(headings) + np.pi) % (2.0 * np.pi) - np.pi) / self.dt
        ekf = PoseEKF(true_poses[0])

        fused = np.zeros((self.steps, 3))
        dead_reckoned = np.zeros((self.steps, 3))
        dead_reckoned[0] = true_poses[0]
        fused[0] = true_poses[0]

        scan_errors = []

        for k in range(1, self.steps):
            true_pose = true_poses[k]

            # --- sensors -------------------------------------------------------
            v_meas, w_meas = self.odom.sample(speeds[k], yaw_rates[k], self.dt)
            delta_heading = self.imu.sample(yaw_rates[k], self.dt)
            ranges = self.lidar.cast(true_pose, self.segments)
            points_robot = self._to_robot_frame(ranges)

            # --- open-loop baseline -------------------------------------------
            dead_reckoned[k] = WheelOdometry.integrate(dead_reckoned[k - 1],
                                                       v_meas, w_meas, self.dt)

            # --- EKF: predict, then fuse the gyro -----------------------------
            ekf.predict(v_meas, delta_heading, self.dt)

            # --- scan matching against the local map --------------------------
            predicted = ekf.pose
            if self.local_map is not None and len(self.local_map) >= 30:
                matched, err = icp(points_robot, self.local_map,
                                   init=(predicted[0], predicted[1], predicted[2]))
                scan_errors.append(err)
                if np.isfinite(err) and err < 0.5:
                    ekf.update_scan(matched)

            fused[k] = ekf.pose

            self.scans.append(points_robot)
            if k == 12 and self.local_map is not None:
                # keep an early snapshot to close the loop against
                self.first_map = self.local_map.copy()

            # --- mapping -------------------------------------------------------
            pose = fused[k]
            scan_world = scan_to_points(pose, points_robot)
            self.grid.update(pose[:2], scan_world, max_range=self.lidar.angle_max)
            self._append_local_map(scan_world)

        self.last_bias = ekf.bias

        return {
            "true": true_poses,
            "fused": fused,
            "odometry": dead_reckoned,
            "scan_errors": np.array(scan_errors),
        }

    def _to_robot_frame(self, ranges):
        """Sensor-frame polar returns to Cartesian points in the robot frame."""
        valid = np.isfinite(ranges)
        a = self.lidar.angles[valid]
        r = ranges[valid]
        return np.stack([r * np.cos(a), r * np.sin(a)], axis=1)

    def _append_local_map(self, scan_world):
        if self.local_map is None:
            self.local_map = scan_world.copy()
        else:
            self.local_map = np.vstack([self.local_map, scan_world])
        if len(self.local_map) > self.map_window * 4000:
            self.local_map = self.local_map[-self.map_window * 4000:]


    def close_loop(self, fused, max_gap=1.5):
        """
        Detect the revisit and optimise the pose graph.

        The final scan is matched against the map built at the start of the run.
        If that succeeds, the resulting pose is turned into a relative measurement
        from pose 0 and added as the closing edge.
        """
        if self.first_map is None or len(self.scans) < 20:
            return fused, None

        start = fused[0]
        last_points = self.scans[-1]
        matched, error = icp(last_points, self.first_map,
                             init=(start[0], start[1], start[2]),
                             max_correspondence=1.0)

        gap = float(np.hypot(fused[-1, 0] - start[0], fused[-1, 1] - start[1]))
        if gap > max_gap or not np.isfinite(error) or error > 0.4:
            return fused, None

        z = relative_pose(start, matched)
        graph = build_graph(fused, loop_constraint=(0, len(fused) - 1, z))
        optimised, result = graph.optimise()
        info = {"gap_m": gap, "loop_error": float(error),
                "success": bool(result.success), "cost": float(result.cost)}
        return optimised, info

    def rebuild_map(self, poses):
        """Re-integrate every stored scan at the given poses into a fresh grid."""
        from .mapping import L_FREE, L_OCC  # noqa: F401

        grid = OccupancyGrid(ROOM_W, ROOM_H, resolution=self.grid.resolution)
        for pose, points_robot in zip(poses, self.scans):
            world = scan_to_points(pose, points_robot)
            grid.update(pose[:2], world, max_range=self.lidar.angle_max)
        return grid


def pose_errors(estimated, truth):
    """Per-step Euclidean position error and heading error."""
    pos_err = np.linalg.norm(estimated[:, :2] - truth[:, :2], axis=1)
    head_err = np.abs((estimated[:, 2] - truth[:, 2] + np.pi) % (2 * np.pi) - np.pi)
    return pos_err, head_err


def ate(estimated, truth):
    """Absolute trajectory error: RMSE of the position error."""
    pos_err, _ = pose_errors(estimated, truth)
    return float(np.sqrt(np.mean(pos_err ** 2)))


if __name__ == "__main__":
    p = Pipeline(steps=60)
    out = p.run()
    print("ATE fused   ", round(ate(out["fused"], out["true"]), 4), "m")
    print("ATE odometry", round(ate(out["odometry"], out["true"]), 4), "m")
