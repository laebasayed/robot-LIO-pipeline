"""
2D scan matching.

Hector SLAM was the mapper used on Sahayak, and its core is a scan matcher that
aligns the incoming scan against the map already built. This is a smaller,
easier-to-follow version of the same idea: point-to-point ICP against a local
map of recent scans, solved in closed form from the correspondences.

The transform is estimated with the Kabsch method (SVD of the cross-covariance),
which gives the least-squares rigid motion between matched point sets.
"""

import numpy as np
from scipy.spatial import cKDTree


def _best_fit_transform(src, dst):
    """Rigid transform (R, t) minimizing sum |R*src + t - dst|^2."""
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_c = src - src_mean
    dst_c = dst - dst_mean

    H = src_c.T @ dst_c
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = dst_mean - R @ src_mean
    return R, t


def icp(src, dst, init=(0.0, 0.0, 0.0), max_iterations=30,
        tolerance=1e-4, max_correspondence=0.6):
    """
    Align `src` (N,2) onto `dst` (M,2).

    `init` is the initial guess as (x, y, theta), which is where the odometry puts
    the robot. Returns the final (x, y, theta) and the RMS residual.
    """
    if len(src) < 10 or len(dst) < 10:
        return np.asarray(init, dtype=float), np.inf

    tree = cKDTree(dst)
    x, y, theta = init
    prev_error = np.inf

    for _ in range(max_iterations):
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        moved = src @ R.T + np.array([x, y])

        dist, idx = tree.query(moved, k=1)
        keep = dist < max_correspondence
        if keep.sum() < 10:
            break

        R_fit, t_fit = _best_fit_transform(moved[keep], dst[idx[keep]])
        error = float(np.sqrt(np.mean(dist[keep] ** 2)))

        # compose the incremental correction onto the running pose
        x_new = R_fit[0, 0] * x + R_fit[0, 1] * y + t_fit[0]
        y_new = R_fit[1, 0] * x + R_fit[1, 1] * y + t_fit[1]
        theta_new = theta + np.arctan2(R_fit[1, 0], R_fit[0, 0])
        x, y, theta = x_new, y_new, theta_new
        theta = (theta + np.pi) % (2.0 * np.pi) - np.pi

        if abs(prev_error - error) < tolerance:
            prev_error = error
            break
        prev_error = error

    return np.array([x, y, theta]), prev_error


def transform_points(points, pose):
    """Apply a 2D pose (x, y, theta) to an (N,2) array of points."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    R = np.array([[c, -s], [s, c]])
    return points @ R.T + np.array([pose[0], pose[1]])


def scan_to_points(pose, points_in_robot_frame):
    """Place a robot-frame scan into the world frame."""
    return transform_points(points_in_robot_frame, pose)


def relative_pose(prev, curr):
    """Pose of `curr` expressed in the frame of `prev`."""
    c, s = np.cos(prev[2]), np.sin(prev[2])
    R = np.array([[c, -s], [s, c]])
    d = np.array([curr[0] - prev[0], curr[1] - prev[1]])
    local = R.T @ d
    return np.array([local[0], local[1], (curr[2] - prev[2] + np.pi) % (2 * np.pi) - np.pi])
