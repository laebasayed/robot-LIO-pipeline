"""
Run the full Sahayak LiDAR-inertial odometry pipeline and write the figures used in
the README, plus the numbers quoted there.

    python3 run_demo.py

Outputs land in media/:
    map.png       occupancy grid with the estimated and true trajectories
    error.png     position and heading error over time
    metrics.txt   the numbers, so they can be checked against the figures
"""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sahayak_lio.lidar_a2m8 import SCAN_PERIOD, SCAN_RATE_HZ  # noqa: E402
from sahayak_lio.pipeline import Pipeline, ate, pose_errors  # noqa: E402
from sahayak_lio.world import ROOM_W, ROOM_H, world_segments  # noqa: E402


HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")
STEPS = 274


def wall_points(spacing=0.02):
    """Dense samples along every wall, used to score the map."""
    pts = []
    for (ax, ay), (bx, by) in world_segments():
        n = max(2, int(np.hypot(bx - ax, by - ay) / spacing))
        t = np.linspace(0.0, 1.0, n)
        pts.append(np.stack([ax + t * (bx - ax), ay + t * (by - ay)], axis=1))
    return np.vstack(pts)


def map_accuracy(grid, walls, threshold=0.65):
    """Distance from every occupied cell to the nearest real wall."""
    occupied = np.argwhere(grid.probability >= threshold)
    if len(occupied) == 0:
        return np.inf, np.inf
    xs = occupied[:, 1] * grid.resolution
    ys = occupied[:, 0] * grid.resolution
    tree = cKDTree(walls)
    dist, _ = tree.query(np.stack([xs, ys], axis=1), k=1)
    return float(np.mean(dist)), float(np.percentile(dist, 90))


def plot_map(grid, poses, truth, path):
    fig, ax = plt.subplots(figsize=(8.4, 6.2))
    extent = [0.0, grid.width * grid.resolution, 0.0, grid.height * grid.resolution]
    ax.imshow(grid.probability, origin="lower", extent=extent,
              cmap="Greys", vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.plot(truth[:, 0], truth[:, 1], "--", color="#2b6cb0", lw=1.4, label="ground truth")
    ax.plot(poses[:, 0], poses[:, 1], "-", color="#c53030", lw=1.6, label="LIO estimate")
    ax.scatter([truth[0, 0]], [truth[0, 1]], marker="o", s=60, color="#2f855a",
               zorder=5, label="start")
    ax.set_xlim(0, ROOM_W)
    ax.set_ylim(0, ROOM_H)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Occupancy map built from A2M8 scans, 27 m loop")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_error(fused, odom, truth, path, closed=None):
    pe_f, he_f = pose_errors(fused, truth)
    pe_o, he_o = pose_errors(odom, truth)
    pe_c, he_c = pose_errors(closed, truth) if closed is not None else (None, None)
    t = np.arange(len(pe_f)) * SCAN_PERIOD

    fig, axes = plt.subplots(2, 1, figsize=(8.4, 6.0), sharex=True)
    axes[0].plot(t, pe_o, color="#b7791f", lw=1.2, label="wheel odometry")
    axes[0].plot(t, pe_f, color="#c53030", lw=1.6, label="LiDAR-inertial (EKF)")
    if pe_c is not None:
        axes[0].plot(t, pe_c, color="#2f855a", lw=1.6, label="after loop closure")
    axes[0].set_ylabel("position error (m)")
    axes[0].set_title("Position drift over the loop")
    axes[0].legend(fontsize=9)
    axes[0].grid(alpha=0.25)

    axes[1].plot(t, np.degrees(he_o), color="#b7791f", lw=1.2, label="wheel odometry")
    axes[1].plot(t, np.degrees(he_f), color="#c53030", lw=1.6, label="LiDAR-inertial (EKF)")
    if he_c is not None:
        axes[1].plot(t, np.degrees(he_c), color="#2f855a", lw=1.6, label="after loop closure")
    axes[1].set_ylabel("heading error (deg)")
    axes[1].set_xlabel("time (s)")
    axes[1].set_title("Heading error")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    os.makedirs(MEDIA, exist_ok=True)

    pipeline = Pipeline(steps=STEPS)
    out = pipeline.run()
    fused, odom, truth = out["fused"], out["odometry"], out["true"]

    closed, loop_info = pipeline.close_loop(fused)
    grid = pipeline.rebuild_map(closed) if loop_info else pipeline.grid

    pe_f, he_f = pose_errors(fused, truth)
    pe_o, he_o = pose_errors(odom, truth)
    pe_c, he_c = pose_errors(closed, truth)

    walls = wall_points()
    map_mean, map_p90 = map_accuracy(grid, walls)

    lines = []
    import matplotlib
    import scipy

    lines.append("Sahayak LiDAR-inertial odometry - run summary")
    lines.append("")
    lines.append(f"python {sys.version.split()[0]}   numpy {np.__version__}   "
                 f"matplotlib {matplotlib.__version__}   scipy {scipy.__version__}")
    lines.append("")
    lines.append(f"steps                       {STEPS}  ({STEPS * SCAN_PERIOD:.1f} s at {SCAN_RATE_HZ} Hz)")
    lines.append(f"loop length                 {np.sum(np.linalg.norm(np.diff(truth[:, :2], axis=0), axis=1)):.2f} m")
    lines.append(f"lidar                       RPLIDAR A2M8, {pipeline.lidar.n_rays} rays, "
                 f"{pipeline.lidar.angular_resolution_deg:.2f} deg, "
                 f"{pipeline.lidar.angle_min}-{pipeline.lidar.angle_max} m, "
                 f"{SCAN_RATE_HZ} Hz")
    lines.append("")
    lines.append(f"ATE (RMSE) fused            {ate(fused, truth):.4f} m")
    lines.append(f"ATE (RMSE) wheel odometry   {ate(odom, truth):.4f} m")
    lines.append(f"final position error fused  {pe_f[-1]:.4f} m")
    lines.append(f"final position error odom   {pe_o[-1]:.4f} m")
    lines.append(f"max position error fused    {pe_f.max():.4f} m")
    lines.append(f"max position error odom     {pe_o.max():.4f} m")
    lines.append("")
    lines.append(f"heading RMSE fused          {np.degrees(np.sqrt(np.mean(he_f ** 2))):.2f} deg")
    lines.append(f"heading RMSE odometry       {np.degrees(np.sqrt(np.mean(he_o ** 2))):.2f} deg")
    lines.append("")
    lines.append(f"gyro bias, true             {np.degrees(pipeline.imu._bias):.3f} deg/s")
    lines.append(f"gyro bias, estimated        {np.degrees(pipeline.last_bias):.3f} deg/s")
    lines.append(f"scan-match residual (mean)  {np.nanmean(out['scan_errors']):.4f} m")
    lines.append("")
    if loop_info:
        lines.append(f"loop closure gap            {loop_info['gap_m']:.3f} m")
        lines.append(f"loop edge residual before   {loop_info['loop_error']:.4f} m")
        lines.append(f"ATE (RMSE) after loop closure {ate(closed, truth):.4f} m")
        lines.append(f"final position error, closed {pe_c[-1]:.4f} m")
        lines.append(f"max position error, closed    {pe_c.max():.4f} m")
        lines.append(f"heading RMSE, closed         {np.degrees(np.sqrt(np.mean(he_c ** 2))):.2f} deg")
        lines.append("")
    lines.append(f"map occupied cells          {int(grid.occupied().sum())}")
    lines.append(f"map known cells             {int(grid.known().sum())}")
    lines.append(f"occupied cell -> wall, mean {map_mean:.4f} m")
    lines.append(f"occupied cell -> wall, p90  {map_p90:.4f} m")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(MEDIA, "metrics.txt"), "w") as handle:
        handle.write(text + "\n")

    plot_map(grid, closed, truth, os.path.join(MEDIA, "map.png"))
    plot_error(fused, odom, truth, os.path.join(MEDIA, "error.png"),
               closed=closed if loop_info else None)
    print("\nfigures written to", MEDIA)


if __name__ == "__main__":
    main()
