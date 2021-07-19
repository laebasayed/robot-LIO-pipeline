"""
RPLIDAR A2M8 model, configured as the 2021 Sahayak simulation had it.

The hardware is the Slamtec RPLIDAR A2M8. Its datasheet offers 0.15-12 m, up to
8000 samples/s and 5-15 Hz scanning, but the Gazebo model in IvLabs/Sahayak-v3
(January 2021) configures the sensor as:

    <samples>360</samples>          -> 1.0 degree resolution
    <min_angle>-3.14</min_angle>
    <max_angle>3.14</max_angle>     -> full 360 degrees
    <range><min>0.2</min><max>6</max></range>
    <resolution>0.05</resolution>   -> 5 cm range quantisation
    <noise>gaussian, stddev 0.01</noise>
    <update_rate>5.5</update_rate>  -> one revolution every 182 ms

Those are the numbers this model uses, because they are the ones the mapping
actually ran on. The datasheet figures are kept as named constants so the
difference is explicit rather than hidden.
"""

import numpy as np


# --- configuration actually used by the 2021 Sahayak simulation -------------
N_RAYS = 360
FOV = 2.0 * np.pi
ANGLE_MIN = 0.2
ANGLE_MAX = 6.0
RANGE_RESOLUTION = 0.05
RANGE_NOISE = 0.01
SCAN_RATE_HZ = 5.5
SCAN_PERIOD = 1.0 / SCAN_RATE_HZ

# --- datasheet maxima, for reference ---------------------------------------
DATASHEET_MAX_RANGE = 12.0
DATASHEET_MAX_RATE_HZ = 15.0


class A2M8:
    """Simulated RPLIDAR A2M8 mounted at the robot origin."""

    def __init__(self, n_rays=N_RAYS, angle_min=ANGLE_MIN, angle_max=ANGLE_MAX,
                 range_resolution=RANGE_RESOLUTION, range_noise=RANGE_NOISE,
                 dropout=0.02, seed=2021):
        self.n_rays = n_rays
        self.angle_min = angle_min
        self.angle_max = angle_max
        self.range_resolution = range_resolution
        self.range_noise = range_noise
        self.dropout = dropout
        self.scan_period = SCAN_PERIOD
        self.angles = np.linspace(0.0, FOV, n_rays, endpoint=False)
        self.rng = np.random.RandomState(seed)

    @property
    def angular_resolution_deg(self):
        return 360.0 / self.n_rays

    def cast(self, pose, segments):
        """
        Cast one revolution from `pose`, returning ranges in metres.

        Rays that hit nothing, or hit beyond the configured 6 m maximum, come
        back as inf, which is what the Gazebo ray sensor reports.
        """
        x0, y0, theta = pose
        world_angles = self.angles + theta
        dirs = np.stack([np.cos(world_angles), np.sin(world_angles)], axis=1)

        best = np.full(self.n_rays, np.inf)

        for (ax, ay), (bx, by) in segments:
            sx, sy = bx - ax, by - ay
            denom = dirs[:, 0] * sy - dirs[:, 1] * sx
            with np.errstate(divide="ignore", invalid="ignore"):
                qx, qy = ax - x0, ay - y0
                t = (qx * sy - qy * sx) / denom
                u = (qx * dirs[:, 1] - qy * dirs[:, 0]) / denom
            hit = np.isfinite(t) & (t > 0) & (u >= 0.0) & (u <= 1.0)
            best = np.where(hit & (t < best), t, best)

        ranges = best

        # the sensor's configured window
        ranges[ranges < self.angle_min] = np.inf
        ranges[ranges > self.angle_max] = np.inf

        measured = np.isfinite(ranges)
        ranges[measured] += self.rng.normal(0.0, self.range_noise, measured.sum())

        # the ray sensor reports on a 5 cm grid
        if self.range_resolution:
            ranges[measured] = (np.round(ranges[measured] / self.range_resolution)
                                * self.range_resolution)

        # a small share of returns drop out, as a real scanner does on dark surfaces
        if self.dropout:
            drop = self.rng.rand(self.n_rays) < self.dropout
            ranges[drop & measured] = np.inf

        return ranges

    def to_points(self, pose, ranges):
        """Convert a scan to Cartesian points in the world frame."""
        x0, y0, theta = pose
        valid = np.isfinite(ranges)
        a = self.angles[valid] + theta
        r = ranges[valid]
        return np.stack([x0 + r * np.cos(a), y0 + r * np.sin(a)], axis=1)


if __name__ == "__main__":
    from .world import world_segments, trajectory

    lidar = A2M8()
    pos, head = trajectory()
    ranges = lidar.cast((pos[0][0], pos[0][1], head[0]), world_segments())
    finite = np.isfinite(ranges)
    print(f"{lidar.n_rays} rays, {finite.sum()} returns")
    print(f"angular resolution {lidar.angular_resolution_deg:.2f} deg")
    print(f"range window {lidar.angle_min}-{lidar.angle_max} m, "
          f"quantised to {lidar.range_resolution} m")
    print(f"scan rate {SCAN_RATE_HZ} Hz ({lidar.scan_period*1000:.0f} ms per revolution)")
    print(f"observed range min {ranges[finite].min():.2f}, max {ranges[finite].max():.2f}")
