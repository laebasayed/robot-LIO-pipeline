"""
Occupancy grid mapping.

Standard log-odds update: every cell along a ray is evidence of free space, and the
cell where the ray ends is evidence of an obstacle. Cells start at zero probability
and accumulate evidence, so a cell crossed by many rays settles at a confident value.
"""

import numpy as np


# Hector SLAM's update_factor_occupied / update_factor_free from the
# 2021 launch file were 0.9 and 0.4; these are the equivalent log-odds.
L_OCC = 0.90
L_FREE = -0.40
L_MIN = -2.0
L_MAX = 3.5


class OccupancyGrid:
    def __init__(self, width_m, height_m, resolution=0.04):
        self.resolution = resolution
        self.width = int(np.ceil(width_m / resolution))
        self.height = int(np.ceil(height_m / resolution))
        self.log_odds = np.zeros((self.height, self.width), dtype=np.float32)

    def world_to_grid(self, points):
        cols = np.floor(points[:, 0] / self.resolution).astype(int)
        rows = np.floor(points[:, 1] / self.resolution).astype(int)
        return rows, cols

    def update(self, origin, points, max_range=6.0, samples=None):
        """
        Integrate one scan: `points` are obstacle hits in the world frame.

        `samples` is chosen so the free-space marks are no further apart than one
        grid cell. Sampling more coarsely than the resolution leaves gaps, which
        accumulate into visible streaks and leave cells falsely unknown.
        """
        if len(points) == 0:
            return

        origin = np.asarray(origin, dtype=float)
        vec = points - origin
        dist = np.linalg.norm(vec, axis=1)
        keep = (dist > 1e-3) & (dist <= max_range)
        points, vec, dist = points[keep], vec[keep], dist[keep]
        if len(points) == 0:
            return

        if samples is None:
            samples = max(2, int(round(max_range / self.resolution)) + 1)

        # sample along each ray, excluding the endpoint itself
        frac = np.linspace(0.0, 1.0, samples, endpoint=False)
        rays = origin[None, :, None] + vec[:, :, None] * frac[None, None, :]
        # (rays, samples, xyz) so each row of the reshape is one (x, y) pair
        free_pts = rays.transpose(0, 2, 1).reshape(-1, 2)

        rows, cols = self.world_to_grid(free_pts)
        valid = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        idx = rows[valid] * self.width + cols[valid]

        # A cell already carrying wall evidence is left alone: without loop closure
        # the poses drift, and free-space rays from a drifted pose would otherwise
        # vote a real wall away.
        flat = self.log_odds.reshape(-1)
        uncertain = flat[idx] < 0.5
        np.add.at(flat, idx[uncertain], L_FREE)

        rows, cols = self.world_to_grid(points)
        valid = (rows >= 0) & (rows < self.height) & (cols >= 0) & (cols < self.width)
        idx = rows[valid] * self.width + cols[valid]
        np.add.at(self.log_odds.reshape(-1), idx, L_OCC)

        np.clip(self.log_odds, L_MIN, L_MAX, out=self.log_odds)

    @property
    def probability(self):
        """Occupancy probability in [0, 1]."""
        return 1.0 - 1.0 / (1.0 + np.exp(self.log_odds))

    def occupied(self, threshold=0.65):
        return self.probability >= threshold

    def known(self, threshold=0.6):
        """Cells with enough evidence either way."""
        return np.abs(self.log_odds) >= threshold
