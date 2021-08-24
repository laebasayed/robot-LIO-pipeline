"""
Pose-graph optimisation for loop closure.

Scan matching keeps the trajectory locally consistent but lets it drift globally, so
when the robot returns to where it started the two ends do not meet. A pose graph
fixes that by treating the trajectory as a chain of relative measurements and solving
for the set of poses that best satisfies all of them at once, including the one
measurement that closes the loop.

That is the difference from simply spreading the closing error along the path: a
linear correction moves poses without regard to the measurements between them and
tears the map apart. The optimisation here keeps every odometry edge as a constraint,
so the correction is distributed in a way the geometry actually supports.

State: N poses of 3 degrees of freedom. Pose 0 is held fixed to remove the gauge
freedom, leaving 3(N-1) unknowns.
"""

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def relative_pose(pose_i, pose_j):
    """Pose of j expressed in the frame of i."""
    dx = pose_j[0] - pose_i[0]
    dy = pose_j[1] - pose_i[1]
    c, s = np.cos(pose_i[2]), np.sin(pose_i[2])
    return np.array([
        c * dx + s * dy,
        -s * dx + c * dy,
        _wrap(pose_j[2] - pose_i[2]),
    ])


def chain_constraints(poses):
    """Relative measurements between consecutive poses, taken from the estimate."""
    return [(i, i + 1, relative_pose(poses[i], poses[i + 1]))
            for i in range(len(poses) - 1)]


class PoseGraph:
    def __init__(self, poses, constraints):
        self.poses = np.asarray(poses, dtype=float)
        self.constraints = constraints
        self.n = len(self.poses)

        self.i_idx = np.array([c[0] for c in constraints])
        self.j_idx = np.array([c[1] for c in constraints])
        self.z = np.array([c[2] for c in constraints], dtype=float)

    def _unpack(self, x):
        poses = self.poses.copy()
        poses[1:] = x.reshape(-1, 3)
        return poses

    def residuals(self, x):
        poses = self._unpack(x)
        pi = poses[self.i_idx]
        pj = poses[self.j_idx]

        dx = pj[:, 0] - pi[:, 0]
        dy = pj[:, 1] - pi[:, 1]
        c, s = np.cos(pi[:, 2]), np.sin(pi[:, 2])

        pred_x = c * dx + s * dy
        pred_y = -s * dx + c * dy
        pred_th = _wrap(pj[:, 2] - pi[:, 2])

        return np.concatenate([
            pred_x - self.z[:, 0],
            pred_y - self.z[:, 1],
            _wrap(pred_th - self.z[:, 2]),
        ])

    def _sparsity(self):
        """Each constraint touches two poses; pose 0 is not a variable."""
        m = len(self.constraints)
        rows = 3 * m
        cols = 3 * (self.n - 1)
        S = lil_matrix((rows, cols), dtype=int)
        for k in range(m):
            i, j = self.i_idx[k], self.j_idx[k]
            for axis in range(3):
                row = axis * m + k
                if i > 0:
                    S[row, 3 * (i - 1):3 * (i - 1) + 3] = 1
                if j > 0:
                    S[row, 3 * (j - 1):3 * (j - 1) + 3] = 1
        return S

    def optimise(self, max_iterations=400):
        x0 = self.poses[1:].reshape(-1)
        result = least_squares(
            self.residuals, x0,
            jac_sparsity=self._sparsity(),
            method="trf",
            max_nfev=max_iterations,
            xtol=1e-10, ftol=1e-10, gtol=1e-10,
        )
        return self._unpack(result.x), result

    def edge_errors(self, poses=None):
        """Residual norm of each constraint at the given poses, before optimisation."""
        poses = self.poses if poses is None else poses
        res = self.residuals(poses[1:].reshape(-1))
        m = len(self.constraints)
        return np.linalg.norm(np.stack([res[:m], res[m:2 * m], res[2 * m:]]), axis=0)


def build(poses, loop_constraint=None):
    """Chain constraints plus an optional (0, N-1, z) loop constraint."""
    constraints = chain_constraints(poses)
    if loop_constraint is not None:
        constraints.append(loop_constraint)
    return PoseGraph(poses, constraints)


def summarise(graph, before, after):
    """Before/after residual norms, useful in logs and tests."""
    e_before = graph.edge_errors(before)
    e_after = graph.edge_errors(after)
    return {
        "chain_before": float(np.mean(e_before[:-1])),
        "chain_after": float(np.mean(e_after[:-1])),
        "loop_before": float(e_before[-1]),
        "loop_after": float(e_after[-1]),
    }
