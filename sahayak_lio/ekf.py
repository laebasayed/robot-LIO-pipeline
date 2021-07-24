"""
Extended Kalman Filter for 2D pose with gyro bias estimation.

State is [x, y, theta, b], where b is the gyro's yaw-rate bias in rad/s.

The split of work matters. The gyro is excellent over a single 100 ms step but has
a bias that makes it useless over a minute; the wheels are unbiased over short
distances but slip and have a scale error. So the filter predicts heading from the
gyro (minus the estimated bias) and translation from the wheels, and then corrects
everything with the scan-matching pose.

Putting the gyro in the measurement step instead of the prediction step double
counts it: the filter ends up chasing the biased gyro and drifts faster than plain
wheel odometry. Keeping it in the prediction, with the bias as a state the scan
matching can correct, is what makes the bias observable.

Measurements:
  * the scan-matching pose, which observes x, y and theta.
"""

import numpy as np


def _wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


class PoseEKF:
    IDX_BIAS = 3

    def __init__(self, initial_pose, sigma_v=0.05, sigma_w=0.04,
                 sigma_scan=0.05, sigma_bias_walk=5e-6):
        self.x = np.array([initial_pose[0], initial_pose[1], initial_pose[2], 0.0])
        self.P = np.diag([1e-4, 1e-4, 1e-4, 1e-3])

        self.Q = np.diag([sigma_v ** 2, sigma_v ** 2, sigma_w ** 2, sigma_bias_walk ** 2])
        self.R_scan = np.diag([sigma_scan ** 2, sigma_scan ** 2, (2.0 * sigma_scan) ** 2])

        self._last_predict_jacobian = None

    def predict(self, v, delta_heading, dt):
        """
        Predict with wheel speed and the gyro heading increment.

        `delta_heading` is what the gyro measured over this step, already
        integrated; the estimated bias is subtracted from it.
        """
        x, y, theta, b = self.x
        d_theta = delta_heading - b * dt
        theta_new = _wrap(theta + d_theta)

        self.x[0] = x + v * np.cos(theta_new) * dt
        self.x[1] = y + v * np.sin(theta_new) * dt
        self.x[2] = theta_new

        F = np.eye(4)
        F[0, 2] = -v * np.sin(theta_new) * dt
        F[1, 2] = v * np.cos(theta_new) * dt
        F[2, 3] = -dt
        self.P = F @ self.P @ F.T + self.Q

    def update_scan(self, pose_measurement):
        """Correct x, y and theta using the scan-matching pose."""
        H = np.zeros((3, 4))
        H[0, 0] = H[1, 1] = H[2, 2] = 1.0

        innovation = np.asarray(pose_measurement) - self.x[:3]
        innovation[2] = _wrap(innovation[2])

        S = H @ self.P @ H.T + self.R_scan
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + (K @ innovation)
        self.x[2] = _wrap(self.x[2])
        self.P = (np.eye(4) - K @ H) @ self.P
        return innovation

    @property
    def pose(self):
        return self.x[:3].copy()

    @property
    def bias(self):
        return float(self.x[3])
