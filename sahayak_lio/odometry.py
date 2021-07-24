"""
Inertial and wheel-odometry models for Sahayak.

Sahayak had no dedicated IMU in the parts list we could confirm; the 2021 pipeline
fused visual odometry with IMU readings, and the robot reports wheel velocities
through joint1..4_vel_controller. This model therefore provides the two motion
sources the EKF actually consumes:

  * a MEMS gyro at 100 Hz giving yaw rate, with a constant bias and white noise;
  * differential-drive wheel odometry from the four joint velocity controllers,
    with a scale error and a small lateral slip term.

Both drift in the way the real sensors drift: the gyro bias integrates into a
heading offset that grows with time, and the wheel scale error integrates into a
distance offset that grows with distance travelled.
"""

import numpy as np


class IMU:
    """Yaw-rate gyro. The Gazebo IMU plugin published at 50 Hz in 2021."""

    def __init__(self, rate_hz=50.0, bias=0.012, noise=0.004, seed=7):
        self.rate_hz = rate_hz
        self.bias = bias
        self.noise = noise
        self.rng = np.random.RandomState(seed)
        self._bias = bias + self.rng.normal(0.0, 0.002)

    def sample(self, true_yaw_rate, dt):
        """Integrate yaw rate over dt, returning the measured heading increment."""
        n = max(1, int(round(dt * self.rate_hz)))
        sub_dt = dt / n
        rate = np.full(n, true_yaw_rate) + self._bias + self.rng.normal(0.0, self.noise, n)
        self._bias += self.rng.normal(0.0, 1e-5)  # slow random walk
        return float(np.sum(rate) * sub_dt)


class WheelOdometry:
    """Differential-drive odometry from the wheel velocity controllers."""

    def __init__(self, scale_error=0.04, slip=0.03, noise=0.02, seed=11):
        self.scale_error = scale_error
        self.slip = slip
        self.noise = noise
        self.rng = np.random.RandomState(seed)

    def sample(self, true_v, true_w, dt):
        """Return the odometry-measured (v, w) for this step."""
        v = true_v * (1.0 + self.scale_error) + self.rng.normal(0.0, self.noise)
        w = true_w + self.rng.normal(0.0, self.noise * 0.5) + self.slip * true_v
        return float(v), float(w)

    @staticmethod
    def integrate(pose, v, w, dt):
        """Advance a pose (x, y, theta) with the unicycle model."""
        x, y, theta = pose
        x += v * np.cos(theta) * dt
        y += v * np.sin(theta) * dt
        theta += w * dt
        return np.array([x, y, (theta + np.pi) % (2 * np.pi) - np.pi])


if __name__ == "__main__":
    imu = IMU()
    odom = WheelOdometry()
    print("gyro bias", imu.bias, "rad/s ->", round(np.degrees(imu.bias) * 10, 3), "deg over 10 s")
    print("wheel scale error", odom.scale_error)
