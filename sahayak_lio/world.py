"""
2D world model for the Sahayak simulation.

The environment is a hospital-corridor layout comparable to the Gazebo world used
for Sahayak: an outer room, an inner service block, and a few pillars. Walls are
line segments, which makes ray casting exact and cheap.

The reference trajectory is a rounded rectangle that loops around the inner block,
so the run ends where it began and loop closure matters.
"""

import numpy as np


# Room and obstacles, in metres. Each wall is ((x1, y1), (x2, y2)).
ROOM_W = 14.0
ROOM_H = 10.0

INNER_BLOCK = ((5.0, 3.0), (9.0, 7.0))

PILLARS = [
    ((2.0, 2.0), (2.4, 2.4)),
    ((11.6, 7.6), (12.0, 8.0)),
    ((2.0, 7.6), (2.4, 8.0)),
    ((11.6, 2.0), (12.0, 2.4)),
]


def _rect(x0, y0, x1, y1):
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    return [(corners[i], corners[(i + 1) % 4]) for i in range(4)]


def world_segments():
    """All wall segments of the environment."""
    segs = []
    segs += _rect(0.0, 0.0, ROOM_W, ROOM_H)
    segs += _rect(*INNER_BLOCK[0], *INNER_BLOCK[1])
    for (p0, p1) in PILLARS:
        segs += _rect(p0[0], p0[1], p1[0], p1[1])
    return segs


def trajectory(steps=420, speed=0.55, half_a=4.6, half_b=3.2, exponent=4.0):
    """
    Reference path: a superellipse (rounded rectangle) around the inner block.

    Returns positions (N, 2) and headings (N,) sampled at uniform arc length, so
    the robot moves at a roughly constant speed.
    """
    t = np.linspace(0.0, 2.0 * np.pi, 4000, endpoint=False)
    cx, cy = ROOM_W / 2.0, ROOM_H / 2.0

    def curve(tt):
        c, s = np.cos(tt), np.sin(tt)
        x = cx + half_a * np.sign(c) * np.abs(c) ** (2.0 / exponent)
        y = cy + half_b * np.sign(s) * np.abs(s) ** (2.0 / exponent)
        return x, y

    x, y = curve(t)
    # arc-length parameterisation so speed is uniform
    ds = np.hypot(np.diff(x, append=x[0]), np.diff(y, append=y[0]))
    cum = np.concatenate([[0.0], np.cumsum(ds)[:-1]])
    total = cum[-1] + ds[-1]

    # close the loop explicitly, otherwise interp clamps the final samples onto
    # the last curve point and the path stops closing cleanly
    cum = np.append(cum, total)
    x = np.append(x, x[0])
    y = np.append(y, y[0])

    # one full loop is travelled over `steps` samples
    targets = np.linspace(0.0, total, steps, endpoint=False)
    px = np.interp(targets, cum, x)
    py = np.interp(targets, cum, y)
    positions = np.stack([px, py], axis=1)

    # heading from the path tangent
    nxt = np.roll(positions, -1, axis=0)
    delta = nxt - positions
    headings = np.arctan2(delta[:, 1], delta[:, 0])
    return positions, headings


def yaw_rate(headings, dt):
    """Angular velocity implied by a sequence of headings, wrapped to [-pi, pi]."""
    d = np.diff(headings, append=headings[0])
    d = (d + np.pi) % (2.0 * np.pi) - np.pi
    return d / dt


if __name__ == "__main__":
    segs = world_segments()
    pos, head = trajectory()
    print(f"{len(segs)} wall segments, {len(pos)} trajectory samples")
    print("start", pos[0].round(2), "end", pos[-1].round(2))
    print("path length", np.sum(np.linalg.norm(np.diff(pos, axis=0), axis=1)).round(2), "m")
