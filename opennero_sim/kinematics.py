"""OpenNero kinematics constants and SE(3)/SO(3) helpers."""
from __future__ import annotations

import math

import numpy as np

# Joint limits from dual_nero_isaac.urdf / dual_nero.urdf (rad)
URDF_JOINT_LIMITS_RAD: list[tuple[float, float]] = [
    (-2.70526, 2.70526),      # J1
    (-1.74, 1.74),            # J2
    (-2.75, 2.75),            # J3
    (-1.01, 2.14),            # J4
    (-2.75, 2.75),            # J5
    (-0.73, 0.95),            # J6
    (-1.5707963, 1.5707963),  # J7
]

# Natural vertical-hang ready poses with J4=+12 deg (0.21 rad) to avoid straight-arm singularity
DEFAULT_READY_Q_RAD: dict[str, list[float]] = {
    "left": [0.0, 1.52, -1.57, 0.21, 0.0, 0.0, 0.0],
    "right": [0.0, 1.52, 1.57, 0.21, 0.0, 0.0, 0.0],
}


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert extrinsic XYZ (intrinsic ZYX) Euler angles (rad) to a 3x3 rotation matrix."""
    cr, sr = math.cos(float(roll)), math.sin(float(roll))
    cp, sp = math.cos(float(pitch)), math.sin(float(pitch))
    cy, sy = math.cos(float(yaw)), math.sin(float(yaw))
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )
