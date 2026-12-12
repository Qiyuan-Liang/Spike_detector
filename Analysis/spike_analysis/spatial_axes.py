"""Fixed image-plane axes for pairwise anatomical separation."""

from __future__ import annotations

from typing import Any

import numpy as np


def pair_axis_separations(
    xy_i: Any,
    xy_j: Any,
    mediolateral_angle_deg: float = 45.0,
    parasagittal_angle_deg: float = 135.0,
) -> tuple[float, float]:
    """Absolute pair separation projected onto fixed XY axes (µm).

    Angles are counterclockwise from image +X. Project the signed XY
    displacement before taking its magnitude; projecting |dx| and |dy|
    gives the wrong answer for diagonal pairs.
    """
    first = np.asarray(xy_i, dtype=float).reshape(-1)
    second = np.asarray(xy_j, dtype=float).reshape(-1)
    if (
        first.size < 2 or second.size < 2
        or not np.all(np.isfinite(first[:2]))
        or not np.all(np.isfinite(second[:2]))
    ):
        raise ValueError("both ROIs require finite X and Y coordinates")
    displacement = first[:2] - second[:2]
    outputs = []
    for degrees in (mediolateral_angle_deg, parasagittal_angle_deg):
        radians = np.deg2rad(float(degrees))
        axis = np.array([np.cos(radians), np.sin(radians)])
        outputs.append(float(abs(np.dot(displacement, axis))))
    return outputs[0], outputs[1]
