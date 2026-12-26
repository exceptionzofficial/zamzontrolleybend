"""BLE iBeacon RSSI path-loss ranging & weighted trilateration for indoor store map."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple


@dataclass
class BeaconReading:
    x: float
    y: float
    rssi_dbm: float
    tx_power_dbm: float = -59.0
    path_loss_n: float = 2.2


def rssi_to_distance_m(rssi_dbm: float, tx_power_dbm: float = -59.0, path_loss_n: float = 2.2) -> float:
    """Log-distance path loss model: d = 10 ^ ((tx_power - rssi) / (10 * n))."""
    n = max(1.2, min(path_loss_n, 4.5))
    exponent = (tx_power_dbm - rssi_dbm) / (10.0 * n)
    dist = math.pow(10.0, exponent)
    return max(0.15, min(dist, 30.0))


def distance_to_rssi_dbm(distance_m: float, tx_power_dbm: float = -59.0, path_loss_n: float = 2.2) -> float:
    d = max(0.15, distance_m)
    return tx_power_dbm - 10.0 * path_loss_n * math.log10(d)


def estimate_position(
    readings: Sequence[BeaconReading],
    store_width_m: float = 12.0,
    store_height_m: float = 8.0,
    prev_pos: Optional[Tuple[float, float]] = None,
    ema_alpha: float = 0.45,
) -> Optional[Tuple[float, float]]:
    """Estimate trolley (x, y) using inverse-square-distance weighted centroid
    refined by 12 iterations of damped Gauss-Newton least squares when >= 3 beacons exist.
    """
    if not readings:
        return prev_pos

    anchors = [
        (r.x, r.y, rssi_to_distance_m(r.rssi_dbm, r.tx_power_dbm, r.path_loss_n))
        for r in readings
    ]

    # Initial weighted centroid (robust even with 1 or 2 beacons)
    total_w = 0.0
    wx = 0.0
    wy = 0.0
    for ax, ay, d in anchors:
        w = 1.0 / (d * d + 0.15)
        wx += ax * w
        wy += ay * w
        total_w += w
    x = wx / total_w
    y = wy / total_w

    # Gauss-Newton refinement when 3+ beacons provide geometry
    if len(anchors) >= 3:
        for _ in range(15):
            j11 = j12 = j22 = 0.0
            b1 = b2 = 0.0
            for ax, ay, d in anchors:
                dx = x - ax
                dy = y - ay
                est_d = math.hypot(dx, dy) + 1e-6
                err = est_d - d
                # Weight nearer beacons more strongly (lower multipath variance)
                w = 1.0 / (d + 0.5)
                jx = dx / est_d
                jy = dy / est_d
                j11 += w * jx * jx
                j12 += w * jx * jy
                j22 += w * jy * jy
                b1 += w * jx * err
                b2 += w * jy * err
            # Levenberg-Marquardt damping
            lam = 0.05
            j11 += lam
            j22 += lam
            det = j11 * j22 - j12 * j12
            if abs(det) < 1e-9:
                break
            step_x = (j22 * b1 - j12 * b2) / det
            step_y = (-j12 * b1 + j11 * b2) / det
            x -= max(-0.8, min(0.8, step_x))
            y -= max(-0.8, min(0.8, step_y))
            if abs(step_x) < 1e-3 and abs(step_y) < 1e-3:
                break

    # Clamp inside store bounds
    x = max(0.3, min(store_width_m - 0.3, x))
    y = max(0.3, min(store_height_m - 0.3, y))

    if prev_pos is not None:
        alpha = max(0.1, min(1.0, ema_alpha))
        x = alpha * x + (1.0 - alpha) * prev_pos[0]
        y = alpha * y + (1.0 - alpha) * prev_pos[1]

    return (round(x, 2), round(y, 2))
