"""Hop-search probes needed to find the hole on peg_in_hole_hard, by spiral pitch. Geometry only, no simulation.

Assumes the peg drops in only when the probe point is within `det` of the hole centre (4.5 mm corner-to-wall clearance,
custom_envs.py) and a hole-position error of 15 mm sigma per axis (tasks.py, peg_in_hole_hard).
Usage: python spiral_coverage.py
"""
import math

import numpy as np


def spiral(pitch: float, rmax: float) -> np.ndarray:
    """Probe points of ForceHarness `_search_hop` (library.py lines 861-867), plus the start point. [P, 2] mm."""
    pts, th, r = [(0.0, 0.0)], 0.0, 0.0
    while r < rmax:
        th += pitch / max(pitch * th / (2 * math.pi), pitch / 2)
        r = pitch * th / (2 * math.pi)
        pts.append((r * math.cos(th), r * math.sin(th)))
    return np.array(pts)


def hexgrid(sp: float, rmax: float) -> np.ndarray:
    """Hexagonal grid with spacing sp, nearest points first. [P, 2] mm."""
    n = int(rmax / sp) + 2
    g = np.array([(i * sp + (j % 2) * sp / 2, j * sp * math.sqrt(3) / 2) for i in range(-n, n + 1) for j in range(-n, n + 1)])
    g = g[np.hypot(g[:, 0], g[:, 1]) <= rmax]
    return g[np.argsort(np.hypot(g[:, 0], g[:, 1]))]


def main():
    err = np.random.default_rng(0).normal(0, 15.0, (200_000, 2))  # [N, 2] mm, hole offset from the given position
    for det in (4.5, 6.0):
        arms = [("spiral 4 mm (default)", spiral(4, 50)), ("spiral 6 mm", spiral(6, 50)),
                ("spiral 8 mm", spiral(8, 50)), (f"hex {det * math.sqrt(3):.1f} mm", hexgrid(det * math.sqrt(3), 50))]
        for name, pts in arms:
            hit = np.hypot(err[:, None, 0] - pts[None, :, 0], err[:, None, 1] - pts[None, :, 1]) <= det  # [N, P]
            found = hit.any(1)
            first = hit.argmax(1)[found] + 1
            print(f"det {det} mm | {name:22s} | {len(pts):3d} points | found {found.mean():.3f} | "
                  f"probes median {np.median(first):.0f}, mean {first.mean():.1f}")
    for rmax in (20, 30, 40):
        pts = spiral(4, rmax)
        hit = np.hypot(err[:, None, 0] - pts[None, :, 0], err[:, None, 1] - pts[None, :, 1]) <= 4.5
        print(f"one default search (pitch 4 mm, radius_max {rmax} mm): {len(pts)} points, found {hit.any(1).mean():.2f}")


if __name__ == "__main__":
    main()
