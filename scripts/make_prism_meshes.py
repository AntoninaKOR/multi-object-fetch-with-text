#!/usr/bin/env python3
"""Make the circle and triangle prism meshes, in the style of the Language Table blocks.

Language Table's blocks (see convert_language_table_meshes.py) are an outline extruded into a slab with chamfered
caps. These shapes copy the pentagon's proportions in the same normalized units (outline half-width 1 along x,
extrusion along z): straight side wall up to |z| = 0.766, then two rings inset by 0.025 and 0.083 at |z| = 0.831
and 0.858. Unlike the Language Table meshes, the origin is the shape's own center (that of the circle and of the
triangle's core), not its bounding-box center: a turned triangle then reaches at most 1.14 from the origin instead
of 1.33, so it stays between the open fingers over more of the grasp aims, and it turns in place. Each outline is a convex core grown by a corner radius (a point for the
circle, an equilateral triangle pointing along +y for the triangle), and each ring is the core grown by the
corner radius minus its inset, so all rings have the same vertices. Both outlines are convex, so
make_convex_pieces.py collides each shape as one piece.

Example:
  python scripts/make_prism_meshes.py           # -> multi_object_fetch/assets/meshes/{circle,triangle}.stl
  python scripts/make_convex_pieces.py          # -> pieces/{circle,triangle}_0.stl
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

MESHES = Path(__file__).resolve().parents[1] / "multi_object_fetch" / "assets" / "meshes"
# (|z|, inset) of the side wall's top edge and the two chamfer rings, measured on the Language Table pentagon.
PROFILE = ((0.766, 0.0), (0.831, 0.025), (0.858, 0.083))
CIRCLE_SEGMENTS = 64
TRIANGLE_CORNER_RADIUS = 0.1  # about the pentagon's corner rounding; must exceed the largest inset
TRIANGLE_CORNER_SEGMENTS = 8


def rounded(core: np.ndarray, radius: float, segments: int) -> np.ndarray:
    """CCW outline of a convex CCW polygon (or a single point) grown by radius: each corner becomes an arc of
    segments + 1 points between the normals of its two edges."""
    if len(core) == 1:
        angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
        return core[0] + radius * np.c_[np.cos(angles), np.sin(angles)]
    points = []
    for k, corner in enumerate(core):
        d_in, d_out = corner - core[k - 1], core[(k + 1) % len(core)] - corner
        a0 = np.arctan2(-d_in[0], d_in[1])  # outward normal of the incoming edge (CCW: right-hand side)
        a1 = np.arctan2(-d_out[0], d_out[1])
        a1 += 2 * np.pi * (a1 < a0)
        angles = np.linspace(a0, a1, segments + 1)
        points.append(corner + radius * np.c_[np.cos(angles), np.sin(angles)])
    return np.concatenate(points)


def outline_core(shape: str):
    """(core polygon, corner radius, segments), centered on the origin, with outline half-width 1 along x."""
    if shape == "circle":
        return np.zeros((1, 2)), 1.0, CIRCLE_SEGMENTS
    if shape == "triangle":
        r = TRIANGLE_CORNER_RADIUS
        circumradius = (1 - r) / np.cos(np.pi / 6)  # x half-extent: circumradius * cos 30 + r = 1
        angles = np.radians([90, 210, 330])
        core = circumradius * np.c_[np.cos(angles), np.sin(angles)]
        return core, r, TRIANGLE_CORNER_SEGMENTS
    raise ValueError(shape)


def prism_mesh(shape: str) -> np.ndarray:
    """Closed, outward-facing triangles of the chamfered prism."""
    core, radius, segments = outline_core(shape)
    assert radius > max(inset for _, inset in PROFILE)
    rings = [(z, rounded(core, radius - inset, segments)) for z, inset in PROFILE]
    # Bottom cap ring to top cap ring.
    rings = [(-z, ring) for z, ring in reversed(rings)] + rings
    rings = [np.c_[ring, np.full(len(ring), z)] for z, ring in rings]
    n = len(rings[0])
    triangles = []
    for lower, upper in zip(rings, rings[1:]):
        for a in range(n):
            b = (a + 1) % n
            triangles += [[lower[a], lower[b], upper[b]], [lower[a], upper[b], upper[a]]]
    bottom, top = rings[0], rings[-1]
    for k in range(1, n - 1):
        triangles += [[top[0], top[k], top[k + 1]], [bottom[0], bottom[k + 1], bottom[k]]]
    return np.array(triangles)


def write_stl(path: Path, triangles: np.ndarray) -> None:
    tri = np.asarray(triangles, dtype=np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(tri), dtype=record)
    data["normal"], data["vertices"] = normals, tri
    with open(path, "wb") as f:
        f.write(b"MOF prism block mesh".ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(data.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=MESHES)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    for shape in ("circle", "triangle"):
        triangles = prism_mesh(shape)
        write_stl(args.outdir / f"{shape}.stl", triangles)
        vertices = triangles.reshape(-1, 3)
        print(f"{shape}: {len(triangles)} triangles, extent {np.ptp(vertices, 0).round(3)}, "
              f"radius {np.linalg.norm(vertices, axis=1).max():.3f}")


if __name__ == "__main__":
    main()
