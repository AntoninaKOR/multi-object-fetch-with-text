#!/usr/bin/env python3
"""Split the Language Table block meshes into convex pieces, the collision geometry of MulticolorShape objects.

MuJoCo collides a mesh as its convex hull, which fills in the moon's hollow and the star's notches (14% and 26%
more area than the outline). Each mesh is an outline extruded along z (see convert_language_table_meshes.py), so
the outline is split into convex polygons and each polygon is extruded to the mesh's full thickness. The outline is
the widest one, where the side wall meets the chamfered caps; the chamfer's corners are filled in. A convex outline
(pentagon) is one piece. A star-like outline (star) splits into one wedge per arm, from the arm's tip to the centre;
the thin triangle between the centre and each flat notch bottom is left out of the collision geometry and written to
fill/ for the mass only. Pieces with long thin sides along the notches (those triangles, Hertel-Mehlhorn slivers, a
core polygon with arms) make MuJoCo 2.1's box-mesh collisions return NaN normals, which made most random-action Push
episodes with stars unstable. An outline with a single reflex vertex (heart, at its notch) is cut by the
diagonal from that vertex that leaves two convex parts of the most even area (the heart: along its axis). Otherwise
ear clipping, then Hertel-Mehlhorn merging (moon).

Example:
  python scripts/make_convex_pieces.py   # multi_object_fetch/assets/meshes/<shape>.stl -> pieces/<shape>_<k>.stl
                                         # (and pieces/fill/<shape>_<k>.stl)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SHAPES = ("moon", "star", "pentagon", "circle", "triangle", "heart")
MESHES = Path(__file__).resolve().parents[1] / "multi_object_fetch" / "assets" / "meshes"


def read_stl(path: Path) -> np.ndarray:
    data = path.read_bytes()
    num_triangles = int(np.frombuffer(data, dtype="<u4", count=1, offset=80)[0])
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    return np.frombuffer(data, dtype=record, count=num_triangles, offset=84)["vertices"].astype(np.float64)


def write_stl(path: Path, triangles: np.ndarray) -> None:
    tri = np.asarray(triangles, dtype=np.float32)
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    record = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attr", "<u2")])
    data = np.zeros(len(tri), dtype=record)
    data["normal"], data["vertices"] = normals, tri
    with open(path, "wb") as f:
        f.write(b"Language Table block, convex piece".ljust(80, b" "))
        f.write(np.uint32(len(tri)).tobytes())
        f.write(data.tobytes())


def area(poly: np.ndarray) -> float:
    x, y = poly.T
    return 0.5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def is_convex(poly: np.ndarray, eps: float = 1e-9) -> bool:
    d1 = np.roll(poly, -1, axis=0) - poly
    d2 = np.roll(d1, -1, axis=0)
    return bool(np.all(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] >= -eps))


def outline(triangles: np.ndarray) -> np.ndarray:
    """CCW outline at the lowest |z| ring: the side-wall edges, which span both rings z = +-ring."""
    z = np.abs(triangles[:, :, 2]).round(5)
    ring = z.min()
    keys, points, neighbours = {}, [], {}
    for tri in triangles:
        tz = tri[:, 2].round(5)
        if not (np.any(tz == ring) and np.any(tz == -ring)):
            continue
        ids = []
        for x, y, _ in tri[tz == ring]:
            key = (round(x, 5), round(y, 5))
            if key not in keys:
                keys[key] = len(points)
                points.append((x, y))
            ids.append(keys[key])
        if len(ids) == 2:
            neighbours.setdefault(ids[0], set()).add(ids[1])
            neighbours.setdefault(ids[1], set()).add(ids[0])
    loop = [0, min(neighbours[0])]
    while (nxt := (neighbours[loop[-1]] - {loop[-2]}).pop()) != loop[0]:
        loop.append(nxt)
    poly = np.array(points)[loop]
    return poly if area(poly) > 0 else poly[::-1]


def ear_clip(poly: np.ndarray) -> list:
    """Triangles (vertex index lists) of a simple CCW polygon."""
    idx, triangles = list(range(len(poly))), []
    while len(idx) > 3:
        for k in range(len(idx)):
            a, b, c = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            if area(poly[[a, b, c]]) <= 1e-12:
                continue
            if not any(is_convex(poly[[a, b, i]]) and is_convex(poly[[b, c, i]]) and is_convex(poly[[c, a, i]])
                       for i in idx if i not in (a, b, c)):
                triangles.append([a, b, c])
                idx.pop(k)
                break
        else:
            raise ValueError("no ear found")
    return triangles + [idx]


def reflex(poly: np.ndarray) -> list:
    """Indices of the reflex (inward) vertices of a CCW polygon."""
    d_in = poly - np.roll(poly, 1, axis=0)
    d_out = np.roll(poly, -1, axis=0) - poly
    return [i for i in range(len(poly)) if d_in[i, 0] * d_out[i, 1] - d_in[i, 1] * d_out[i, 0] < -1e-9]


def wedges(poly: np.ndarray):
    """(wedges, notch triangles) of a star-like polygon: per arm (the chain between two notches) the arm joined to
    the centroid, and per notch bottom (an edge between two reflex vertices) the triangle with the centroid. None if
    any wedge is not convex."""
    corners = reflex(poly)
    c = poly.mean(0)
    wedge_list, notches = [], []
    for a, b in zip(corners, corners[1:] + corners[:1]):
        chain = [i % len(poly) for i in range(a, b if b > a else b + len(poly))] + [b]
        if len(chain) > 2:
            wedge_list.append(np.r_[[c], poly[chain]])
        else:
            notches.append(np.array([c, poly[a], poly[b]]))
    if len(wedge_list) < 3 or not all(is_convex(p) and area(p) > 0 for p in wedge_list):
        return None
    return wedge_list, notches


def split_at_reflex(poly: np.ndarray):
    """The two convex parts of a polygon with exactly one reflex vertex, cut by the diagonal from it that gives
    the most even areas; None if the polygon has another number of reflex vertices or no such diagonal."""
    corners = reflex(poly)
    if len(corners) != 1:
        return None
    i, n = corners[0], len(poly)
    best = None
    for k in range(2, n - 1):
        j = (i + k) % n
        a = poly[[(i + m) % n for m in range(k + 1)]]
        b = poly[[(j + m) % n for m in range(n - k + 1)]]
        if is_convex(a) and is_convex(b) and (best is None or min(area(a), area(b)) > min(map(area, best))):
            best = (a, b)
    return list(best) if best else None


def convex_pieces(poly: np.ndarray):
    """(collision pieces, mass-only pieces): the polygon if convex; wedges and notch triangles if star-like; else
    Hertel-Mehlhorn: merge ear-clipping triangles across shared diagonals while the union stays convex."""
    if is_convex(poly):
        return [poly], []
    star = wedges(poly)
    if star is not None:
        return star
    halves = split_at_reflex(poly)
    if halves is not None:
        return halves, []
    pieces = ear_clip(poly)
    merged = True
    while merged:
        merged = False
        # Largest pieces first, so big convex regions grow before slivers take their diagonals.
        for i in sorted(range(len(pieces)), key=lambda i: -area(poly[pieces[i]])):
            p = pieces[i]
            for a, b in zip(p, p[1:] + p[:1]):
                j = next((j for j, q in enumerate(pieces)
                          if j != i and (b, a) in zip(q, q[1:] + q[:1])), None)
                if j is None:
                    continue
                q = pieces[j]
                pb, qa = p.index(b), q.index(a)
                union = p[pb:] + p[:pb] + (q[qa:] + q[:qa])[1:-1]
                if is_convex(poly[union]):
                    pieces[i] = union
                    del pieces[j]
                    merged = True
                    break
            if merged:
                break
    return [poly[p] for p in pieces], []


def prism(poly: np.ndarray, half: float) -> np.ndarray:
    """Closed, outward-facing triangles of a convex CCW polygon extruded to z = +-half."""
    top = np.c_[poly, np.full(len(poly), half)]
    bottom = np.c_[poly, np.full(len(poly), -half)]
    triangles = []
    for k in range(1, len(poly) - 1):
        triangles += [[top[0], top[k], top[k + 1]], [bottom[0], bottom[k + 1], bottom[k]]]
    for a in range(len(poly)):
        b = (a + 1) % len(poly)
        triangles += [[bottom[a], bottom[b], top[b]], [bottom[a], top[b], top[a]]]
    return np.array(triangles)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meshes", type=Path, default=MESHES)
    parser.add_argument("--outdir", type=Path, default=MESHES / "pieces")
    args = parser.parse_args()

    for shape in SHAPES:
        triangles = read_stl(args.meshes / f"{shape}.stl")
        half = float(np.abs(triangles[:, :, 2]).max())
        pieces, fill = convex_pieces(outline(triangles))
        for outdir, polys in ((args.outdir, pieces), (args.outdir / "fill", fill)):
            outdir.mkdir(parents=True, exist_ok=True)
            for old in outdir.glob(f"{shape}_*.stl"):
                old.unlink()
            for k, piece in enumerate(polys):
                write_stl(outdir / f"{shape}_{k}.stl", prism(piece, half))
        print(f"{shape}: {len(pieces)} convex pieces, {len(fill)} mass-only, half-thickness {half:.3f}")

if __name__ == "__main__":
    main()
