"""Read LDraw part files (.dat) into triangle meshes or bounding boxes in mm.

Shared by scripts/render_ldraw.py (Blender meshes) and scripts/size_check.py
(nominal part sizes for the size prior). Uses only stdlib and numpy so Blender's
bundled Python can import it directly.
"""

from pathlib import Path

import numpy as np

LDRAW_MM_PER_LDU = 0.4
SEARCH_DIRS = ("parts", "p", "parts/s", "unofficial/parts", "unofficial/p")
_HEADER_SKIP = ("!", "Name:", "Author:", "BFC", "//")


def find_ldraw_file(root: Path, name: str, hires: bool = True) -> Path:
    """Look a file up like LDraw tools do. With hires, round primitives come
    from p/48 (48 segments per circle instead of 16) when available."""
    rel = name.replace("\\", "/")
    folders = (("p/48",) if hires and "/" not in rel else ()) + SEARCH_DIRS
    for folder in folders:
        for candidate in (rel, rel.lower()):
            path = root / folder / candidate
            if path.is_file():
                return path
    raise FileNotFoundError(f"{name} not found in {root} ({', '.join(SEARCH_DIRS)})")


def load_ldraw(root: Path, part: str, hires: bool = True):
    """part -> (vertices (N x 3, LDraw units), triangles (M x 3), description).

    Follows sub-file references (line type 1) with their 4x4 matrices and the
    BFC winding rules, so all faces point outwards. Lines (type 2, 5) are
    skipped.
    """
    cache = {}
    vertices, triangles = [], []
    description = ""

    def read(path):
        if path not in cache:
            cache[path] = path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        return cache[path]

    def walk(path, matrix, invert, depth):
        nonlocal description
        ccw, invert_next = True, False
        for line in read(path):
            tokens = line.split()
            if not tokens:
                continue
            kind = tokens[0]
            if kind == "0":
                # an alias ("~Moved to 6141") takes the description of its target
                if depth <= 1 and description.startswith("~"):
                    description = ""
                if (
                    depth <= 1
                    and not description
                    and len(tokens) > 1
                    and not tokens[1].startswith(_HEADER_SKIP)
                ):
                    description = " ".join(tokens[1:])
                if len(tokens) > 1 and tokens[1] == "BFC":
                    words = tokens[2:]
                    if "CW" in words:
                        ccw = False
                    if "CCW" in words:
                        ccw = True
                    if "INVERTNEXT" in words:
                        invert_next = True
            elif kind == "1" and len(tokens) >= 15:
                x, y, z, a, b, c, d, e, f, g, h, i = map(float, tokens[2:14])
                local = np.array(
                    [[a, b, c, x], [d, e, f, y], [g, h, i, z], [0, 0, 0, 1]]
                )
                child = find_ldraw_file(root, " ".join(tokens[14:]), hires)
                walk(child, matrix @ local, invert != invert_next, depth + 1)
                invert_next = False
            elif kind in ("3", "4"):
                n = int(kind)
                points = np.array(tokens[2 : 2 + 3 * n], float).reshape(n, 3)
                points = (matrix[:3, :3] @ points.T).T + matrix[:3, 3]
                if (not ccw) != invert != (np.linalg.det(matrix[:3, :3]) < 0):
                    points = points[::-1]
                start = len(vertices)
                vertices.extend(points)
                triangles.append((start, start + 1, start + 2))
                if n == 4:
                    triangles.append((start, start + 2, start + 3))
                invert_next = False

    walk(find_ldraw_file(root, f"{part}.dat", hires), np.eye(4), False, 0)
    return np.array(vertices), np.array(triangles), description


def _part_vertices(part_id: str, ldraw: Path) -> np.ndarray:
    """Vertices of a part in LDraw units, also if only its a/b variant exists."""
    candidates = [part_id, f"{part_id}b", f"{part_id}a"]
    if part_id.endswith(("a", "b")):
        candidates.append(part_id[:-1])
    for name in candidates:
        if (ldraw / "parts" / f"{name}.dat").is_file():
            return load_ldraw(ldraw, name, hires=False)[0]
    raise FileNotFoundError(f"no LDraw .dat found for {part_id} under {ldraw}")


def nominal_size_mm(part_id: str, ldraw: Path) -> tuple[float, float, float]:
    """(long_mm, short_mm, height_mm) of a part from the local LDraw library."""
    dx, dy, dz = np.ptp(_part_vertices(part_id, ldraw), axis=0) * LDRAW_MM_PER_LDU
    return float(max(dx, dz)), float(min(dx, dz)), float(dy)


def outer_corners_mm(part_id: str, ldraw: Path) -> np.ndarray:
    """The corners of a part that can touch its convex outline (N x 3, mm).

    z points up (LDraw: y points down). The outermost vertex in each of 2000
    directions spread evenly over the sphere.
    """
    verts = _part_vertices(part_id, ldraw)[:, [0, 2, 1]] * [1, 1, -1]
    n = np.arange(2000)
    z, angle = 1 - (2 * n + 1) / 2000, n * np.pi * (3 - 5**0.5)
    r = np.sqrt(1 - z**2)
    directions = np.stack([r * np.cos(angle), r * np.sin(angle), z])
    outermost = np.unique((verts @ directions).argmax(axis=0))
    return np.unique((verts[outermost] * LDRAW_MM_PER_LDU).round(2), axis=0)
