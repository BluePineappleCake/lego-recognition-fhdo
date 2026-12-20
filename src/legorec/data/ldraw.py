"""Read LDraw part files (.dat) into triangle meshes or physical bounding boxes.

Used by both `scripts/render_ldraw.py` (3D mesh rendering in Blender) and
`scripts/size_check.py` (nominal CAD dimensions in mm for `SizePrior`).
Pure NumPy + stdlib so Blender's bundled Python can import it without extras.
"""

from pathlib import Path

import numpy as np

LDRAW_MM_PER_LDU = 0.4
SEARCH_DIRS = ("parts", "p", "parts/s", "unofficial/parts", "unofficial/p")
_HEADER_SKIP = ("!", "Name:", "Author:", "BFC", "//")


def find_ldraw_file(root: Path, name: str, hires: bool = True) -> Path:
    """Resolve an LDraw file or primitive like LDraw tools do.

    With `hires=True`, round primitives prefer `p/48` (48-segment circles)
    when available.
    """
    rel = name.replace("\\", "/")
    folders = (("p/48",) if hires and "/" not in rel else ()) + SEARCH_DIRS
    for folder in folders:
        for candidate in (rel, rel.lower()):
            path = root / folder / candidate
            if path.is_file():
                return path
    raise FileNotFoundError(f"{name} not found in {root} ({', '.join(SEARCH_DIRS)})")


def _subfile_matrix(tokens: list[str]) -> np.ndarray:
    """Line type 1 tokens -> 4x4 homogeneous transform matrix."""
    x, y, z, a, b, c, d, e, f, g, h, i = map(float, tokens[2:14])
    return np.array(
        [[a, b, c, x], [d, e, f, y], [g, h, i, z], [0.0, 0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _update_bfc(tokens: list[str], ccw: bool, invert_next: bool) -> tuple[bool, bool]:
    """Update BFC winding flags from a `0 BFC ...` comment line."""
    words = tokens[2:]
    if "CW" in words:
        ccw = False
    if "CCW" in words:
        ccw = True
    if "INVERTNEXT" in words:
        invert_next = True
    return ccw, invert_next


def _polygon_points(
    tokens: list[str], matrix: np.ndarray, ccw: bool, invert: bool
) -> np.ndarray:
    """Line type 3/4 tokens -> transformed vertices with outward winding."""
    n = int(tokens[0])
    pts = np.array(tokens[2 : 2 + 3 * n], dtype=np.float64).reshape(n, 3)
    pts = (matrix[:3, :3] @ pts.T).T + matrix[:3, 3]
    flip = (not ccw) != invert != (np.linalg.det(matrix[:3, :3]) < 0)
    return pts[::-1] if flip else pts


def _append_polygon(vertices: list, triangles: list, pts: np.ndarray) -> None:
    """Append a triangle (3 pts) or quad (4 pts, split into 2 triangles)."""
    start = len(vertices)
    vertices.extend(pts)
    triangles.append((start, start + 1, start + 2))
    if len(pts) == 4:
        triangles.append((start, start + 2, start + 3))


def _parse_description(tokens: list[str], current: str, depth: int) -> str:
    """Extract the top-level part description from a type-0 comment line."""
    if depth > 1:
        return current
    if current.startswith("~"):
        current = ""
    if not current and len(tokens) > 1 and not tokens[1].startswith(_HEADER_SKIP):
        return " ".join(tokens[1:])
    return current


class _LDrawMeshBuilder:
    """Recursive LDraw `.dat` walker collecting outward-facing triangles."""

    def __init__(self, root: Path, hires: bool) -> None:
        self.root = root
        self.hires = hires
        self.cache: dict[Path, list[str]] = {}
        self.vertices: list = []
        self.triangles: list = []
        self.description = ""

    def _read_lines(self, path: Path) -> list[str]:
        if path not in self.cache:
            self.cache[path] = path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        return self.cache[path]

    def walk(self, path: Path, matrix: np.ndarray, invert: bool, depth: int) -> None:
        ccw, invert_next = True, False
        for line in self._read_lines(path):
            tokens = line.split()
            if not tokens:
                continue
            kind = tokens[0]
            if kind == "0":
                self.description = _parse_description(tokens, self.description, depth)
                if len(tokens) > 1 and tokens[1] == "BFC":
                    ccw, invert_next = _update_bfc(tokens, ccw, invert_next)
            elif kind == "1" and len(tokens) >= 15:
                child = find_ldraw_file(self.root, " ".join(tokens[14:]), self.hires)
                self.walk(
                    child,
                    matrix @ _subfile_matrix(tokens),
                    invert != invert_next,
                    depth + 1,
                )
                invert_next = False
            elif kind in ("3", "4"):
                pts = _polygon_points(tokens, matrix, ccw, invert)
                _append_polygon(self.vertices, self.triangles, pts)
                invert_next = False


def load_ldraw(
    root: Path, part: str, hires: bool = True
) -> tuple[np.ndarray, np.ndarray, str]:
    """`<part>.dat` -> `(vertices (N, 3) in LDU, triangles (M, 3), description)`.

    Follows sub-file references (line type 1) with their 4x4 matrices and BFC
    winding rules so all faces point outwards. Lines (type 2, 5) are skipped.
    """
    builder = _LDrawMeshBuilder(root, hires)
    builder.walk(find_ldraw_file(root, f"{part}.dat", hires), np.eye(4), False, 0)
    return np.array(builder.vertices), np.array(builder.triangles), builder.description


def nominal_size_mm(part_id: str, ldraw: Path) -> tuple[float, float, float]:
    """`(long_mm, short_mm, height_mm)` of `part_id` from the local LDraw library."""
    candidates = [part_id, f"{part_id}b", f"{part_id}a"]
    if part_id.endswith(("a", "b")):
        candidates.append(part_id[:-1])
    for name in candidates:
        if (ldraw / "parts" / f"{name}.dat").is_file():
            verts, _, _ = load_ldraw(ldraw, name, hires=False)
            dx, dy, dz = (verts.max(axis=0) - verts.min(axis=0)) * LDRAW_MM_PER_LDU
            return float(max(dx, dz)), float(min(dx, dz)), float(dy)
    raise FileNotFoundError(f"no LDraw .dat found for {part_id} under {ldraw}")
