"""Exact outlines: which part, seen from above and from the side, has the
outlines of this brick?

Straight from above a brick looks like the plate of the same size. A second,
tilted photo (`--side`) shows the height, and the ArUco markers tell where both
cameras were. So every part is laid on the sheet in 6 resting poses, moved and
turned until its outline fits the masks in all photos, and the remaining error
in mm says how well the part fits:

    top_crops = bricks_on_sheet(photo)
    views = [side_brick_crops(side, top_crops) for side in side_photos]
    outline_scores(photo, side_photos, top_crops, views, parts)  # bricks x parts

It replaces the size prior for bricks with a side view: the exact outline
already contains the size (docs/experiments.md, 2026-12-28).

data/reference/part_shapes.json holds the outer corners of every part in mm,
from the LDraw library (scripts/size_check.py --ldraw writes it). Holes and
notches are not in there: only the convex outline is compared.
"""

import json
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from legorec.paths import REPO_ROOT
from legorec.segment.sheet import AREAS_MM, PX_PER_MM, marker_points
from legorec.types import BrickCrop

SHAPES = REPO_ROOT / "data" / "reference" / "part_shapes.json"
FILM_DIAGONAL_MM = 43.27  # focal lengths are "35 mm equivalent", as phones give them
FOCALS_MM = np.geomspace(13, 80, 90)  # phones: 13 ultra-wide, 23-28 main, 50-80 zoom
NOISE_MM = 0.4  # smaller outline errors do not count: masks are not better
SHARPNESS = 2.0  # how fast the score falls with the error (log scale)
MAX_SIZE_DIFF_MM = 7.0  # a part whose footprint is further off is not fitted
MISFIT_MM = 9.0  # the error such a part gets
SOFT_MM = 0.5  # larger residuals count linearly, not squared (bad mask edges)
STEPS = 8

_ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False)
DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])  # 2 x 48
# the part turned onto each of its 6 sides (z points up)
RESTING = np.array(
    [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
    ],
    float,
)


@dataclass
class Camera:
    """Sheet mm (x right, y down, z into the paper) -> pixels of one photo."""

    matrix: np.ndarray  # 3 x 4

    def project(self, points: np.ndarray) -> np.ndarray:
        """(..., 3) in mm -> (..., 2) in pixels."""
        p = points @ self.matrix[:, :3].T + self.matrix[:, 3]
        return p[..., :2] / p[..., 2:]


def sheet_cameras(photos: list[np.ndarray]) -> list[Camera]:
    """Where the camera was for each photo of the sheet, from the markers.

    The focal length is the one that fits the markers of all photos best, so
    they must come from the same lens and must not be cropped. A photo straight
    from above does not show it, a tilted one does.
    """
    seen = []
    for photo in photos:
        found = marker_points(photo)
        if found is None:
            raise ValueError("fewer than 3 ArUco markers found, no camera position")
        corners_mm, corners_px, _ = found
        flat = np.c_[corners_mm, np.zeros(len(corners_mm))]
        seen.append((flat, corners_px.astype(np.float64), photo.shape[:2]))

    best_error, best = np.inf, []
    for focal in FOCALS_MM:
        cameras, error = [], 0.0
        for flat, corners_px, (h, w) in seen:
            f = focal / FILM_DIAGONAL_MM * np.hypot(h, w)
            K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
            _, turn, shift = cv2.solvePnP(flat, corners_px, K, None)
            turn, shift = cv2.solvePnPRefineLM(flat, corners_px, K, None, turn, shift)
            camera = Camera(K @ np.c_[cv2.Rodrigues(turn)[0], shift])
            off = (camera.project(flat) - corners_px) / np.hypot(h, w)
            error += float((off**2).mean())
            cameras.append(camera)
        if error < best_error:
            best_error, best = error, cameras
    return best


@lru_cache(maxsize=1)
def _load_shapes() -> dict[str, np.ndarray]:
    data = json.loads(SHAPES.read_text(encoding="utf-8"))
    return {part: np.array(points, float) for part, points in data["parts"].items()}


def _bodies(parts: list[str]) -> np.ndarray:
    """parts x 6 poses x corners x 3: centred, standing on the sheet, in its axes."""
    shapes = _load_shapes()
    longest = max(len(shapes[p]) for p in parts)
    out = []
    for part in parts:
        corners = shapes[part]
        filled = np.r_[corners, np.repeat(corners[:1], longest - len(corners), axis=0)]
        posed = filled @ RESTING.transpose(0, 2, 1)
        low, high = posed.min(1, keepdims=True), posed.max(1, keepdims=True)
        middle = (low + high) / 2
        middle[..., 2] = low[..., 2]
        out.append((posed - middle) * [1, -1, -1])  # y down, up is minus z
    return np.array(out)


def _outline(crop: BrickCrop) -> np.ndarray:
    """Convex outline of the mask, in pixels of the image its bbox refers to."""
    points = cv2.findNonZero(crop.mask.astype(np.uint8))
    return cv2.convexHull(points)[:, 0].astype(np.float64) + crop.bbox[:2]


def _move(points, place):
    """Turn and shift B x N x 3 points by B x (x, y, angle)."""
    c, s = np.cos(place[:, 2:]), np.sin(place[:, 2:])
    x, y, z = np.moveaxis(points, -1, 0)
    return np.stack(
        [c * x - s * y + place[:, :1], s * x + c * y + place[:, 1:2], z], axis=-1
    )


def _residuals(bodies, place, views):
    """Outline minus measured outline in mm, B x (48 * views), and the corner of
    the body that makes the outline in each direction (a list, one per view)."""
    at = _move(bodies, place)
    off, corners = [], []
    for camera, extent, px_per_mm in views:
        reach = camera.project(at) @ DIRECTIONS
        outermost = reach.argmax(axis=1)
        off.append((reach.max(axis=1) - extent) / px_per_mm)
        corners.append(np.take_along_axis(bodies, outermost[..., None], axis=1))
    return np.concatenate(off, axis=1), corners


def _slopes(corners, place, views, step=1e-4):
    """Change of the residuals with x, y and angle: B x (48 * views) x 3."""

    def reach(moved):
        return np.concatenate(
            [
                (camera.project(_move(points, moved)) * DIRECTIONS.T).sum(-1) / scale
                for points, (camera, _, scale) in zip(corners, views)
            ],
            axis=1,
        )

    here = reach(place)
    return np.stack([(reach(place + step * e) - here) / step for e in np.eye(3)], -1)


def _soft_error(residuals) -> np.ndarray:
    """Mean error in mm per body; single bad directions count less."""
    r = residuals / SOFT_MM
    return SOFT_MM * np.sqrt(2 * (np.sqrt(1 + r**2) - 1).mean(axis=1))


def _fit(bodies, place, views) -> np.ndarray:
    """Outline error in mm of B bodies after moving each from its start place
    (x, y, angle) to where it fits best: Gauss-Newton on all bodies at once.

    views: (camera, measured outline in the 48 DIRECTIONS in pixels, pixels per
    mm at the brick).
    """
    residuals, corners = _residuals(bodies, place, views)
    best = _soft_error(residuals)
    for _ in range(STEPS):
        J = _slopes(corners, place, views)
        weighted = J / np.sqrt(1 + (residuals / SOFT_MM) ** 2)[..., None]
        weighted = weighted.transpose(0, 2, 1)
        A = weighted @ J + 1e-6 * np.eye(3)
        place = place - np.linalg.solve(A, weighted @ residuals[..., None])[..., 0]
        residuals, corners = _residuals(bodies, place, views)
        best = np.fmin(best, _soft_error(residuals))  # ignores a diverged fit (NaN)
    return best


def _brick_errors(bodies, corner_mm, top: BrickCrop, cameras, sides) -> np.ndarray:
    """Outline error in mm (parts x 6 poses) of one brick."""
    on_sheet = _outline(top) / PX_PER_MM + corner_mm
    (cx, cy), measured, angle = cv2.minAreaRect(on_sheet.astype(np.float32))
    if measured[0] < measured[1]:
        angle += 90

    flat = np.c_[on_sheet, np.zeros(len(on_sheet))]
    outlines = [(cameras[0], cameras[0].project(flat))]
    outlines += [(camera, _outline(side)) for camera, side in sides]
    views = []
    for camera, outline in outlines:
        o, x, y = camera.project(
            np.array([[cx, cy, 0], [cx + 1, cy, 0], [cx, cy + 1, 0]])
        )
        px_per_mm = np.sqrt(abs(np.linalg.det([x - o, y - o])))
        views.append((camera, (outline @ DIRECTIONS).max(axis=0), px_per_mm))

    size = np.ptp(bodies[..., :2], axis=2)
    diff = np.abs(np.sort(size, axis=-1) - np.sort(measured)).max(axis=-1)
    errors = np.full(diff.shape, MISFIT_MM)
    fits = np.argwhere(diff <= MAX_SIZE_DIFF_MM)
    if not len(fits):
        return errors
    chosen = bodies[fits[:, 0], fits[:, 1]]
    # it can lie in 4 directions; fit the 2 that look best before moving
    starts = np.array(
        [[cx, cy, np.radians(angle + turn)] for turn in (0, 90, 180, 270)]
    )
    before = [
        _soft_error(_residuals(chosen, np.tile(s, (len(chosen), 1)), views)[0])
        for s in starts
    ]
    first_two = np.argsort(before, axis=0)[:2]
    errors[fits[:, 0], fits[:, 1]] = np.min(
        [_fit(chosen, starts[pick], views) for pick in first_two], axis=0
    )
    return errors


def outline_scores(
    photo: np.ndarray,
    side_photos: list[np.ndarray],
    crops: list[BrickCrop],
    side_views: list[list[BrickCrop | None]],
    parts: list[str],
) -> np.ndarray:
    """How well every part fits the outlines: bricks x parts, log scale.

    side_views: for every side photo the crops of side_brick_crops. Bricks
    without any side view get a row of NaN. A part missing in part_shapes.json
    gets the mean score of the brick: worse than a fitting part, better than
    one that does not fit.
    """
    scores = np.full((len(crops), len(parts)), np.nan)
    if not any(side is not None for view in side_views for side in view):
        return scores
    cameras = sheet_cameras([photo, *side_photos])
    x0, _, y0, _ = AREAS_MM[marker_points(photo)[2]]
    known = [i for i, part in enumerate(parts) if part in _load_shapes()]
    bodies = _bodies([parts[i] for i in known])
    for row, top in enumerate(crops):
        sides = [
            (camera, view[row])
            for camera, view in zip(cameras[1:], side_views)
            if view[row] is not None
        ]
        if not sides:
            continue
        errors = _brick_errors(bodies, (x0, y0), top, cameras, sides)
        fit = -SHARPNESS * np.log(errors**2 + NOISE_MM**2)
        per_part = np.logaddexp.reduce(fit, axis=1)  # all resting poses together
        scores[row] = per_part.mean()
        scores[row, known] = per_part
    return scores
