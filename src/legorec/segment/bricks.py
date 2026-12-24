"""Sheet photo in, one BrickCrop per brick out: the segmentation step of the
pipeline.

    from legorec.segment import bricks_on_sheet

    crops = bricks_on_sheet(cv2.imread("IMG_3482.jpg"))

YOLO-seg (one class "brick") finds the bricks on the brick area, warped flat
with the ArUco markers (brick_area). The bbox of a crop is in pixels of that
area (PX_PER_MM per mm), not of the raw photo.

Needs Ultralytics (pip install -e .[detect]) and a trained model at
models/bricks_yolo.pt (or $LEGOREC_BRICK_MODEL): copy
runs/segment/train/weights/best.pt there. The first model was trained on the
outlines of the old colour-threshold finder plus some corrected by hand
(docs/experiments.md, 2026-11-20); new labels start from its own drafts
(scripts/export_yolo.py).
"""

from pathlib import Path

import cv2
import numpy as np

from legorec.paths import brick_model_path
from legorec.segment.sheet import AREAS_MM, PX_PER_MM, brick_area, sheet_info
from legorec.types import BrickCrop

IMGSZ = 768  # as in training (1024 clips long 1x6 bricks at the P3 box limit)
TRAIN_LONG_PX = 155 * PX_PER_MM  # long side of the brick area in training (v2)
MARGIN = 25  # pixels around each brick (about 3 mm)
INSIDE = 0.5  # a mask more than half inside a surer one is dropped
MIN_SHORT_MM = 3.5  # drops thin border slivers on warped/curved sheets
TOUCH_PX = 3  # masks within 3 px (~0.4 mm) count as touching a neighbour
MIN_TOUCH_PX = 10  # ignore 1-pixel corner grazes
# quality gate for angled side masks: drop merged or wrong-neighbour masks
MAX_SIDE_DIST = 0.35  # max centre offset relative to projected patch span
SIDE_AREA_RANGE = (0.35, 4.0)  # min/max ratio of side mask area to projected footprint

_models = {}  # path -> loaded YOLO model


def load_yolo(model=None):
    """The YOLO brick model (default: models/bricks_yolo.pt), loaded once."""
    path = Path(model or brick_model_path())
    if path not in _models:
        from ultralytics import YOLO  # here: optional dependency

        if not path.exists():
            raise FileNotFoundError(
                f"no brick model at {path}: copy runs/segment/train/weights/best.pt "
                "there or set LEGOREC_BRICK_MODEL"
            )
        _models[path] = YOLO(str(path))
    return _models[path]


def brick_model_id(model=None) -> str:
    """Short fingerprint of the YOLO model file, for cache names."""
    import hashlib

    path = Path(model or brick_model_path())
    return hashlib.md5(path.read_bytes()).hexdigest()[:6]


def _is_large_enough(mask: np.ndarray) -> bool:
    """True if the mask's rotated short side is at least MIN_SHORT_MM."""
    pts = cv2.findNonZero(mask.astype(np.uint8))
    if pts is None:
        return False
    _, (w, h), _ = cv2.minAreaRect(pts)
    return min(w, h) / PX_PER_MM >= MIN_SHORT_MM


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Keep only the largest connected region after trimming overlaps."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    if n <= 2:
        return mask
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return labels == best


def _imgsz_for(area: np.ndarray) -> int:
    """YOLO input size at which bricks are as big as in training: 768 for a v2
    sheet, more for the larger v3 sheets (a multiple of 32, as YOLO needs)."""
    return int(np.ceil(IMGSZ * max(area.shape[:2]) / TRAIN_LONG_PX / 32)) * 32


def brick_masks(area: np.ndarray, model=None, conf: float = 0.25) -> list[np.ndarray]:
    """Warped brick area (BGR) -> one boolean mask (area size) per brick."""
    result = load_yolo(model).predict(
        area, imgsz=_imgsz_for(area), conf=conf, retina_masks=True, verbose=False
    )[0]
    if result.masks is None:
        return []
    masks = result.masks.data.cpu().numpy().astype(bool)
    kept = drop_inside(list(masks), result.boxes.conf.cpu().numpy())
    return [m for m in kept if _is_large_enough(m)]


def drop_inside(masks: list[np.ndarray], confidences) -> list[np.ndarray]:
    """Surest mask first; drop masks mostly inside surer ones and trim overlaps.

    Keeps each pixel assigned to at most one brick (the surest one) and drops
    detached slivers left behind after trimming.
    """
    if not masks:
        return []
    kept = []
    claimed = np.zeros_like(masks[0], dtype=bool)
    for i in np.argsort(-np.asarray(confidences)):
        mask = _largest_component(masks[i])
        area = int(mask.sum())
        if not area or (mask & claimed).sum() > INSIDE * area:
            continue
        if (mask & claimed).any():
            mask = _largest_component(mask & ~claimed)
            if not mask.any():
                continue
        claimed |= mask
        kept.append(mask)
    return kept


def _touching_flags(masks: list[np.ndarray]) -> list[bool]:
    """True for each mask that borders another brick on the sheet."""
    if len(masks) < 2:
        return [False] * len(masks)
    board = np.zeros(masks[0].shape, np.int32)
    for idx, mask in enumerate(masks, start=1):
        board[mask] = idx
    kernel = np.ones((2 * TOUCH_PX + 1, 2 * TOUCH_PX + 1), np.uint8)
    flags = []
    for idx, mask in enumerate(masks, start=1):
        near = cv2.dilate(mask.astype(np.uint8), kernel) > 0
        other_px = int((near & (board > 0) & (board != idx)).sum())
        flags.append(other_px >= MIN_TOUCH_PX)
    return flags


def bricks_on_sheet(photo: np.ndarray, model=None) -> list[BrickCrop]:
    """Photo of the capture sheet (BGR, as cv2.imread gives it) -> BrickCrops.

    Raises ValueError if the 4 markers are not found or the photo is None
    (cv2.imread could not read the file).
    """
    area = brick_area(photo, PX_PER_MM)
    if area is None:
        raise ValueError("not all 4 ArUco markers found: is this a photo of the sheet?")
    rgb = cv2.cvtColor(area, cv2.COLOR_BGR2RGB)
    h, w = mask_shape = area.shape[:2]
    masks = [m for m in brick_masks(area, model) if m.shape == mask_shape and m.any()]
    touching = _touching_flags(masks)
    crops = []
    for mask, is_touching in zip(masks, touching):
        ys, xs = np.nonzero(mask)
        x0, y0 = max(xs.min() - MARGIN, 0), max(ys.min() - MARGIN, 0)
        x1, y1 = min(xs.max() + MARGIN + 1, w), min(ys.max() + MARGIN + 1, h)
        crops.append(
            BrickCrop(
                image=rgb[y0:y1, x0:x1].copy(),
                mask=mask[y0:y1, x0:x1].copy(),
                bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
                touching=is_touching,
            )
        )
    return crops


def _project_patch_bounds(crop: BrickCrop, H_inv: np.ndarray, img_shape):
    """Project one top-down brick into raw angled-photo patch coordinates.

    H_inv: pixels of the warped brick area -> pixels of the angled photo.
    Returns (ix0, iy0, ix1, iy1, tx, ty, span) with target centre (tx, ty)
    inside the patch.
    """
    h_img, w_img = img_shape
    ox, oy, bw, bh = crop.bbox
    ys, xs = np.nonzero(crop.mask)
    pad = 4 * PX_PER_MM  # 4 mm around the box before projecting

    sheet_pts = np.array(
        [
            [ox - pad, oy - pad],
            [ox + bw + pad, oy - pad],
            [ox + bw + pad, oy + bh + pad],
            [ox - pad, oy + bh + pad],
            [ox + float(xs.mean()), oy + float(ys.mean())],
        ],
        dtype=np.float64,
    ).reshape(-1, 1, 2)
    pts = cv2.perspectiveTransform(sheet_pts, H_inv).reshape(-1, 2)
    corners, target = pts[:4], pts[4]

    x_min, x_max = corners[:, 0].min(), corners[:, 0].max()
    y_min, y_max = corners[:, 1].min(), corners[:, 1].max()
    span = max(float(x_max - x_min), float(y_max - y_min), 1.0)
    ix0 = max(0, round(x_min - 0.12 * span))
    ix1 = min(w_img, round(x_max + 0.12 * span))
    iy0 = max(0, round(y_min - 0.40 * span))  # taller bricks stick out upwards
    iy1 = min(h_img, round(y_max + 0.12 * span))
    return ix0, iy0, ix1, iy1, float(target[0] - ix0), float(target[1] - iy0), span


def _closest_mask(result, place, tx: float, ty: float, span: float):
    """Pick the YOLO mask closest to the projected brick centre."""
    if result.masks is None or not len(result.masks):
        return None
    cy0, cx0, sh, sw, ph, pw = place
    chosen, best_dist = None, float("inf")
    for mask_t in result.masks.data:
        m = mask_t.cpu().numpy()[cy0 : cy0 + sh, cx0 : cx0 + sw]
        m = cv2.resize(
            m.astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        if not m.any():
            continue
        m = _largest_component(m)
        my, mx = np.nonzero(m)
        # tall bricks sit slightly above their base on the sheet
        dy = 0.7 * (my.mean() - (ty - 0.12 * span))
        dist = float(np.hypot(mx.mean() - tx, dy))
        if dist < best_dist:
            best_dist, chosen = dist, m
    return chosen


def _good_side_mask(
    mask: np.ndarray,
    top_crop: BrickCrop,
    H_inv: np.ndarray,
    ix0: int,
    iy0: int,
    tx: float,
    ty: float,
    span: float,
) -> bool:
    """True if an angled side mask cleanly matches the projected top brick.

    Rejects masks that touch the patch edge (merged with a neighbour or clipped
    at the frame border), sit far from the projected centre, or have a wildly
    different area from the projected footprint.
    """
    if not mask.any():
        return False
    if mask[0, :].any() or mask[-1, :].any() or mask[:, 0].any() or mask[:, -1].any():
        return False
    my, mx = np.nonzero(mask)
    dy = 0.7 * (my.mean() - (ty - 0.12 * span))
    if float(np.hypot(mx.mean() - tx, dy)) / span > MAX_SIDE_DIST:
        return False

    bx, by, _, _ = top_crop.bbox
    to_area = np.array([[1, 0, bx], [0, 1, by], [0, 0, 1]], dtype=np.float64)
    to_patch = np.array([[1, 0, -ix0], [0, 1, -iy0], [0, 0, 1]], dtype=np.float64)
    ph, pw = mask.shape
    proj = cv2.warpPerspective(
        top_crop.mask.astype(np.uint8),
        to_patch @ H_inv @ to_area,
        (pw, ph),
        flags=cv2.INTER_NEAREST,
    )
    proj_area = int(proj.sum())
    if not proj_area:
        return False
    ratio = float(mask.sum()) / proj_area
    return SIDE_AREA_RANGE[0] <= ratio <= SIDE_AREA_RANGE[1]


def side_brick_crops(
    side_photo: np.ndarray, top_crops: list[BrickCrop], model=None
) -> list[BrickCrop | None]:
    """Project each top-down BrickCrop into an undistorted angled sheet photo.

    Uses the ArUco homography of `side_photo` to locate each brick from
    `top_crops` in the raw (unwarped) angled photo so tall bricks are not
    stretched by perspective warping, then segments the target brick inside its
    local patch with YOLO (falling back to brick_mask if needed). Returns None
    for bricks whose side mask fails the quality gate (merged, clipped, or
    occluded), so callers can fall back to the top view for those bricks.
    """
    from legorec.segment.single import (
        SINGLE_CANVAS,
        YOLO_CONF,
        brick_mask,
        pad_on_canvas,
    )

    if not top_crops:
        return []
    info = sheet_info(side_photo, PX_PER_MM)
    if info is None:
        raise ValueError(
            "side photo: fewer than 3 ArUco markers found, cannot match views"
        )
    H_side, version = info
    x0_mm, _, y0_mm, _ = AREAS_MM[version]  # the bboxes start at this corner
    to_sheet = np.array(
        [[1, 0, x0_mm * PX_PER_MM], [0, 1, y0_mm * PX_PER_MM], [0, 0, 1]], np.float64
    )
    H_inv = np.linalg.inv(H_side) @ to_sheet
    yolo = load_yolo(model)

    crops = []
    for tc in top_crops:
        ix0, iy0, ix1, iy1, tx, ty, span = _project_patch_bounds(
            tc, H_inv, side_photo.shape[:2]
        )
        patch_rgb = cv2.cvtColor(side_photo[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2RGB)
        canvas_bgr, place = pad_on_canvas(patch_rgb)
        result = yolo.predict(
            [canvas_bgr],
            imgsz=SINGLE_CANVAS,
            conf=YOLO_CONF,
            retina_masks=True,
            verbose=False,
        )[0]
        mask = _closest_mask(result, place, tx, ty, span)
        if mask is None:
            mask = _largest_component(brick_mask(patch_rgb))
        if not _good_side_mask(mask, tc, H_inv, ix0, iy0, tx, ty, span):
            crops.append(None)
            continue
        crops.append(BrickCrop(patch_rgb, mask, (ix0, iy0, ix1 - ix0, iy1 - iy0)))
    return crops
