"""Sheet photo in, one BrickCrop per brick out: the segmentation step of the
pipeline.

    from legorec.segment import bricks_on_sheet

    crops = bricks_on_sheet(cv2.imread("IMG_3482.jpg"))

YOLO-seg (one class "brick") finds the bricks on the brick area, warped flat
with the 4 ArUco markers (brick_area). The bbox of a crop is in pixels of that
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
from legorec.segment.sheet import AREA_MM, PX_PER_MM, brick_area, sheet_homography
from legorec.types import BrickCrop

IMGSZ = 768  # as in training (1024 clips long 1x6 bricks at the P3 box limit)
MARGIN = 25  # pixels around each brick (about 3 mm)
INSIDE = 0.5  # a mask more than half inside a surer one is dropped

# Side-view projection and mask matching (angled ~45 deg sheet photo)
SIDE_PAD_MM = 4  # extra mm around top-down box before projecting to side photo
SIDE_MARGIN = 0.12  # fractional patch margin left/right/bottom of projected box
SIDE_TOP_MARGIN = 0.40  # extra upward margin so tall bricks are never clipped
SIDE_HEIGHT_SHIFT = 0.12  # expected upward centroid shift of tall brick tops
SIDE_Y_WEIGHT = 0.7  # down-weight vertical error when matching projected masks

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


def brick_masks(area: np.ndarray, model=None, conf: float = 0.25) -> list[np.ndarray]:
    """Warped brick area (BGR) -> one boolean mask (area size) per brick."""
    result = load_yolo(model).predict(
        area, imgsz=IMGSZ, conf=conf, retina_masks=True, verbose=False
    )[0]
    if result.masks is None:
        return []
    masks = result.masks.data.cpu().numpy().astype(bool)
    return drop_inside(list(masks), result.boxes.conf.cpu().numpy())


def drop_inside(masks: list[np.ndarray], confidences) -> list[np.ndarray]:
    """Surest mask first; drop a mask that lies more than INSIDE in a surer one.

    The model sometimes adds a piece of a long brick (1x6) as a second brick.
    """
    kept = []
    for i in np.argsort(-np.asarray(confidences)):
        mask = masks[i]
        if all((mask & other).sum() <= INSIDE * mask.sum() for other in kept):
            kept.append(mask)
    return kept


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
    crops = []
    for mask in brick_masks(area, model):
        if mask.shape != mask_shape or not mask.any():
            continue
        ys, xs = np.nonzero(mask)
        x0, y0 = max(xs.min() - MARGIN, 0), max(ys.min() - MARGIN, 0)
        x1, y1 = min(xs.max() + MARGIN + 1, w), min(ys.max() + MARGIN + 1, h)
        crops.append(
            BrickCrop(
                image=rgb[y0:y1, x0:x1].copy(),
                mask=mask[y0:y1, x0:x1].copy(),
                bbox=(int(x0), int(y0), int(x1 - x0), int(y1 - y0)),
            )
        )
    return crops


def _project_patch_bounds(
    crop: BrickCrop, H_inv: np.ndarray, img_shape: tuple[int, int]
) -> tuple[int, int, int, int, float, float, float]:
    """Project a top-down `BrickCrop` into raw angled image patch bounds.

    Returns `(ix0, iy0, ix1, iy1, tx, ty, span)` where `(tx, ty)` is the
    projected brick centroid relative to the patch origin.
    """
    x0_mm, _, y0_mm, _ = AREA_MM
    h_img, w_img = img_shape
    bx, by, bw, bh = crop.bbox
    ys, xs = np.nonzero(crop.mask)
    ox, oy = x0_mm * PX_PER_MM + bx, y0_mm * PX_PER_MM + by
    pad = SIDE_PAD_MM * PX_PER_MM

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
    ix0 = max(0, round(x_min - SIDE_MARGIN * span))
    ix1 = min(w_img, round(x_max + SIDE_MARGIN * span))
    iy0 = max(0, round(y_min - SIDE_TOP_MARGIN * span))
    iy1 = min(h_img, round(y_max + SIDE_MARGIN * span))
    return ix0, iy0, ix1, iy1, float(target[0] - ix0), float(target[1] - iy0), span


def _closest_mask(
    result,
    place: tuple[int, int, int, int, int, int],
    tx: float,
    ty: float,
    span: float,
) -> np.ndarray | None:
    """Pick the YOLO mask whose centroid lies closest to the projected target."""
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
        my, mx = np.nonzero(m)
        dy = SIDE_Y_WEIGHT * (my.mean() - (ty - SIDE_HEIGHT_SHIFT * span))
        dist = float(np.hypot(mx.mean() - tx, dy))
        if dist < best_dist:
            best_dist, chosen = dist, m
    return chosen


def side_brick_crops(
    side_photo: np.ndarray, top_crops: list[BrickCrop], model=None
) -> list[BrickCrop]:
    """Project each top-down BrickCrop into an undistorted angled sheet photo.

    Uses the ArUco homography of `side_photo` to locate each brick from
    `top_crops` in the raw (unwarped) angled photo so tall bricks are not
    stretched by perspective warping, then segments the target brick inside its
    local patch with YOLO (falling back to brick_mask if needed).
    """
    from legorec.segment.single import (
        SINGLE_CANVAS,
        YOLO_CONF,
        brick_mask,
        pad_on_canvas,
    )

    if not top_crops:
        return []
    H_side = sheet_homography(side_photo, PX_PER_MM)
    if H_side is None:
        raise ValueError(
            "side photo: fewer than 3 ArUco markers found, cannot match views"
        )
    H_inv = np.linalg.inv(H_side)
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
            mask = brick_mask(patch_rgb)
        crops.append(BrickCrop(patch_rgb, mask, (ix0, iy0, ix1 - ix0, iy1 - iy0)))
    return crops
