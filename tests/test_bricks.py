import numpy as np
import pytest
from test_segment import _fake_sheet, _fake_sheet_a3

from legorec.segment import bricks
from legorec.segment.bricks import bricks_on_sheet, drop_inside


def _red_pixels(area):
    """Stand-in for YOLO in tests: one mask per red brick of _fake_sheet."""
    import cv2

    red = (area[..., 2] > 150) & (area[..., 0] < 100)
    n, labels = cv2.connectedComponents(red.astype(np.uint8))
    return [labels == i for i in range(1, n)]


def test_one_crop_per_brick(monkeypatch):
    monkeypatch.setattr(
        bricks, "brick_masks", lambda area, model=None: _red_pixels(area)
    )
    crops = bricks_on_sheet(_fake_sheet())
    assert len(crops) == 2
    for crop in crops:
        assert crop.image.shape[:2] == crop.mask.shape and crop.mask.any()
        assert crop.bbox[2:] == crop.mask.shape[::-1]  # width, height


def test_a_photo_without_markers_is_refused():
    with pytest.raises(ValueError):
        bricks_on_sheet(np.full((300, 300, 3), 255, np.uint8))


def test_an_unreadable_photo_gives_a_clear_error():
    # cv2.imread returns None for a file it cannot read; the scripts catch
    # ValueError, not the assertion OpenCV would raise
    with pytest.raises(ValueError, match="could not read"):
        bricks_on_sheet(None)


def test_a_piece_inside_a_surer_brick_is_dropped():
    whole = np.zeros((10, 10), bool)
    whole[1:9, 2:4] = True  # a long brick
    piece = np.zeros((10, 10), bool)
    piece[5:9, 2:4] = True  # its lower half, found again
    other = np.zeros((10, 10), bool)
    other[1:3, 6:9] = True  # a second brick

    kept = drop_inside([piece, whole, other], [0.6, 0.9, 0.8])

    assert len(kept) == 2
    assert kept[0] is whole


def test_overlapping_masks_become_exclusive_and_drop_slivers():
    sure = np.zeros((20, 20), bool)
    sure[2:14, 2:10] = True  # 12x8 brick
    neighbour = np.zeros((20, 20), bool)
    neighbour[4:12, 8:18] = True  # overlaps sure on columns 8..9 (16/80 < 0.5)
    neighbour[6:8, 1:2] = True  # detached 2-px sliver on the far side of sure

    kept = drop_inside([neighbour, sure], [0.7, 0.95])

    assert len(kept) == 2
    assert kept[0] is sure
    assert not (kept[0] & kept[1]).any()  # strictly exclusive
    assert kept[1][4:12, 10:18].all()
    assert not kept[1][6:8, 1:2].any()  # detached sliver dropped


def test_thin_border_sliver_is_filtered_out():
    sliver = np.zeros((100, 100), bool)
    sliver[10:24, 10:55] = True  # 14 px = 1.75 mm < MIN_SHORT_MM (3.5 mm)
    brick = np.zeros((100, 100), bool)
    brick[20:60, 20:80] = True  # 40 px = 5.0 mm >= MIN_SHORT_MM

    assert not bricks._is_large_enough(sliver)
    assert bricks._is_large_enough(brick)


def test_closest_mask_drops_detached_sliver():
    mask = np.zeros((40, 40), np.float32)
    mask[10:25, 10:25] = 1.0  # main brick
    mask[35:38, 35:38] = 1.0  # detached bleed-over fragment
    res = _fake_yolo_result([mask])

    chosen = bricks._closest_mask(res, (0, 0, 40, 40, 40, 40), 17.0, 17.0, 20.0)

    assert chosen is not None
    assert chosen[10:25, 10:25].all()
    assert not chosen[35:38, 35:38].any()


def test_side_mask_quality_gate_rejects_clipped_and_oversized():
    from legorec.types import BrickCrop

    top_mask = np.zeros((40, 40), bool)
    top_mask[10:30, 10:30] = True  # 20x20 brick
    top_crop = BrickCrop(np.zeros((40, 40, 3), np.uint8), top_mask, (100, 100, 40, 40))
    ox, oy = 100, 100
    H_inv = np.eye(3, dtype=np.float64)
    ix0, iy0 = ox - 20, oy - 20

    # clean centered 22x22 side mask -> passes
    good = np.zeros((80, 80), bool)
    good[29:51, 29:51] = True
    assert bricks._good_side_mask(good, top_crop, H_inv, ix0, iy0, 40.0, 40.0, 40.0)

    # touches patch edge (merged with neighbour) -> rejected
    clipped = good.copy()
    clipped[29:51, 0:51] = True
    assert not bricks._good_side_mask(
        clipped, top_crop, H_inv, ix0, iy0, 40.0, 40.0, 40.0
    )

    # oversized wrong neighbour (> 4x projected area) -> rejected
    huge = np.zeros((80, 80), bool)
    huge[5:75, 5:75] = True
    assert not bricks._good_side_mask(huge, top_crop, H_inv, ix0, iy0, 40.0, 40.0, 40.0)

    # far from projected centre -> rejected
    shifted = np.zeros((80, 80), bool)
    shifted[55:75, 55:75] = True
    assert not bricks._good_side_mask(
        shifted, top_crop, H_inv, ix0, iy0, 40.0, 40.0, 40.0
    )


@pytest.mark.parametrize("fake_sheet", [_fake_sheet, _fake_sheet_a3])
def test_side_view_finds_the_same_brick_on_every_sheet(monkeypatch, fake_sheet):
    # the side photo is the same flat photo, so every top brick must be found
    # at its own place: a wrong corner of the brick area would shift it
    photo = fake_sheet()
    monkeypatch.setattr(
        bricks, "brick_masks", lambda area, model=None: _red_pixels(area)
    )
    tops = bricks_on_sheet(photo)
    projected = []
    monkeypatch.setattr(bricks, "load_yolo", lambda model=None: _NoMasks())
    monkeypatch.setattr(
        bricks,
        "_good_side_mask",
        lambda mask, crop, H, ix0, iy0, tx, ty, span: projected.append(
            (ix0 + tx, iy0 + ty)
        ),
    )
    bricks.side_brick_crops(photo, tops)

    centres = [np.argwhere(m).mean(axis=0)[::-1] for m in _red_pixels(photo)]
    assert len(centres) == 2
    assert np.allclose(sorted(projected), sorted(map(tuple, centres)), atol=2)


class _NoMasks:
    """A YOLO that finds nothing: side_brick_crops then uses brick_mask."""

    def predict(self, *args, **kwargs):
        from types import SimpleNamespace

        return [SimpleNamespace(masks=None)]


def test_yolo_sees_bricks_as_big_as_in_training_on_every_sheet():
    from legorec.segment.sheet import AREAS_MM, PX_PER_MM

    for x0, x1, y0, y1 in AREAS_MM.values():
        long_mm = max(x1 - x0, y1 - y0)
        area = np.zeros(((y1 - y0) * PX_PER_MM, (x1 - x0) * PX_PER_MM, 3), np.uint8)
        imgsz = bricks._imgsz_for(area)
        assert imgsz % 32 == 0
        assert imgsz / long_mm == pytest.approx(768 / 155, rel=0.03)
    assert bricks._imgsz_for(np.zeros((1240, 1080, 3), np.uint8)) == 768  # v2


def test_touching_flags_detects_adjacent_bricks_only():
    left = np.zeros((60, 60), bool)
    left[10:30, 10:25] = True
    right = np.zeros((60, 60), bool)
    right[10:30, 26:40] = True  # 1 px gap along a 20 px edge -> touching
    far = np.zeros((60, 60), bool)
    far[42:55, 42:55] = True  # isolated

    assert bricks._touching_flags([left, right, far]) == [True, True, False]
    assert bricks._touching_flags([far]) == [False]


def _fake_yolo_result(mask_arrays):
    """Minimal stand-in for an Ultralytics predict() result with .masks.data."""
    from types import SimpleNamespace

    tensors = [
        SimpleNamespace(cpu=lambda a=arr: SimpleNamespace(numpy=lambda a=a: a))
        for arr in mask_arrays
    ]
    if not tensors:
        return SimpleNamespace(masks=None)

    class _Masks(list):
        @property
        def data(self):
            return self

    return SimpleNamespace(masks=_Masks(tensors))


def test_side_brick_crops_projects_matches_and_falls_back(monkeypatch):
    import cv2

    from legorec.segment.bricks import side_brick_crops

    top_sheet = _fake_sheet()
    monkeypatch.setattr(
        bricks, "brick_masks", lambda area, model=None: _red_pixels(area)
    )
    top_crops = bricks_on_sheet(top_sheet)

    # slight perspective tilt as a synthetic angled photo
    h, w = top_sheet.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[40, 20], [w - 40, 30], [w - 10, h - 10], [10, h - 20]])
    side_sheet = cv2.warpPerspective(
        top_sheet,
        cv2.getPerspectiveTransform(src, dst),
        (w, h),
        borderValue=(255, 255, 255),
    )

    def fake_predict(canvases, **kwargs):
        results = []
        for bgr in canvases:
            red = ((bgr[..., 2] > 150) & (bgr[..., 0] < 100)).astype(np.float32)
            decoy = np.zeros_like(red)
            decoy[5:20, 5:20] = 1.0  # corner decoy must lose to projected red brick
            results.append(_fake_yolo_result([decoy, red]))
        return results

    from types import SimpleNamespace

    monkeypatch.setattr(
        bricks, "load_yolo", lambda model=None: SimpleNamespace(predict=fake_predict)
    )
    side_crops = side_brick_crops(side_sheet, top_crops)
    assert len(side_crops) == 2
    assert all(c.mask.any() and c.image[c.mask][:, 0].mean() > 150 for c in side_crops)

    # no YOLO masks -> brick_mask fallback still finds the brick
    monkeypatch.setattr(
        bricks,
        "load_yolo",
        lambda model=None: SimpleNamespace(
            predict=lambda cs, **kw: [_fake_yolo_result([]) for _ in cs]
        ),
    )
    fallback = side_brick_crops(side_sheet, top_crops)
    assert len(fallback) == 2 and all(c.mask.any() for c in fallback)

    assert side_brick_crops(side_sheet, []) == []
    with pytest.raises(ValueError, match="3 ArUco markers"):
        side_brick_crops(np.full((300, 300, 3), 255, np.uint8), top_crops)


def test_find_bricks_format_label_and_grey_card_fallback(monkeypatch):
    import importlib.util

    from legorec.colour import ColourMatch
    from legorec.paths import REPO_ROOT
    from legorec.pipeline import FoundBrick
    from legorec.types import BrickCrop

    spec = importlib.util.spec_from_file_location(
        "find_bricks_cli", REPO_ROOT / "scripts" / "find_bricks.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    colour = ColourMatch(colour_id=4, name="Red", delta_e=2.1, confidence=0.85)
    assert mod.format_label("3001", 0.91, colour) == "3001 91% Red 85%"
    assert mod.format_label("3001", 0.91, None) == "3001 91%"
    assert mod.format_label(None, None, colour) == "Red 85%"

    crop = BrickCrop(
        np.zeros((10, 10, 3), np.uint8), np.ones((10, 10), bool), (0, 0, 10, 10)
    )
    calls = []

    def fake_find_and_name(photo, clf, brick_model, palette=None, side_photo=None):
        calls.append(palette)
        if palette is not None:
            raise ValueError("grey card clipped")
        return [FoundBrick(crop=crop, part="3004", confidence=0.8, colour=None)]

    monkeypatch.setattr(mod, "find_and_name", fake_find_and_name)
    crops, labels = mod.run_on_photo(
        np.zeros((10, 10, 3), np.uint8),
        classifier=object(),
        brick_model=None,
        palette=object(),
    )
    assert len(calls) == 2 and calls[1] is None
    assert crops == [crop] and labels == ["3004 80%"]
