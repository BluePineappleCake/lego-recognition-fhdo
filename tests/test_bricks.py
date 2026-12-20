import numpy as np
import pytest
from test_segment import _fake_sheet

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


def test_side_brick_crops_projects_matches_and_falls_back(monkeypatch):
    import types

    import cv2

    from legorec.segment.bricks import side_brick_crops

    top_sheet = _fake_sheet()
    monkeypatch.setattr(
        bricks, "brick_masks", lambda area, model=None: _red_pixels(area)
    )
    top_crops = bricks_on_sheet(top_sheet)
    assert len(top_crops) == 2

    # Mild perspective tilt as a synthetic angled side view
    h, w = top_sheet.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[40, 20], [w - 40, 30], [w - 10, h - 10], [10, h - 20]])
    side_sheet = cv2.warpPerspective(
        top_sheet,
        cv2.getPerspectiveTransform(src, dst),
        (w, h),
        borderValue=(255, 255, 255),
    )

    class _FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def cpu(self):
            return self

        def numpy(self):
            return self._arr

    class _FakeMasks:
        def __init__(self, data):
            self.data = data

        def __len__(self):
            return len(self.data)

    class _FakeYOLO:
        def __init__(self, return_masks: bool):
            self.return_masks = return_masks

        def predict(self, canvases, **kwargs):
            out = []
            for bgr in canvases:
                if not self.return_masks:
                    out.append(types.SimpleNamespace(masks=None))
                    continue
                # Two candidate masks: the true red brick + a decoy in the corner
                red = (bgr[..., 2] > 150) & (bgr[..., 0] < 100)
                decoy = np.zeros_like(red)
                decoy[5:20, 5:20] = True
                data = [
                    _FakeTensor(decoy.astype(np.float32)),
                    _FakeTensor(red.astype(np.float32)),
                ]
                out.append(types.SimpleNamespace(masks=_FakeMasks(data)))
            return out

    # 1. Selects the projected red brick mask over the decoy
    monkeypatch.setattr(bricks, "load_yolo", lambda model=None: _FakeYOLO(True))
    side_crops = side_brick_crops(side_sheet, top_crops)
    assert len(side_crops) == 2
    for sc in side_crops:
        assert sc.image.shape[:2] == sc.mask.shape and sc.mask.any()
        # Mean RGB inside mask must be red (brick), not white paper decoy
        assert sc.image[sc.mask][:, 0].mean() > 150

    # 2. Falls back cleanly to brick_mask when YOLO returns no masks
    monkeypatch.setattr(bricks, "load_yolo", lambda model=None: _FakeYOLO(False))
    fallback_crops = side_brick_crops(side_sheet, top_crops)
    assert len(fallback_crops) == 2 and all(c.mask.any() for c in fallback_crops)

    # 3. Empty top_crops -> empty list; missing markers -> clear ValueError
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
