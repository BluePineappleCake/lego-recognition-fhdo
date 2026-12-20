import cv2
import numpy as np

from legorec.segment import brick_area
from legorec.segment.sheet import AREA_MM, MARKERS_MM

SCALE = 3  # pixels per mm of the fake photo
OFFSET = 30  # mm of white paper around marker 0


def _fake_sheet():
    """A flat sheet: 4 markers, a blue brick area and two red bricks on it."""
    photo = np.full(
        ((160 + 2 * OFFSET) * SCALE, (247 + 2 * OFFSET) * SCALE, 3), 255, np.uint8
    )
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    side = 30 * SCALE
    for i, (mx, my) in MARKERS_MM.items():
        cx, cy = (mx + OFFSET) * SCALE, (my + OFFSET) * SCALE
        marker = cv2.cvtColor(
            cv2.aruco.generateImageMarker(aruco, i, side), cv2.COLOR_GRAY2BGR
        )
        photo[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2] = marker
    x0, x1, y0, y1 = ((v + OFFSET) * SCALE for v in AREA_MM)
    photo[y0:y1, x0:x1] = (160, 90, 30)  # blue area (BGR)
    photo[y0 + 60 : y0 + 120, x0 + 60 : x0 + 180] = (40, 40, 200)  # red brick
    photo[y0 + 250 : y0 + 310, x0 + 100 : x0 + 160] = (40, 40, 200)  # red brick
    return photo


def test_brick_area_has_the_size_of_the_area():
    area = brick_area(_fake_sheet(), px_per_mm=4)
    x0, x1, y0, y1 = AREA_MM
    assert area.shape == ((y1 - y0) * 4, (x1 - x0) * 4, 3)


def test_brick_area_shows_the_bricks_at_their_place_in_mm():
    """Not only the right size: the warp must cut out the brick area itself.
    In _fake_sheet the first red brick lies 20-40 mm down and 20-60 mm right
    of the corner of the area, the second 83-103 mm down, 33-53 mm right."""
    px_per_mm = 4
    area = brick_area(_fake_sheet(), px_per_mm=px_per_mm)
    red, blue = (40, 40, 200), (160, 90, 30)  # BGR

    def colour_at(x_mm, y_mm):
        return area[int(y_mm * px_per_mm), int(x_mm * px_per_mm)].astype(int)

    assert np.allclose(colour_at(40, 30), red, atol=30)  # first brick
    assert np.allclose(colour_at(43, 93), red, atol=30)  # second brick
    assert np.allclose(colour_at(10, 10), blue, atol=30)  # area, no brick
    assert np.allclose(colour_at(70, 30), blue, atol=30)  # right of the brick
    assert np.allclose(colour_at(133, 153), blue, atol=30)  # far corner


def test_no_markers_gives_none():
    assert brick_area(np.full((300, 300, 3), 255, np.uint8)) is None


def test_three_markers_still_warp_bricks_accurately():
    """Covering one marker (e.g. clipped at edge or blurry in an angled shot)
    falls back to the 12 corners of the remaining 3 markers."""
    photo = _fake_sheet()
    # Erase marker 1 (top-right)
    mx, my = MARKERS_MM[1]
    cx, cy = (mx + OFFSET) * SCALE, (my + OFFSET) * SCALE
    half = 20 * SCALE
    photo[cy - half : cy + half, cx - half : cx + half] = 255

    px_per_mm = 4
    area = brick_area(photo, px_per_mm=px_per_mm)
    assert area is not None
    red, blue = (40, 40, 200), (160, 90, 30)
    assert np.allclose(area[30 * px_per_mm, 40 * px_per_mm].astype(int), red, atol=30)
    assert np.allclose(area[93 * px_per_mm, 43 * px_per_mm].astype(int), red, atol=30)
    assert np.allclose(area[10 * px_per_mm, 10 * px_per_mm].astype(int), blue, atol=30)

    # Erase a second marker (only 2 left -> refused)
    mx2, my2 = MARKERS_MM[2]
    cx2, cy2 = (mx2 + OFFSET) * SCALE, (my2 + OFFSET) * SCALE
    photo[cy2 - half : cy2 + half, cx2 - half : cx2 + half] = 255
    assert brick_area(photo, px_per_mm=px_per_mm) is None


def test_blurry_low_contrast_markers_use_relaxed_fallback(monkeypatch):
    """When the default detector misses markers on a soft angled shot, the
    unsharp + CLAHE fallback still recovers the sheet homography."""
    from legorec.segment import sheet

    photo = _fake_sheet()
    # Force default detector to see nothing so the fallback path is exercised
    monkeypatch.setattr(
        sheet,
        "_DETECTOR",
        type("Empty", (), {"detectMarkers": lambda self, img: ([], None, [])})(),
    )
    area = brick_area(photo, px_per_mm=4)
    assert area is not None
    assert np.allclose(area[30 * 4, 40 * 4].astype(int), (40, 40, 200), atol=30)
