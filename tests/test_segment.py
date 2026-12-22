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


def _fake_sheet_v3():
    """A flat template v3 sheet: 7 markers (IDs 0-6), 195x155 mm brick area."""
    from legorec.segment.sheet import AREA_MM_V3, MARKER_SIZES_MM, MARKERS_V3_MM

    photo = np.full(
        ((160 + 2 * OFFSET) * SCALE, (247 + 2 * OFFSET) * SCALE, 3), 255, np.uint8
    )
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, (mx, my) in MARKERS_V3_MM.items():
        side = MARKER_SIZES_MM[i] * SCALE
        cx, cy = (mx + OFFSET) * SCALE, (my + OFFSET) * SCALE
        marker = cv2.cvtColor(
            cv2.aruco.generateImageMarker(aruco, i, side), cv2.COLOR_GRAY2BGR
        )
        photo[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2] = marker
    x0, x1, y0, y1 = ((v + OFFSET) * SCALE for v in AREA_MM_V3)
    photo[y0:y1, x0:x1] = (160, 90, 30)
    photo[y0 + 60 : y0 + 120, x0 + 60 : x0 + 180] = (40, 40, 200)  # brick at (40, 30)
    photo[y0 + 250 : y0 + 310, x0 + 480 : x0 + 540] = (
        40,
        40,
        200,
    )  # far right (170, 93)
    return photo


def test_v3_sheet_auto_detected_and_survives_missing_markers():
    from legorec.segment.sheet import (
        AREA_MM_V3,
        MARKER_SIZES_MM,
        MARKERS_V3_MM,
        sheet_info,
    )

    photo = _fake_sheet_v3()
    px = 4
    info = sheet_info(photo, px_per_mm=px)
    assert info is not None and info[1] == 3

    area = brick_area(photo, px_per_mm=px)
    x0, x1, y0, y1 = AREA_MM_V3
    assert area.shape == ((y1 - y0) * px, (x1 - x0) * px, 3)
    assert np.allclose(area[30 * px, 40 * px].astype(int), (40, 40, 200), atol=30)
    assert np.allclose(area[93 * px, 170 * px].astype(int), (40, 40, 200), atol=30)

    # Erase 3 of the 7 markers (including 3 corners!) -> remaining 4 still warp cleanly
    for mid in (0, 1, 2):
        mx, my = MARKERS_V3_MM[mid]
        half = (MARKER_SIZES_MM[mid] // 2 + 4) * SCALE
        cx, cy = (mx + OFFSET) * SCALE, (my + OFFSET) * SCALE
        photo[cy - half : cy + half, cx - half : cx + half] = 255
    area_partial = brick_area(photo, px_per_mm=px)
    assert area_partial is not None
    assert area_partial.shape == area.shape
    assert np.allclose(
        area_partial[30 * px, 40 * px].astype(int), (40, 40, 200), atol=30
    )


def _fake_sheet_a3():
    """A flat A3 sheet: 10 markers (IDs 10-19), 300x207 mm brick area."""
    from legorec.segment.sheet import AREA_MM_A3, MARKER_SIZES_MM, MARKERS_A3_MM

    photo = np.full(
        ((253 + 2 * OFFSET) * SCALE, (376 + 2 * OFFSET) * SCALE, 3), 255, np.uint8
    )
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, (mx, my) in MARKERS_A3_MM.items():
        side = MARKER_SIZES_MM[i] * SCALE
        cx, cy = (mx + OFFSET) * SCALE, (my + OFFSET) * SCALE
        marker = cv2.cvtColor(
            cv2.aruco.generateImageMarker(aruco, i, side), cv2.COLOR_GRAY2BGR
        )
        photo[cy - side // 2 : cy + side // 2, cx - side // 2 : cx + side // 2] = marker
    x0, x1, y0, y1 = ((v + OFFSET) * SCALE for v in AREA_MM_A3)
    photo[y0:y1, x0:x1] = (160, 90, 30)
    photo[y0 + 60 : y0 + 120, x0 + 60 : x0 + 180] = (40, 40, 200)  # brick at (40, 30)
    photo[y0 + 540 : y0 + 600, x0 + 780 : x0 + 840] = (40, 40, 200)  # at (270, 190)
    return photo


def test_a3_sheet_is_detected_and_survives_missing_markers():
    from legorec.segment.sheet import A3, AREA_MM_A3, MARKERS_A3_MM, sheet_info

    photo = _fake_sheet_a3()
    px = 4
    for erased in ((), (10, 11, 12, 13, 14, 18, 16)):  # then only 3 are left
        for i in erased:
            mx, my = MARKERS_A3_MM[i]
            cx, cy = (mx + OFFSET) * SCALE, (my + OFFSET) * SCALE
            photo[cy - 45 : cy + 45, cx - 45 : cx + 45] = 255
        assert sheet_info(photo, px)[1] == A3
        area = brick_area(photo, px_per_mm=px)
        x0, x1, y0, y1 = AREA_MM_A3
        assert area.shape == ((y1 - y0) * px, (x1 - x0) * px, 3)
        for x_mm, y_mm in ((40, 30), (270, 190)):
            pixel = area[y_mm * px, x_mm * px].astype(int)
            assert np.allclose(pixel, (40, 40, 200), atol=30)


def test_a_stray_marker_of_the_other_sheet_is_ignored():
    from legorec.segment.sheet import sheet_info

    photo = _fake_sheet()
    clean, _ = sheet_info(photo)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    stray = cv2.aruco.generateImageMarker(aruco, 15, 60)
    photo[300:380, 300:380] = 255
    photo[310:370, 310:370] = stray[..., None]

    H, template = sheet_info(photo)
    assert template == 2
    assert np.allclose(H, clean)
