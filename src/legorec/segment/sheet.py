"""The capture sheet (template v2, v3 or v3 A3): find the ArUco markers and warp the
coloured brick area to a flat, top-down image at PX_PER_MM pixels per mm.

Template v2 has 4 corner markers (IDs 0-3); template v3 keeps the same 4
corners and adds 3 edge markers (IDs 4-6) around a maximized brick area
(195 x 155 mm, +44 % vs v2) with 5 mm petrol bleed
(`docs/capture_template_v3_a4.pdf`). If any of IDs 4-6 is found, v3 layout is
selected automatically while old v2 photos keep working as before.
The A3 sheet (`docs/capture_template_v3_a3.pdf`) has its own 10 markers
(IDs 10-19) around a 300 x 207 mm brick area.

On the warped image every brick has its real size: 8 pixels are 1 mm. The
bricks themselves are found by YOLO (legorec.segment.bricks).

The colour-threshold finder used before YOLO (find_bricks) is in the Git tag
v1-legacy.
"""

import cv2
import numpy as np

PX_PER_MM = 8
# centres of the markers on template v2 in mm, relative to marker 0
MARKERS_MM = {0: (0, 0), 1: (247, 0), 2: (247, 160), 3: (0, 160)}
MARKER_SIZE_MM = 30  # printed side length of corner markers (v2 & v3)
# brick area relative to marker 0 in mm: x from, x to, y from, y to
AREA_MM = (25, 160, 15, 170)

# template v3: same 4 corners + 3 edge markers around a maximized brick area
MARKERS_V3_MM = {
    **MARKERS_MM,
    4: (0, 80),
    5: (182, -7),
    6: (247, 114),
}
# template v3 in A3: other IDs, so the two sheets cannot be mixed up
MARKERS_A3_MM = {
    10: (0, 0),
    11: (376, 0),
    12: (376, 253),
    13: (0, 253),
    14: (108, 0),
    15: (376, 200),
    16: (108, 253),
    17: (0, 166),
    18: (248, 0),
    19: (248, 253),
}
MARKER_SIZES_MM = {0: 30, 1: 30, 2: 30, 3: 30, 4: 26, 5: 22, 6: 26}
MARKER_SIZES_MM |= dict.fromkeys(MARKERS_A3_MM, 24)
AREA_MM_V3 = (25, 220, 15, 170)
AREA_MM_A3 = (23, 323, 23, 230)

A3 = "a3"  # template of the A3 sheet, next to 2 and 3 (both A4)
AREAS_MM = {2: AREA_MM, 3: AREA_MM_V3, A3: AREA_MM_A3}

_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
_DETECTOR = cv2.aruco.ArucoDetector(_DICT, cv2.aruco.DetectorParameters())


def _make_relaxed_detector():
    params = cv2.aruco.DetectorParameters()
    params.minMarkerPerimeterRate = 0.01
    params.polygonalApproxAccuracyRate = 0.08
    params.adaptiveThreshWinSizeMin = 3
    params.adaptiveThreshWinSizeMax = 53
    params.adaptiveThreshWinSizeStep = 4
    params.perspectiveRemoveIgnoredMarginPerCell = 0.2
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(_DICT, params)


_RELAXED_DETECTOR = _make_relaxed_detector()


def _detect_markers(photo):
    """Return {marker_id: corners (4x2)} of one sheet: A4 (v2/v3) or A3.

    A photo shows one sheet, so only the IDs of the sheet with more markers
    count: a pattern misread as a marker of the other sheet is ignored.

    Falls back to unsharp + CLAHE with relaxed detector thresholds when fewer
    than 3 markers are found on the raw image (helps on blurry far markers in
    angled --side photos).
    """

    def run(detector, img):
        corners, ids, _ = detector.detectMarkers(img)
        if ids is None:
            return {}
        found = {int(i): c[0] for c, i in zip(corners, ids.flatten())}
        a4, a3 = (
            {i: c for i, c in found.items() if i in markers}
            for markers in (MARKERS_V3_MM, MARKERS_A3_MM)
        )
        return a3 if len(a3) > len(a4) else a4

    detected = run(_DETECTOR, photo)
    if len(detected) >= 3:
        return detected

    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    sharp = cv2.addWeighted(gray, 1.8, cv2.GaussianBlur(gray, (0, 0), 2.0), -0.8, 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(sharp)
    relaxed = run(_RELAXED_DETECTOR, clahe)
    return relaxed if len(relaxed) > len(detected) else detected


def marker_points(photo) -> tuple[np.ndarray, np.ndarray, int | str] | None:
    """(marker corners in mm, the same in photo pixels, template), or None.

    4 corners per marker, relative to the centre of marker 0 (A3: 10). None
    means fewer than 3 markers were found. template is a key of AREAS_MM.
    Raises ValueError if `photo` is None (cv2.imread could not read the file).
    """
    if photo is None:
        raise ValueError("no image: cv2.imread could not read the file")
    detected = _detect_markers(photo)
    if len(detected) < 3:
        return None
    if max(detected) >= min(MARKERS_A3_MM):
        version, markers_mm = A3, MARKERS_A3_MM
    else:
        version, markers_mm = 3 if max(detected) >= 4 else 2, MARKERS_V3_MM
    square = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) / 2
    wanted = [
        np.add(markers_mm[i], MARKER_SIZES_MM[i] * square) for i in sorted(detected)
    ]
    seen = [detected[i] for i in sorted(detected)]
    return np.concatenate(wanted), np.concatenate(seen), version


def sheet_info(photo, px_per_mm=PX_PER_MM) -> tuple[np.ndarray, int | str] | None:
    """Find sheet markers and return (homography, template), or None.

    template is a key of AREAS_MM: A3 for the A3 markers (IDs 10-19), 3 when
    any v3 marker (IDs 4-6) is detected, else 2.
    Uses the 4 marker centres on a full v2 sheet (matching earlier v2 warps
    exactly), and all detected marker corners otherwise (3-marker fallback or
    v3 sheets with up to 10 markers / 40 corners).
    Raises ValueError if `photo` is None (cv2.imread could not read the file).
    """
    found = marker_points(photo)
    if found is None:
        return None
    wanted, seen, version = found
    if version == 2 and len(seen) == 16:  # the 4 centres
        wanted, seen = (p.reshape(4, 4, 2).mean(axis=1) for p in (wanted, seen))
    H, _ = cv2.findHomography(seen.astype(np.float64), wanted * px_per_mm)
    return (H, version) if H is not None else None


def brick_area(photo, px_per_mm=PX_PER_MM):
    """Return the brick area of a BGR photo, warped flat, or None.

    The markers tell which template it is and so which area (AREAS_MM). None
    means fewer than 3 markers were found. Raises ValueError if `photo` is None
    (cv2.imread could not read the file).
    """
    info = sheet_info(photo, px_per_mm)
    if info is None:
        return None
    H, version = info
    return warp_with(photo, H, AREAS_MM[version], px_per_mm)


def sheet_homography(photo, px_per_mm=PX_PER_MM):
    """Find the ArUco markers and return the homography to sheet pixels, or None.

    Raises ValueError if `photo` is None (cv2.imread could not read the file).
    """
    info = sheet_info(photo, px_per_mm)
    return None if info is None else info[0]


def warp_with(photo, H, region_mm, px_per_mm=PX_PER_MM):
    """Warp one rectangle of the sheet using a homography from sheet_homography."""
    x0, x1, y0, y1 = region_mm
    shift = np.array(
        [[1, 0, -x0 * px_per_mm], [0, 1, -y0 * px_per_mm], [0, 0, 1]], np.float64
    )
    size = (round((x1 - x0) * px_per_mm), round((y1 - y0) * px_per_mm))
    return cv2.warpPerspective(photo, shift @ H, size)


def warp_region(photo, region_mm, px_per_mm=PX_PER_MM):
    """Any rectangle of the sheet, warped flat, or None.

    region_mm: x from, x to, y from, y to in mm relative to marker 0, like
    AREA_MM. Used for the brick area and for the grey card (legorec.colour).
    None means fewer than 3 markers were found.
    """
    H = sheet_homography(photo, px_per_mm)
    return None if H is None else warp_with(photo, H, region_mm, px_per_mm)
