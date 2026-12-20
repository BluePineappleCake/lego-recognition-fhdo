"""The capture sheet (template v2): find the 4 ArUco markers and warp the
coloured brick area to a flat, top-down image at PX_PER_MM pixels per mm.

On that image every brick has its real size: 8 pixels are 1 mm. The bricks
themselves are found by YOLO (legorec.segment.bricks).

The colour-threshold finder used before YOLO (find_bricks) is in the Git tag
v1-legacy.
"""

import cv2
import numpy as np

PX_PER_MM = 8
# centres of the markers on the printed sheet in mm, relative to marker 0
MARKERS_MM = {0: (0, 0), 1: (247, 0), 2: (247, 160), 3: (0, 160)}
MARKER_SIZE_MM = 30  # printed side length of each ArUco marker (template v2)
# brick area relative to marker 0 in mm: x from, x to, y from, y to
AREA_MM = (25, 160, 15, 170)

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
    """Return {marker_id: corners (4x2)} for known sheet markers.

    Falls back to unsharp + CLAHE with relaxed detector thresholds when fewer
    than 3 markers are found on the raw image (helps on blurry far markers in
    angled --side photos).
    """

    def run(detector, img):
        corners, ids, _ = detector.detectMarkers(img)
        if ids is None:
            return {}
        return {
            int(i): c[0] for c, i in zip(corners, ids.flatten()) if int(i) in MARKERS_MM
        }

    detected = run(_DETECTOR, photo)
    if len(detected) >= 3:
        return detected

    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY) if photo.ndim == 3 else photo
    sharp = cv2.addWeighted(gray, 1.8, cv2.GaussianBlur(gray, (0, 0), 2.0), -0.8, 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(sharp)
    relaxed = run(_RELAXED_DETECTOR, clahe)
    return relaxed if len(relaxed) > len(detected) else detected


def brick_area(photo, px_per_mm=PX_PER_MM):
    """Return the brick area of a BGR photo, warped flat, or None.

    None means fewer than 3 markers were found. Raises ValueError if `photo`
    is None: cv2.imread returns None for a file it cannot read (a broken file;
    on Windows also a path with umlauts). Without this check OpenCV stops with
    an assertion that does not say what is wrong.
    """
    return warp_region(photo, AREA_MM, px_per_mm)


def sheet_homography(photo, px_per_mm=PX_PER_MM):
    """Find the ArUco markers and return the homography to sheet pixels, or None.

    Uses the 4 marker centres when all 4 markers are visible; if exactly 3
    markers are visible (e.g. one clipped at the frame edge or blurred in an
    angled view), falls back to the 12 detected marker corners (3 x 4).
    Raises ValueError if `photo` is None (cv2.imread could not read the file).
    """
    if photo is None:
        raise ValueError("no image: cv2.imread could not read the file")
    detected = _detect_markers(photo)
    if len(detected) == 4:
        seen = np.array(
            [detected[i].mean(axis=0) for i in sorted(detected)], np.float64
        )
        wanted = (
            np.array([MARKERS_MM[i] for i in sorted(detected)], np.float64) * px_per_mm
        )
        H, _ = cv2.findHomography(seen, wanted)
        return H
    if len(detected) < 3:
        return None

    half = MARKER_SIZE_MM / 2
    offsets = ((-half, -half), (half, -half), (half, half), (-half, half))
    seen, wanted = [], []
    for i in sorted(detected):
        cx, cy = MARKERS_MM[i]
        for pt, (dx, dy) in zip(detected[i], offsets):
            seen.append(pt)
            wanted.append([(cx + dx) * px_per_mm, (cy + dy) * px_per_mm])
    H, _ = cv2.findHomography(np.array(seen, np.float64), np.array(wanted, np.float64))
    return H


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
    None means fewer than 4 markers were found.
    """
    H = sheet_homography(photo, px_per_mm)
    return None if H is None else warp_with(photo, H, region_mm, px_per_mm)
