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

_DETECTOR = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
    cv2.aruco.DetectorParameters(),
)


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
    corners, ids, _ = _DETECTOR.detectMarkers(photo)
    if ids is None:
        return None
    detected = {
        int(i): c[0] for c, i in zip(corners, ids.flatten()) if int(i) in MARKERS_MM
    }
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
