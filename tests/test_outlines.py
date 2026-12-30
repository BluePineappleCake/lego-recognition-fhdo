import cv2
import numpy as np
import pytest

from legorec.segment.sheet import AREA_MM, MARKERS_MM, PX_PER_MM
from legorec.shape import outlines
from legorec.shape.outlines import outline_scores, sheet_cameras
from legorec.types import BrickCrop

SIZE = (1500, 2000)  # height, width of the fake photos
FOCAL_PX = 1500.0  # = 26 mm (35 mm equivalent)


def _box(long_mm, short_mm, height):
    x, y, z = np.meshgrid([0, long_mm], [0, short_mm], [0, height])
    return np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(float)


def _wedge():
    """Seen from above a 24 x 16 mm rectangle without its far right corner. The
    studs tell top from bottom: without them the left one is the right one
    turned over."""
    corners = [(0, 0), (24, 0), (24, 4), (8, 16), (0, 16)]
    studs = [(2, 2), (22, 2), (2, 14), (6, 14)]
    return np.array(
        [(x, y, z) for x, y in corners for z in (0, 3.2)]
        + [(x, y, 4.9) for x, y in studs],
        float,
    )


SHAPES = {
    "brick": _box(31.8, 15.8, 11.3),
    "plate": _box(31.8, 15.8, 4.9),
    "small": _box(7.8, 7.8, 11.3),
    "right": _wedge(),
    "left": _wedge() * [1, -1, 1],
}


def _camera(tilt_deg):
    """A camera 300 mm from the middle of the sheet, tilted by tilt_deg."""
    t = np.radians(tilt_deg)
    turn = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    shift = np.array([0, 0, 300.0]) - turn @ [120, 80, 0]
    K = np.array([[FOCAL_PX, 0, SIZE[1] / 2], [0, FOCAL_PX, SIZE[0] / 2], [0, 0, 1]])
    return outlines.Camera(K @ np.c_[turn, shift])


def _crop(points):
    """BrickCrop whose mask is the filled convex outline of the points."""
    points = np.round(points).astype(np.int32)
    x, y = points.min(axis=0) - 5
    w, h = points.max(axis=0) + 6 - (x, y)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(points - [x, y]), 1)
    return BrickCrop(np.zeros((h, w, 3), np.uint8), mask.astype(bool), (x, y, w, h))


@pytest.fixture
def scene(monkeypatch):
    """scene(part) -> (photo, side photo, top crop, side crop) of a part that
    lies turned by 25 degrees on a v2 sheet."""
    half = np.array([(-15, -15), (15, -15), (15, 15), (-15, 15)])
    corners = np.concatenate([np.add(c, half) for c in MARKERS_MM.values()])
    flat = np.c_[corners, np.zeros(16)]
    cameras = {0: _camera(5), 1: _camera(50)}  # the first pixel says which photo
    monkeypatch.setattr(
        outlines,
        "marker_points",
        lambda photo: (corners, cameras[photo.flat[0]].project(flat), 2),
    )
    monkeypatch.setattr(outlines, "_load_shapes", lambda: SHAPES)
    photos = [np.full((*SIZE, 3), i, np.uint8) for i in cameras]

    def lay(part):
        a = np.radians(25)
        turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        body = SHAPES[part] * [1, -1, -1]  # on the sheet y is down, up is -z
        body = np.c_[body[:, :2] @ turn.T + [90, 70], body[:, 2]]
        # the top crop comes from the warped brick area, the side crop does not
        to_sheet = np.linalg.inv(cameras[0].matrix[:, [0, 1, 3]])
        seen = cameras[0].project(body)
        on_sheet = cv2.perspectiveTransform(seen[None], to_sheet)[0]
        top = _crop((on_sheet - [AREA_MM[0], AREA_MM[2]]) * PX_PER_MM)
        return *photos, top, _crop(cameras[1].project(body))

    return lay


@pytest.mark.parametrize("part", ["brick", "plate", "right", "left"])
def test_side_photo_tells_brick_from_plate_and_left_from_right(scene, part):
    photo, side_photo, top, side = scene(part)
    parts = list(SHAPES)

    scores = outline_scores(photo, [side_photo], [top], [[side]], parts)

    assert parts[scores[0].argmax()] == part
    assert np.sort(scores[0])[-1] - np.sort(scores[0])[-2] > 1  # a clear answer


def test_camera_position_comes_from_the_markers_alone(scene):
    photo, side_photo, _, _ = scene("brick")

    top_camera, side_camera = sheet_cameras([photo, side_photo])

    above = np.array([[90.0, 70.0, -20.0]])  # a point 2 cm above the sheet
    assert np.allclose(top_camera.project(above), _camera(5).project(above), atol=3)
    assert np.allclose(side_camera.project(above), _camera(50).project(above), atol=3)


def test_bricks_without_side_view_and_unknown_parts(scene):
    photo, side_photo, top, side = scene("brick")
    parts = ["plate", "unknown", "brick", "small"]

    scores = outline_scores(photo, [side_photo], [top, top], [[None, side]], parts)

    assert np.isnan(scores[0]).all()
    assert scores[1].argmax() == 2
    assert scores[1, 3] < scores[1, 1] < scores[1, 2]

    nothing = outline_scores(photo, [side_photo], [top], [[None]], parts)
    assert np.isnan(nothing).all()


def test_the_shape_file_has_every_part_of_the_size_table():
    from legorec.shape.size_prior import SizePrior, physical_poses

    shapes = outlines._load_shapes()
    prior = SizePrior.load()
    assert set(shapes) == set(prior.poses)
    brick = np.ptp(shapes["3001"], axis=0)  # 2 x 4 brick with studs
    assert sorted(brick) == pytest.approx([11.2, 16, 32], abs=0.3)
    assert physical_poses(32, 16, 11.2)[0] == (32, 16, 11.2)
