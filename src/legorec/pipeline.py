"""The whole pipeline on one photo of the capture sheet. Start reading here.

    import cv2
    from legorec.pipeline import find_and_name

    for brick in find_and_name(cv2.imread("IMG_8844.jpg")):
        print(brick.part, f"{brick.confidence:.0%}", brick.crop.bbox)

The steps, each in its own module:

    1. warp the sheet flat with its 4 ArUco markers   legorec.segment.sheet
    2. find every brick (YOLO, one class "brick")     legorec.segment.bricks
    3. name its part: a CNN on the grey crop, plus    legorec.shape.classifier
       the size of the brick in mm (size prior) or,
       with a side photo, its exact outlines          legorec.shape.outlines
    4. its colour: white balance with the grey card,  legorec.colour
       then the nearest LEGO colour (if a palette
       is given)
    5. inventory: count per part and colour           legorec.inventory
       (count_bricks on what find_and_name returns)
    6. "what can I build?"                             planned: add it here

scripts/find_bricks.py runs this on photos and draws the result.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from legorec.colour import ColourMatch, name_colours, sheet_gains
from legorec.segment import bricks_on_sheet
from legorec.segment.bricks import side_brick_crops
from legorec.shape.outlines import outline_scores
from legorec.types import BrickCrop


@dataclass
class FoundBrick:
    """One brick on the sheet and what the pipeline says about it."""

    crop: BrickCrop  # image, mask, bbox in pixels of the warped sheet (8 px/mm)
    part: str  # part number, e.g. "3001"
    confidence: float  # softmax probability of `part` (not calibrated yet)
    colour: ColourMatch | None = None  # None if no palette was given


_default_classifier = None  # loaded on the first call without a classifier


def find_and_name(
    photo: np.ndarray,
    classifier=None,
    brick_model=None,
    palette=None,
    side_photo: np.ndarray | Sequence[np.ndarray] | None = None,
) -> list[FoundBrick]:
    """Sheet photo (BGR, as cv2.imread gives it) -> one FoundBrick per brick.

    classifier: a legorec.shape.classifier.ShapeClassifier; default the team's
        model (models/shape.pt) with the size prior, loaded once.
    brick_model: the YOLO model file; default models/bricks_yolo.pt.
    palette: a legorec.colour.Palette; with it every brick also gets a
        colour (step 4). The grey card position must be set
        (legorec.colour.white_balance.GREY_CARD_MM).
    side_photo: optional angled photo (or sequence of angled photos from
        different sides, ~45-55 deg) of the same stationary bricks on the
        sheet, taken with the same lens and not cropped. Each brick is matched
        via the sheet homography, all valid side views are fused in the shape
        CNN, and the exact outlines of every part in all photos replace the
        size prior (if the classifier has one).

    Raises ValueError if fewer than 3 markers are found or a photo is None
    (cv2.imread could not read the file).
    """
    if classifier is None:
        classifier = _team_classifier()
    crops = bricks_on_sheet(photo, brick_model)  # steps 1 and 2
    side_photos = (
        []
        if side_photo is None
        else ([side_photo] if isinstance(side_photo, np.ndarray) else list(side_photo))
    )
    if side_photos:
        side_views = [side_brick_crops(sp, crops, brick_model) for sp in side_photos]
        outlines = None
        if classifier.size_prior is not None:
            outlines = outline_scores(
                photo, side_photos, crops, side_views, classifier.parts
            )
        parts = classifier.predict_multiview(crops, side_views, outlines=outlines)
    else:
        parts = classifier.predict(crops)  # step 3
    if palette is None:
        colours = [None] * len(crops)
    else:
        colours = name_colours(crops, palette, sheet_gains(photo))  # step 4
    return [
        FoundBrick(crop, part, conf, colour)
        for crop, (part, conf), colour in zip(crops, parts, colours)
    ]


def _team_classifier():
    global _default_classifier
    if _default_classifier is None:
        from legorec.shape.classifier import load_classifier  # needs torch

        _default_classifier = load_classifier()
    return _default_classifier
