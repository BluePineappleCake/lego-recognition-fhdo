"""The colour of one brick: one Lab value from the pixels of its mask.

Not every pixel of the mask shows the brick's colour:

- the edge of the mask often holds a bit of background or the dark side of
  the brick -> the mask is shrunk by ERODE_MM first;
- overexposed pixels (shine on the studs) are white, whatever the colour;
- stud shadows are darker, highlights brighter -> only the pixels between
  the LOW and HIGH quantile of brightness count.

From the rest we take the median per channel in white-balanced linear RGB
and convert it to Lab.
"""

import cv2
import numpy as np

from legorec.colour.lab import linear_to_lab
from legorec.colour.white_balance import CLIPPED, apply_gains
from legorec.segment.sheet import PX_PER_MM
from legorec.types import BrickCrop

ERODE_MM = 1.0  # shrink the mask by this much on every side
LOW, HIGH = 0.10, 0.90  # brightness quantiles kept
MIN_PIXELS = 30  # below this, a cleaning step is skipped
MAX_CLIPPED = 0.25  # more overexposed pixels than this: the brick is, not a shine


def colour_pixels(crop: BrickCrop, px_per_mm: float = PX_PER_MM) -> np.ndarray:
    """The RGB pixels (N, 3, uint8) of the crop that show the brick's colour."""
    mask = crop.mask.astype(bool)
    r = round(ERODE_MM * px_per_mm)
    if r > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        inner = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
        if inner.sum() >= MIN_PIXELS:  # a tiny brick keeps its whole mask
            mask = inner
    pixels = crop.image[mask]
    if len(pixels) == 0:
        return pixels
    clipped = (pixels >= CLIPPED).any(axis=1)
    # Reflections are small. If most of the brick is clipped, the brick itself
    # is too bright for the photo (a white brick): dropping those pixels would
    # leave only its shadows, so keep them.
    if clipped.mean() <= MAX_CLIPPED and (~clipped).sum() >= MIN_PIXELS:
        pixels = pixels[~clipped]
    return pixels


def brick_lab(crop: BrickCrop, gains=None, px_per_mm: float = PX_PER_MM):
    """Lab colour (3,) of the brick in the crop.

    gains: from legorec.colour.white_balance (None: no white balance).
    Raises ValueError if the mask is empty.
    """
    pixels = colour_pixels(crop, px_per_mm)
    if len(pixels) == 0:
        raise ValueError("empty brick mask")
    linear = apply_gains(pixels, gains)
    brightness = linear @ np.array([0.2126, 0.7152, 0.0722])  # Y of sRGB
    lo, hi = np.quantile(brightness, [LOW, HIGH])
    kept = linear[(brightness >= lo) & (brightness <= hi)]
    if len(kept) < MIN_PIXELS:
        kept = linear
    return linear_to_lab(np.median(kept, axis=0))
