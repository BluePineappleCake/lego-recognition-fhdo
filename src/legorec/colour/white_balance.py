"""White balance with the grey card on the capture sheet.

The grey card reflects the same share of red, green and blue light (it is
neutral) and a known share of all light (CARD_REFLECTANCE, 18 % for a
standard grey card). In a photo it looks warm under a warm lamp, cold in
shade, dark when the photo is dark. Per channel we find the factor (gain)
that turns its measured colour back into that known grey. The same gains,
applied to a brick, remove the lamp colour and the exposure from it, so its
Lab colour can be compared with LEGO colours measured on other photos.

    gains = sheet_gains(photo)         # BGR photo of the sheet -> 3 gains
    linear = apply_gains(rgb8, gains)  # any RGB pixels -> balanced linear RGB

Everything is in linear RGB (legorec.colour.lab): light adds up there.
"""

import cv2
import numpy as np

from legorec.colour.lab import srgb_to_linear
from legorec.segment.sheet import PX_PER_MM, warp_region

# TODO(Togzhan): measure where the grey card is on the printed sheet
# (template v2): x from, x to, y from, y to in mm relative to the centre of
# marker 0, like AREA_MM in legorec.segment.sheet. Take a rectangle a few mm
# *inside* the card, so its edges and the paper are not in it. Check it with
# `python scripts/show_grey_card.py <photo>`.
GREY_CARD_MM: tuple[float, float, float, float] | None = (175.0, 219.0, 35.0, 111.0)

CARD_REFLECTANCE = 0.18  # share of light the card reflects; check its datasheet
CLIPPED = 250  # 8-bit value from which a pixel counts as overexposed


def grey_card(photo: np.ndarray, region_mm=None) -> np.ndarray | None:
    """BGR sheet photo -> the grey card, warped flat, as RGB; or None.

    None if the 4 markers are not found. Raises if GREY_CARD_MM is not set.
    """
    region_mm = region_mm or GREY_CARD_MM
    if region_mm is None:
        raise ValueError(
            "GREY_CARD_MM is not set yet: measure the grey card on the sheet "
            "(legorec/colour/white_balance.py)"
        )
    card = warp_region(photo, region_mm, PX_PER_MM)
    return None if card is None else cv2.cvtColor(card, cv2.COLOR_BGR2RGB)


def card_gains(card_rgb: np.ndarray, reflectance: float = CARD_REFLECTANCE):
    """RGB pixels of the grey card -> gains (3,) for linear RGB.

    Median, not mean: a speck of dust or a reflection does not move it.
    Raises ValueError if the card is overexposed or almost black.
    """
    pixels = np.asarray(card_rgb).reshape(-1, 3)
    if (pixels >= CLIPPED).any(axis=1).mean() > 0.5:
        raise ValueError("grey card overexposed: the photo is too bright")
    measured = np.median(srgb_to_linear(pixels), axis=0)
    if measured.min() < 1e-3:
        raise ValueError("grey card almost black: the photo is too dark")
    return reflectance / measured


def sheet_gains(photo: np.ndarray, region_mm=None) -> np.ndarray:
    """BGR sheet photo -> gains from its grey card.

    Raises ValueError if the markers are not found or the card is unusable.
    """
    card = grey_card(photo, region_mm)
    if card is None:
        raise ValueError("not all 4 ArUco markers found: is this a photo of the sheet?")
    return card_gains(card)


def apply_gains(rgb8: np.ndarray, gains) -> np.ndarray:
    """8-bit RGB (..., 3) -> white-balanced linear RGB (float64, may exceed 1).

    gains None: no white balance, only the gamma is removed.
    """
    linear = srgb_to_linear(rgb8)
    return linear if gains is None else linear * np.asarray(gains, np.float64)
