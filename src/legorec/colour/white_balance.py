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
from legorec.segment.sheet import A3, PX_PER_MM, sheet_info, warp_with

# Grey card on template v2 (x 170-224, y 30-116 mm relative to marker 0),
# inset by 5 mm on every side so its edges and the paper stay outside.
# Check on a new printout with `python scripts/show_grey_card.py <photo>`.
GREY_CARD_MM: tuple[float, float, float, float] | None = (175.0, 219.0, 35.0, 111.0)
# Blank white margin on template v2 (between markers 0 and 3), used to catch
# photos where the grey card was forgotten and the box shows only white paper.
PAPER_MM = (-10.0, 15.0, 35.0, 125.0)

# Template v3 (x 230-264, y 23-91 mm, inset by 5 mm; white strip between ID 0 and ID 4)
GREY_CARD_MM_V3 = (235.0, 259.0, 28.0, 86.0)
PAPER_MM_V3 = (-10.0, 15.0, 22.0, 60.0)

# Template v3 A3 (x 337-388, y 26-153 mm, inset by 5 mm; white between ID 10
# and the ruler)
GREY_CARD_MM_A3 = (342.0, 383.0, 31.0, 148.0)
PAPER_MM_A3 = (-10.0, 15.0, 15.0, 29.0)

CARD_REFLECTANCE = 0.18  # share of light the card reflects; check its datasheet
CLIPPED = 250  # 8-bit value from which a pixel counts as overexposed
MAX_CARD_TO_PAPER = 0.5  # an 18 % grey card is much darker than the white sheet
_LUMA = np.array([0.2126, 0.7152, 0.0722])


def _card_region(region_mm, version: int | str):
    if region_mm is not None:
        return region_mm
    if GREY_CARD_MM is None:
        raise ValueError(
            "GREY_CARD_MM is not set yet: measure the grey card on the sheet "
            "(legorec/colour/white_balance.py)"
        )
    return {2: GREY_CARD_MM, 3: GREY_CARD_MM_V3, A3: GREY_CARD_MM_A3}[version]


def grey_card(photo: np.ndarray, region_mm=None) -> np.ndarray | None:
    """BGR sheet photo -> the grey card, warped flat, as RGB; or None.

    None if fewer than 3 markers are found. The markers tell which
    template it is and so where the card is. Raises if GREY_CARD_MM is not set.
    """
    if region_mm is None and GREY_CARD_MM is None:
        raise ValueError(
            "GREY_CARD_MM is not set yet: measure the grey card on the sheet "
            "(legorec/colour/white_balance.py)"
        )
    info = sheet_info(photo, PX_PER_MM)
    if info is None:
        return None
    H, version = info
    card = warp_with(photo, H, _card_region(region_mm, version), PX_PER_MM)
    return cv2.cvtColor(card, cv2.COLOR_BGR2RGB)


def card_gains(
    card_rgb: np.ndarray,
    reflectance: float = CARD_REFLECTANCE,
    paper_rgb: np.ndarray | None = None,
):
    """RGB pixels of the grey card -> gains (3,) for linear RGB.

    Median, not mean: a speck of dust or a reflection does not move it.
    If paper_rgb (blank white sheet margin) is given, refuses a card region
    that is almost as bright as the white paper (missing grey card).
    Raises ValueError if the card is missing, overexposed or almost black.
    """
    pixels = np.asarray(card_rgb).reshape(-1, 3)
    if (pixels >= CLIPPED).any(axis=1).mean() > 0.5:
        raise ValueError("grey card overexposed: the photo is too bright")
    measured = np.median(srgb_to_linear(pixels), axis=0)
    if measured.min() < 1e-3:
        raise ValueError("grey card almost black: the photo is too dark")
    if paper_rgb is not None:
        paper = np.median(srgb_to_linear(np.asarray(paper_rgb).reshape(-1, 3)), axis=0)
        paper_y = float(paper @ _LUMA)
        if paper_y > 1e-3 and float(measured @ _LUMA) / paper_y > MAX_CARD_TO_PAPER:
            raise ValueError(
                "grey card missing: card region is as bright as the white sheet"
            )
    return reflectance / measured


def sheet_gains(photo: np.ndarray, region_mm=None) -> np.ndarray:
    """BGR sheet photo -> gains from its grey card.

    Raises ValueError if GREY_CARD_MM is not set, fewer than 3 markers are
    found, or the card is missing/unusable.
    """
    if region_mm is None and GREY_CARD_MM is None:
        raise ValueError(
            "GREY_CARD_MM is not set yet: measure the grey card on the sheet "
            "(legorec/colour/white_balance.py)"
        )
    info = sheet_info(photo, PX_PER_MM)
    if info is None:
        raise ValueError(
            "not enough ArUco markers found: is this a photo of the sheet?"
        )
    H, version = info
    card_mm = _card_region(region_mm, version)
    paper_mm = {2: PAPER_MM, 3: PAPER_MM_V3, A3: PAPER_MM_A3}[version]
    card = cv2.cvtColor(warp_with(photo, H, card_mm, PX_PER_MM), cv2.COLOR_BGR2RGB)
    paper = cv2.cvtColor(warp_with(photo, H, paper_mm, PX_PER_MM), cv2.COLOR_BGR2RGB)
    return card_gains(card, paper_rgb=paper)


def apply_gains(rgb8: np.ndarray, gains) -> np.ndarray:
    """8-bit RGB (..., 3) -> white-balanced linear RGB (float64, may exceed 1).

    gains None: no white balance, only the gamma is removed.
    """
    linear = srgb_to_linear(rgb8)
    return linear if gains is None else linear * np.asarray(gains, np.float64)
