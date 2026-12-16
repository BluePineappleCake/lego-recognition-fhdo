"""Colour step: which LEGO colour is each brick?

    from legorec.colour import Palette, name_colours, sheet_gains

    palette = Palette.from_csv("data/reference/lego_colours.csv")
    gains = sheet_gains(photo)                     # grey card -> white balance
    colours = name_colours(crops, palette, gains)  # one ColourMatch per crop

The steps, each in its own module:

    1. white balance with the grey card on the sheet   white_balance.py
    2. one Lab colour per brick from its mask          measure.py
    3. the nearest reference colour (CIEDE2000)        palette.py

lab.py holds the colour maths. No neural network: colour is measured and
compared, the shape step is separate (kickoff, 2026-10-29).
"""

from legorec.colour.measure import brick_lab
from legorec.colour.palette import ColourMatch, Palette
from legorec.colour.white_balance import card_gains, sheet_gains
from legorec.types import BrickCrop


def name_colour(crop: BrickCrop, palette: Palette, gains=None) -> ColourMatch:
    """The nearest palette colour of the brick in one crop."""
    return palette.nearest(brick_lab(crop, gains))[0]


def name_colours(crops, palette: Palette, gains=None) -> list[ColourMatch]:
    """name_colour for every crop of one photo (same gains for all)."""
    return [name_colour(c, palette, gains) for c in crops]


__all__ = [
    "ColourMatch",
    "Palette",
    "brick_lab",
    "card_gains",
    "name_colour",
    "name_colours",
    "sheet_gains",
]
