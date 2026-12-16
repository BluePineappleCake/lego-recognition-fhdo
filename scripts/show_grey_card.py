"""Check where the code looks for the grey card: draw it on a sheet photo.

    python scripts/show_grey_card.py data/raw/own_photos/MIXED*/IMG_8844.jpg
    python scripts/show_grey_card.py photo.jpg --card 170 230 40 100

The whole sheet is warped flat (4 px/mm) and two rectangles are drawn on it:
green = brick area (AREA_MM), magenta = grey card (GREY_CARD_MM, or --card).
The magenta rectangle must lie completely inside the card. Also prints the
white balance gains: for a photo under neutral light they are about equal.
Images go to data/processed/grey_card/.
"""

import argparse
from pathlib import Path

import cv2

from legorec.colour.white_balance import GREY_CARD_MM, card_gains, grey_card
from legorec.paths import processed_dir
from legorec.segment.sheet import AREA_MM, MARKERS_MM, warp_region

PX = 4  # px per mm of the drawing
BORDER = 20  # mm around the markers


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("photos", nargs="+")
    parser.add_argument(
        "--card",
        nargs=4,
        type=float,
        metavar=("X0", "X1", "Y0", "Y1"),
        help="grey card in mm instead of GREY_CARD_MM",
    )
    args = parser.parse_args()
    card_mm = tuple(args.card) if args.card else GREY_CARD_MM
    xs = [x for x, _ in MARKERS_MM.values()]
    ys = [y for _, y in MARKERS_MM.values()]
    sheet_mm = (min(xs) - BORDER, max(xs) + BORDER, min(ys) - BORDER, max(ys) + BORDER)
    out = processed_dir() / "grey_card"
    out.mkdir(parents=True, exist_ok=True)

    def rect(img, region, colour):
        x0, x1, y0, y1 = region
        top_left = (int((x0 - sheet_mm[0]) * PX), int((y0 - sheet_mm[2]) * PX))
        bottom_right = (int((x1 - sheet_mm[0]) * PX), int((y1 - sheet_mm[2]) * PX))
        cv2.rectangle(img, top_left, bottom_right, colour, 3)

    for name in args.photos:
        photo = cv2.imread(name)
        if photo is None:
            print(f"[skip] {name}: cannot read it")
            continue
        flat = warp_region(photo, sheet_mm, PX)
        if flat is None:
            print(f"[skip] {name}: not all 4 markers found")
            continue
        rect(flat, AREA_MM, (0, 200, 0))
        line = f"{name}: "
        if card_mm is None:
            line += "GREY_CARD_MM not set, use --card"
        else:
            rect(flat, card_mm, (255, 0, 255))
            try:
                gains = card_gains(grey_card(photo, card_mm))
                line += "gains R G B = " + " ".join(f"{g:.2f}" for g in gains)
            except ValueError as e:
                line += str(e)
        target = out / (Path(name).stem + ".jpg")
        cv2.imwrite(str(target), flat)
        print(f"{line} -> {target}")


if __name__ == "__main__":
    main()
