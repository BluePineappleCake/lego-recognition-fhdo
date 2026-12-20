"""Measure our reference LEGO colours on white-balanced sheet photos: the table
the colour step compares every brick with (legorec.colour.Palette).

    python scripts/measure_colours.py data/reference/colour_photos.csv \
        --colors data/raw/rebrickable/colors.csv
    python scripts/measure_colours.py colour_photos.csv \
        --photos-dir data/raw/colour_ref --colors data/raw/rebrickable/colors.csv

colour_photos.csv lists photos on which *every* brick has the same colour:

    photo,colour_id
    3001 brick 2x4/IMG_3415.jpg,4
    3001 brick 2x4/IMG_3416.jpg,1

photo: path relative to data/raw/own_photos/ (or --photos-dir); colour_id:
Rebrickable's id (colors.csv from https://rebrickable.com/downloads/, also
gives the names).

Every brick on those photos is found by YOLO (bricks_on_sheet), white-
balanced with the grey card and measured (legorec.colour.brick_lab). The
median Lab per colour goes to data/reference/lego_colours.csv. Without
--photos-dir, only photos of the train split of sheets.csv count, so the test
photos stay unseen; the others are listed and skipped. Pass --photos-dir for
a dedicated folder of single-colour reference photos outside own_photos/. Run
it again after new photos; then commit the table.

Needs GREY_CARD_MM in legorec/colour/white_balance.py and the YOLO model.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from legorec.paths import REPO_ROOT

TABLE = REPO_ROOT / "data" / "reference" / "lego_colours.csv"


def read_names(colors_csv) -> dict[int, str]:
    if colors_csv is None:
        return {}
    with open(colors_csv, newline="", encoding="utf-8") as f:
        return {int(r["id"]): r["name"] for r in csv.DictReader(f)}


def train_photos() -> set[Path]:
    from legorec.data.sheets import index_sheet_photos, load_or_create_sheet_split
    from legorec.paths import own_photos_dir

    photos = index_sheet_photos(own_photos_dir())
    train = load_or_create_sheet_split(photos)[0]["train"]
    return {Path(p.path).resolve() for p in train}


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("photos_csv", help="photo,colour_id per line")
    parser.add_argument("--colors", help="Rebrickable colors.csv, for the names")
    parser.add_argument(
        "--photos-dir",
        default=None,
        help="folder of dedicated colour-reference photos (skips sheets.csv train check)",
    )
    parser.add_argument("--out", default=str(TABLE))
    return parser.parse_args()


def measure_rows(rows, photos_root: Path, train: set[Path] | None) -> dict[int, list]:
    """Measure white-balanced Lab values for every valid row in `colour_photos.csv`."""
    import cv2

    from legorec.colour import brick_lab, sheet_gains
    from legorec.segment import bricks_on_sheet

    labs: dict[int, list] = defaultdict(list)
    for row in rows:
        path = (photos_root / row["photo"]).resolve()
        if train is not None and path not in train:
            print(f"[skip] {row['photo']}: not in the train split")
            continue
        photo = cv2.imread(str(path))
        if photo is None:
            print(f"[skip] {row['photo']}: cannot read it")
            continue
        try:
            gains = sheet_gains(photo)
        except ValueError as e:
            print(f"[skip] {row['photo']}: {e}")
            continue
        crops = bricks_on_sheet(photo)
        labs[int(row["colour_id"])] += [brick_lab(c, gains) for c in crops]
        print(f"{row['photo']}: {len(crops)} bricks, colour {row['colour_id']}")
    return labs


def print_summary(palette, labs: dict[int, list], out: str) -> None:
    from legorec.colour.lab import delta_e_2000

    print(f"\n{'id':>5}  {'name':24}{'n':>5}{'L':>8}{'a':>8}{'b':>8}  spread dE")
    for i, c in enumerate(palette.ids):
        spread = np.median(delta_e_2000(np.array(labs[c]), palette.lab[i]))
        L, a, b = palette.lab[i]
        print(
            f"{c:>5}  {palette.names[i][:23]:24}{len(labs[c]):>5}"
            f"{L:>8.1f}{a:>8.1f}{b:>8.1f}  {spread:.1f}"
        )
    print(f"[done] -> {out}, commit it")


def main():
    args = parse_args()

    from legorec.colour import Palette
    from legorec.paths import own_photos_dir

    names = read_names(args.colors)
    if args.photos_dir is not None:
        photos_root, train = Path(args.photos_dir), None
        print(f"[info] dedicated photos folder {photos_root} (split check off)")
    else:
        photos_root, train = own_photos_dir(), train_photos()

    with open(args.photos_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if args.colors is not None:
        unknown = sorted({int(r["colour_id"]) for r in rows} - names.keys())
        if unknown:
            raise SystemExit(f"colour ids not in {args.colors}: {unknown}")

    labs = measure_rows(rows, photos_root, train)
    ids = sorted(c for c in labs if labs[c])
    if not ids:
        raise SystemExit("no brick measured: check the paths and the split")
    palette = Palette(
        ids,
        [names.get(c, str(c)) for c in ids],
        np.array([np.median(labs[c], axis=0) for c in ids]),
        [len(labs[c]) for c in ids],
    )
    palette.to_csv(args.out)
    print_summary(palette, labs, args.out)


if __name__ == "__main__":
    main()
