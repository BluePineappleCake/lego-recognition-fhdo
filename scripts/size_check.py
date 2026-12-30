"""Measure the size of every part on our sheet photos: the table of the size
prior (legorec.shape.size_prior).

    python scripts/size_check.py
    python scripts/size_check.py --ldraw C:/ldraw

Every brick on the train sheet photos is found by YOLO (bricks_on_sheet); its long
and short side in mm (smallest rotated rectangle around the mask, 8 px/mm)
are collected per part. Median and spread go to data/reference/part_sizes.csv.
Train photos only, so the test photos stay unseen. MIXED photos are left out
(several parts, no label per brick).

With --ldraw PATH, parts present in data/raw/internet/photos that have no own
sheet photos yet are filled from their LDraw .dat bounding box calibrated
against the measured parts (saved with n = 0). It also writes the outer corners
of these parts to data/reference/part_shapes.json (legorec.shape.outlines).
Run it again after new photos; then commit the tables.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from legorec.data.ldraw import nominal_size_mm, outer_corners_mm


def train_sheet_crops() -> dict[str, list]:
    """Every brick on the train sheet photos (BrickCrops), per part."""
    import cv2

    from legorec.data.sheets import index_sheet_photos, load_or_create_sheet_split
    from legorec.paths import own_photos_dir
    from legorec.segment import bricks_on_sheet

    photos = index_sheet_photos(own_photos_dir())
    train = load_or_create_sheet_split(photos)[0]["train"]
    crops_per_part = defaultdict(list)
    for photo in train:
        if photo.part == "MIXED":
            continue
        crops = crops_per_part[photo.part]  # a key even if no photo can be used
        try:
            crops += bricks_on_sheet(cv2.imread(photo.path))
        except ValueError as error:  # no markers, or the file cannot be read
            print(f"[skip] {photo.group}: {error}")
    return crops_per_part


def save_shapes(parts: list[str], ldraw: Path) -> None:
    """Write part_shapes.json, one line per part."""
    from legorec.shape.outlines import SHAPES

    lines = [
        f"  {json.dumps(p)}: {json.dumps(outer_corners_mm(p, ldraw).tolist())}"
        for p in parts
    ]
    source = "Outer corners in mm, from the LDraw Parts Library (ldraw.org, CC BY 4.0)"
    SHAPES.write_text(
        f'{{"source": "{source}", "parts": {{\n' + ",\n".join(lines) + "\n}}\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"[done] {len(parts)} parts -> {SHAPES}, commit it")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--ldraw",
        type=Path,
        default=None,
        help="fill unmeasured internet parts from LDraw .dat dimensions (n = 0)",
    )
    args = parser.parse_args()
    from legorec.paths import internet_dir
    from legorec.shape.size_prior import PX_PER_MM, TABLE, SizePrior, dimensions_px

    mm = {
        part: [np.array(dimensions_px(crop)) / PX_PER_MM for crop in crops]
        for part, crops in train_sheet_crops().items()
    }
    for part in sorted(part for part, dims in mm.items() if not dims):
        print(f"[skip] {part}: no brick found on its train photos, no row")
    if args.ldraw is not None:
        photos_dir = internet_dir() / "photos"
        internet_parts = (
            {d.name.strip().split()[0] for d in photos_dir.iterdir() if d.is_dir()}
            if photos_dir.is_dir()
            else set()
        )
        all_parts = sorted({p for p, d in mm.items() if d} | internet_parts)
        nominal = {p: nominal_size_mm(p, args.ldraw) for p in all_parts}
        prior = SizePrior.fit_multipose(mm, nominal)
        save_shapes(all_parts, args.ldraw)
    else:
        prior = SizePrior.fit(mm)

    prior.save()
    print(f"{'part':8}{'n':>5}{'long':>8}{'short':>8}   sd long / short")
    for part, modes in prior.poses.items():
        for log_long, log_short, sd_long, sd_short, n in modes:
            print(
                f"{part:8}{n:>5}{np.exp(log_long):>8.1f}{np.exp(log_short):>8.1f}"
                f"   {sd_long:.3f} / {sd_short:.3f}"
            )
    print(f"[done] -> {TABLE}, commit it")


if __name__ == "__main__":
    main()
