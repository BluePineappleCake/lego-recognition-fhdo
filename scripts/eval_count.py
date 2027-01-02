"""Evaluate the inventory step: is the count per photo right?

    python scripts/eval_count.py                  # test photos
    python scripts/eval_count.py --split val
    python scripts/eval_count.py --photos D:/lego/own_photos

The whole pipeline (find_and_name: YOLO + shape model + size prior) runs on
every sheet photo of one split (data/raw/own_photos, data/splits/sheets.csv),
then legorec.inventory counts the bricks per part.

The truth for a photo:

    how many bricks   the lines of data/labels/sheets/<photo>.txt (one hand-
                      drawn outline per brick); photos without a label file
                      are left out
    which part        the folder ("3001 brick 2x4": every brick is a 3001);
                      MIXED photos are left out

Colour is not checked yet: there are no colour labels per brick. So the
report has two of the three levels of legorec.inventory.compare_inventories:

    total   the number of bricks is right (checks YOLO)
    parts   the count of every part is right (checks YOLO and the shape model)

and, per brick, how many bricks got the right part. A photo is only right if
every brick on it is: one wrong part makes the whole photo wrong.
"""

import argparse
from collections import Counter
from pathlib import Path

from legorec.data.sheets import index_sheet_photos, load_or_create_sheet_split
from legorec.paths import own_photos_dir
from legorec.segment.labels import read_label_file

LABEL_DIR = Path(__file__).resolve().parents[1] / "data" / "labels" / "sheets"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--split", default="test", choices=["train", "val", "test", "all"]
    )
    parser.add_argument(
        "--photos", type=Path, default=None, help="default: data/raw/own_photos"
    )
    args = parser.parse_args()

    import cv2

    from legorec.inventory import (
        NO_COLOUR,
        compare_inventories,
        count_bricks,
        inventory_rows,
    )
    from legorec.pipeline import find_and_name

    photos = index_sheet_photos(args.photos or own_photos_dir())
    per_split = load_or_create_sheet_split(photos)[0]
    chosen = [
        p for name, ps in per_split.items() if args.split in ("all", name) for p in ps
    ]
    chosen = sorted(
        (
            p
            for p in chosen
            if p.part != "MIXED" and (LABEL_DIR / f"{p.group}.txt").exists()
        ),
        key=lambda p: p.group,
    )
    print(
        f"[data] {len(chosen)} {args.split} photos with a label file (MIXED left out)"
    )

    right_total = right_parts = bricks_right = bricks_all = 0
    for photo in chosen:
        n_true = len(read_label_file(LABEL_DIR / f"{photo.group}.txt"))
        truth = Counter({(photo.part, NO_COLOUR): n_true})
        counted = count_bricks(find_and_name(cv2.imread(photo.path)))
        check = compare_inventories(counted, truth)
        right_total += check.total
        right_parts += check.parts
        bricks_right += min(
            sum(n for (part, _), n in counted.items() if part == photo.part), n_true
        )
        bricks_all += n_true
        found = ", ".join(f"{r['part']}x{r['count']}" for r in inventory_rows(counted))
        mark = "OK" if check.parts else "XX"
        print(
            f"{mark}  {photo.group:18s} truth {photo.part}x{n_true:<3d} counted {found}"
        )

    n = len(chosen)
    if not n:
        return
    print(f"\n{n} photos, {bricks_all} bricks")
    print(f"  number of bricks right:  {right_total} / {n}  ({right_total / n:.0%})")
    print(f"  count per part right:    {right_parts} / {n}  ({right_parts / n:.0%})")
    print(
        f"  bricks with right part:  {bricks_right} / {bricks_all}  ({bricks_right / bricks_all:.0%})"
    )


if __name__ == "__main__":
    main()
