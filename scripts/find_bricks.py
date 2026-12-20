"""Find the bricks on sheet photos and say which part and colour each one is.

    python scripts/find_bricks.py data/raw/own_photos/MIXED*/IMG_8844.jpg
    python scripts/find_bricks.py photo1.jpg photo2.jpg
    python scripts/find_bricks.py top.jpg --side angled.jpg
    python scripts/find_bricks.py top.jpg --side left.jpg right.jpg
    python scripts/find_bricks.py photo.jpg --shape-model models/shape_rydhagpu.pt
    python scripts/find_bricks.py photo.jpg --palette data/reference/lego_colours.csv
    python scripts/find_bricks.py photo.jpg --no-shape          # only find bricks (+ colour)
    python scripts/find_bricks.py photo.jpg --no-colour         # skip colour step

For every photo writes to --out (default $LEGOREC_PROCESSED/find_bricks/):

    <photo>.jpg          the brick area with numbered outlines (+ part, colour, %)
    <photo>_b01.png ...  one crop per brick (as the shape CNN gets it)

and prints one line per brick. The pipeline itself: legorec.pipeline.
Finding bricks needs models/bricks_yolo.pt (legorec.segment.bricks). Parts: the shape model
(default models/shape.pt) plus the measured size in mm (size prior,
data/reference/part_sizes.csv; --no-size-prior to switch it off). Colour:
data/reference/lego_colours.csv if present (or --palette; needs the grey card
on the sheet). The confidences are not calibrated yet.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from legorec.colour import Palette, name_colours, sheet_gains
from legorec.paths import REPO_ROOT, processed_dir
from legorec.pipeline import find_and_name
from legorec.segment import brick_area, bricks_on_sheet
from legorec.segment.sheet import PX_PER_MM

COLOUR = (255, 200, 0)  # BGR
DEFAULT_PALETTE = REPO_ROOT / "data" / "reference" / "lego_colours.csv"


def draw(area: np.ndarray, crops, labels: list[str]) -> np.ndarray:
    image = area.copy()
    for number, (crop, label) in enumerate(zip(crops, labels), start=1):
        x, y, _, _ = crop.bbox
        mask = np.zeros(area.shape[:2], np.uint8)
        h, w = crop.mask.shape
        mask[y : y + h, x : x + w] = crop.mask
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(image, contours, -1, COLOUR, 4, cv2.LINE_AA)
        cx, cy = contours[0][:, 0].min(axis=0)
        cv2.putText(image, f"{number} {label}".strip(), (int(cx), max(int(cy) - 10, 30)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, COLOUR, 3, cv2.LINE_AA)  # fmt: skip
    return image


def format_label(part: str | None, part_conf: float | None, colour) -> str:
    bits = []
    if part is not None:
        bits.append(f"{part} {part_conf:.0%}")
    if colour is not None:
        bits.append(f"{colour.name} {colour.confidence:.0%}")
    return " ".join(bits)


def run_on_photo(photo: np.ndarray, classifier, brick_model, palette, side_photo=None):
    """Run the selected steps on one photo; fall back without colour if the grey
    card is missing or unusable."""
    if classifier is not None:
        try:
            found = find_and_name(
                photo, classifier, brick_model, palette=palette, side_photo=side_photo
            )
        except ValueError as error:
            if palette is None or "grey card" not in str(error):
                raise
            print(f"[warn] {error} -> running without colour")
            found = find_and_name(
                photo, classifier, brick_model, palette=None, side_photo=side_photo
            )
        crops = [brick.crop for brick in found]
        labels = [format_label(b.part, b.confidence, b.colour) for b in found]
        return crops, labels

    crops = bricks_on_sheet(photo, brick_model)
    colours = [None] * len(crops)
    if palette is not None:
        try:
            colours = name_colours(crops, palette, sheet_gains(photo))
        except ValueError as error:
            if "grey card" not in str(error):
                raise
            print(f"[warn] {error} -> running without colour")
    labels = [format_label(None, None, colour) for colour in colours]
    return crops, labels


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="+")
    parser.add_argument(
        "--side",
        nargs="+",
        default=None,
        help="one or more angled photos of the same bricks (requires a single top photo)",
    )
    parser.add_argument("--brick-model", default=None, help="YOLO model (.pt)")
    parser.add_argument("--shape-model", default=None, help="shape CNN (.pt)")
    parser.add_argument("--palette", default=None, help="measured palette CSV")
    parser.add_argument("--no-shape", action="store_true")
    parser.add_argument("--no-colour", action="store_true")
    parser.add_argument("--no-size-prior", action="store_true")
    parser.add_argument("--out", default=str(processed_dir() / "find_bricks"))
    return parser.parse_args()


def load_components(args):
    """Load optional shape classifier, colour palette, and side-view photo."""
    classifier = None
    if not args.no_shape:
        from legorec.shape.classifier import load_classifier  # here: needs torch

        prior = None if args.no_size_prior else "auto"
        classifier = load_classifier(args.shape_model, size_prior=prior)
        print(f"[shape] size prior: {'on' if classifier.size_prior else 'off'}")

    palette = None
    if not args.no_colour:
        palette_path = Path(args.palette) if args.palette else DEFAULT_PALETTE
        if palette_path.exists():
            palette = Palette.from_csv(palette_path)
            print(f"[colour] palette: {palette_path} ({len(palette.ids)} colours)")
        elif args.palette:
            raise SystemExit(f"palette not found: {palette_path}")
        else:
            print("[colour] off (no data/reference/lego_colours.csv yet)")

    side_photos = None
    if args.side:
        if len(args.photos) != 1:
            raise SystemExit("--side requires exactly one top-down photo")
        side_photos = []
        for sp in args.side:
            img = cv2.imread(sp)
            if img is None:
                raise SystemExit(f"--side: not an image ({sp})")
            side_photos.append(img)
    return classifier, palette, side_photos


def save_photo_outputs(
    path: Path, photo: np.ndarray, crops, labels: list[str], out: Path
) -> None:
    """Save cropped bricks, annotated warped area, and print one line per brick."""
    print(f"{path.name}: {len(crops)} bricks")
    for number, (crop, label) in enumerate(zip(crops, labels), start=1):
        name = f"{path.stem}_b{number:02d}.png"
        cv2.imwrite(str(out / name), cv2.cvtColor(crop.image, cv2.COLOR_RGB2BGR))
        print(f"  {number:2d}  {label or '-':<28}  {name}")
    area = brick_area(photo, PX_PER_MM)
    cv2.imwrite(str(out / f"{path.stem}.jpg"), draw(area, crops, labels))


def main():
    args = parse_args()
    classifier, palette, side_photo = load_components(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for path in map(Path, args.photos):
        photo = cv2.imread(str(path))
        if photo is None:
            print(f"[skip] {path}: not an image")
            continue
        try:
            crops, labels = run_on_photo(
                photo, classifier, args.brick_model, palette, side_photo=side_photo
            )
        except ValueError as error:  # markers not found
            print(f"[skip] {path}: {error}")
            continue
        save_photo_outputs(path, photo, crops, labels, out)
    print(f"[done] -> {out}")


if __name__ == "__main__":
    main()
