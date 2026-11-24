"""Correct YOLO labels by hand in CVAT, without losing them on the next export.

    python scripts/cvat_labels.py pack                     # photos of review.csv
    python scripts/cvat_labels.py pack 3001_IMG_3481 3004_IMG_8877
    python scripts/cvat_labels.py unpack path/to/task_export.zip
    python scripts/cvat_labels.py unpack path/to/task_export.zip --all-checked

pack writes to <data>/cvat/:

    images/        the photos: upload these when you create the CVAT task
    upload.zip     the current labels: in the task "Upload annotations",
                   format "Ultralytics YOLO Segmentation 1.0"

unpack reads the zip that CVAT exports ("Export task dataset", same format,
images not needed) and stores every label file that was changed in CVAT in
FIXED_DIR (data/labels/sheets/<photo>.txt). That folder is versioned: commit
the files, so the whole team gets the corrections. export_yolo.py takes a
label from there instead of the automatic one, so corrections survive a new
export. unpack also copies them into the current export, so you can train
right away.

The export has a label file for every photo of the task, also for photos
nobody looked at. A file that is the same as the one pack uploaded (up to
rounding) is therefore not stored: otherwise an unchecked draft would count
as corrected by hand. If you did look at every photo and some were right as
they were, unpack again with --all-checked.
"""

import argparse
import shutil
import zipfile
from pathlib import Path

import numpy as np

from legorec.paths import LABELS_DIR, processed_dir
from legorec.segment.labels import NAMES, select_photos

FIXED_DIR = LABELS_DIR / "sheets"  # versioned in Git, see data/README.md
TOLERANCE = 1e-3  # same label if no coordinate moved more (about 1 pixel)


def pack(data: Path, names: list[str]) -> None:
    try:  # no names: the photos of review.csv
        images = select_photos(data, names or None)
    except ValueError as error:
        raise SystemExit(error) from None
    names = list(images)

    out = data / "cvat"
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    yaml = "path: ./\ntrain: train.txt\nnames:\n" + "".join(
        f"  {k}: {v}\n" for k, v in NAMES.items()
    )
    with zipfile.ZipFile(out / "upload.zip", "w") as archive:
        archive.writestr("data.yaml", yaml)
        archive.writestr("train.txt", "".join(f"images/train/{n}.jpg\n" for n in names))
        for name in names:
            image = images[name]
            shutil.copy(image, out / "images" / image.name)
            label = data / "labels" / image.parent.name / f"{name}.txt"
            archive.write(label, f"labels/train/{name}.txt")
    print(f"[pack] {len(names)} photos -> {out}")
    print(
        "  1. CVAT: create a task, label 'brick' (polygon), upload the files in images/"
    )
    print(
        "  2. task -> Actions -> Upload annotations -> Ultralytics YOLO Segmentation 1.0"
    )
    print(f"     -> {out / 'upload.zip'}")


def unpack(data: Path, archive_path: Path, all_checked: bool = False) -> None:
    """Store the labels of a CVAT export that were changed in CVAT.

    all_checked: also store the unchanged ones (every photo of the task was
    looked at, and these were right as they were).
    """
    labels = {p.stem: p for p in data.glob("labels/*/*.txt")}  # current export
    uploaded = uploaded_labels(data / "cvat" / "upload.zip")
    FIXED_DIR.mkdir(parents=True, exist_ok=True)
    stored, unchanged = [], []
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.namelist():
            path = Path(member)
            if path.suffix != ".txt" or "labels" not in path.parts:
                continue
            text = archive.read(member).decode("utf-8")
            before = uploaded.get(path.stem)  # what pack sent to CVAT
            if before is None and path.stem in labels:
                before = labels[path.stem].read_text(encoding="utf-8")
            if before is not None and same_label(text, before) and not all_checked:
                unchanged.append(path.stem)
                continue
            (FIXED_DIR / path.name).write_text(text, encoding="utf-8")
            if path.stem in labels:  # the current export, to train right away
                labels[path.stem].write_text(text, encoding="utf-8")
            stored.append(path.stem)
    print(
        f"[unpack] {len(stored)} corrected label files -> {FIXED_DIR} "
        "(and the current export)"
    )
    if unchanged:
        print(
            f"[unpack] {len(unchanged)} not changed in CVAT, not stored as "
            f"corrected: {', '.join(sorted(unchanged))}\n"
            "         Looked at them and they are right? unpack with --all-checked"
        )


def uploaded_labels(upload_zip: Path) -> dict[str, str]:
    """The labels pack sent to CVAT: photo name -> text ({} if there is none)."""
    if not upload_zip.exists():
        return {}
    with zipfile.ZipFile(upload_zip) as archive:
        return {
            Path(member).stem: archive.read(member).decode("utf-8")
            for member in archive.namelist()
            if member.startswith("labels/") and member.endswith(".txt")
        }


def same_label(a: str, b: str) -> bool:
    """Same polygons in the same order, up to rounding (CVAT writes other
    decimals). A moved point, a deleted or a new polygon make them differ."""
    rows_a = [np.array(line.split(), float) for line in a.splitlines() if line.strip()]
    rows_b = [np.array(line.split(), float) for line in b.splitlines() if line.strip()]
    return len(rows_a) == len(rows_b) and all(
        x.shape == y.shape and np.allclose(x, y, atol=TOLERANCE)
        for x, y in zip(rows_a, rows_b)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["pack", "unpack"])
    parser.add_argument("args", nargs="*", help="pack: photo names; unpack: CVAT zip")
    parser.add_argument("--data", default=str(processed_dir() / "yolo_bricks"))
    parser.add_argument(
        "--all-checked",
        action="store_true",
        help="unpack: also store labels not changed in CVAT (you looked at all)",
    )
    options = parser.parse_args()
    data = Path(options.data)
    if options.action == "pack":
        pack(data, options.args)
    else:
        if len(options.args) != 1:
            raise SystemExit("unpack needs exactly one zip file")
        unpack(data, Path(options.args[0]), options.all_checked)


if __name__ == "__main__":
    main()
