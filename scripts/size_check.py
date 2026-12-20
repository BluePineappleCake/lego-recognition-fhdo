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
against the measured parts (saved with n = 0). Run it again after new photos;
then commit the table.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

LDRAW_MM_PER_LDU = 0.4


def _find_ldraw_file(name: str, ldraw: Path) -> Path | None:
    rel = name.replace("\\", "/")
    for base in (ldraw / "parts", ldraw / "p", ldraw / "parts" / "s"):
        for candidate in (base / rel, base / rel.lower()):
            if candidate.exists():
                return candidate
    return None


def _ldraw_vertices(part_file: Path, ldraw: Path, matrix: np.ndarray) -> list:
    verts = []
    with open(part_file, encoding="utf-8", errors="replace") as file:
        for line in file:
            toks = line.strip().split()
            if not toks:
                continue
            code = toks[0]
            if code == "1" and len(toks) >= 15:
                vals = [float(v) for v in toks[2:14]]
                sub_m = np.array(
                    [
                        [vals[3], vals[4], vals[5], vals[0]],
                        [vals[6], vals[7], vals[8], vals[1]],
                        [vals[9], vals[10], vals[11], vals[2]],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
                sub_path = _find_ldraw_file(" ".join(toks[14:]), ldraw)
                if sub_path is not None:
                    verts.extend(_ldraw_vertices(sub_path, ldraw, matrix @ sub_m))
            elif code in ("3", "4"):
                n_pts = 3 if code == "3" else 4
                if len(toks) >= 2 + 3 * n_pts:
                    for i in range(n_pts):
                        pt = np.array(
                            [
                                float(toks[2 + 3 * i]),
                                float(toks[3 + 3 * i]),
                                float(toks[4 + 3 * i]),
                                1.0,
                            ]
                        )
                        verts.append((matrix @ pt)[:3])
    return verts


def ldraw_nominal_mm(part_id: str, ldraw: Path) -> tuple[float, float, float]:
    """(long_mm, short_mm, height_mm) of `part_id` from the local LDraw library."""
    candidates = [f"{part_id}.dat", f"{part_id}b.dat", f"{part_id}a.dat"]
    if part_id.endswith(("a", "b")):
        candidates.append(f"{part_id[:-1]}.dat")
    part_file = next(
        (ldraw / "parts" / c for c in candidates if (ldraw / "parts" / c).exists()),
        None,
    )
    if part_file is None:
        raise FileNotFoundError(f"no LDraw .dat found for {part_id} under {ldraw}")
    arr = np.asarray(_ldraw_vertices(part_file, ldraw, np.eye(4)), dtype=np.float64)
    dx, dy, dz = (arr.max(axis=0) - arr.min(axis=0)) * LDRAW_MM_PER_LDU
    return float(max(dx, dz)), float(min(dx, dz)), float(dy)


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
        nominal = {p: ldraw_nominal_mm(p, args.ldraw) for p in all_parts}
        prior = SizePrior.fit_multipose(mm, nominal)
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
