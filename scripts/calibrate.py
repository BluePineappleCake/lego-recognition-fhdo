"""Fit score calibration (cnn_scale, prior_scale) on the val sheet photos.

    python scripts/calibrate.py                  # diagnose on val (LOO-CV)
    python scripts/calibrate.py --save           # also write data/reference/calibration.json
    python scripts/calibrate.py --shared-scale   # 1-parameter temperature (a == b)

Minimises cross-entropy (NLL) of `a * z_cnn + b * log_p_size` on the val split
of data/splits/sheets.csv (never on test). Reports leave-one-photo-out CV on
val so we see whether 1-parameter temperature scaling or 2-parameter (a, b)
actually improves out-of-fold NLL and ECE.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from legorec.data.sheets import index_sheet_photos, load_or_create_sheet_split
from legorec.eval.metrics import calibration_metrics, classification_metrics, group_top1
from legorec.paths import own_photos_dir, shape_model_path
from legorec.segment import bricks_on_sheet
from legorec.shape.classifier import CALIBRATION, ShapeClassifier
from legorec.shape.size_prior import SizePrior


def fit_scales(
    z: np.ndarray, lp: np.ndarray, y: np.ndarray, shared: bool = False
) -> tuple[float, float]:
    """Minimise NLL of `a * z + b * lp` over positive scales (a, b)."""
    zt = torch.tensor(z, dtype=torch.float64)
    lpt = torch.tensor(lp, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.long)

    params = torch.zeros(1 if shared else 2, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS(
        [params], lr=0.5, max_iter=100, line_search_fn="strong_wolfe"
    )

    def closure():
        opt.zero_grad()
        a = torch.exp(params[0])
        b = a if shared else torch.exp(params[1])
        loss = F.cross_entropy(a * zt + b * lpt, yt)
        loss.backward()
        return loss

    opt.step(closure)
    a = float(torch.exp(params[0]).item())
    b = a if shared else float(torch.exp(params[1]).item())
    return a, b


def collect_split(
    split: str, clf: ShapeClassifier, prior: SizePrior
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Run YOLO + raw CNN + size prior on one sheet split."""
    photos = index_sheet_photos(own_photos_dir())
    chosen = sorted(
        (
            p
            for p in load_or_create_sheet_split(photos)[0][split]
            if p.part in clf.parts
        ),
        key=lambda p: p.group,
    )
    crops, labels, groups = [], [], []
    for photo in chosen:
        for crop in bricks_on_sheet(cv2.imread(photo.path)):
            crops.append(crop)
            labels.append(clf.parts.index(photo.part))
            groups.append(photo.group)
    z = clf.scores_raw(crops)
    lp = prior.log_likelihood(crops, clf.parts)
    return z, lp, np.array(labels, dtype=np.int64), groups


def report(name: str, logits: np.ndarray, y: np.ndarray, groups: list[str]) -> None:
    cm = classification_metrics(logits, y)
    cal = calibration_metrics(logits, y)
    photo_t1 = float(np.mean(list(group_top1(logits, y, groups).values())))
    print(
        f"  {name:<26} top1={cm['top1']:.3f}  top3={cm['top3']:.3f}  "
        f"photo={photo_t1:.3f}  conf={cm['conf']:.3f}  "
        f"nll={cal['nll']:.3f}  ece={cal['ece']:.3f}"
    )


def leave_one_photo_out(
    z: np.ndarray, lp: np.ndarray, y: np.ndarray, groups: list[str], shared: bool
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Fit on N-1 photos, predict the held-out photo, for every photo in val."""
    oof = np.empty_like(z)
    scales = []
    group_arr = np.array(groups)
    for g in sorted(set(groups)):
        hold = group_arr == g
        a, b = fit_scales(z[~hold], lp[~hold], y[~hold], shared=shared)
        oof[hold] = a * z[hold] + b * lp[hold]
        scales.append((a, b))
    return oof, scales


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", type=Path, default=None)
    parser.add_argument(
        "--shared-scale",
        action="store_true",
        help="fit one shared temperature (cnn_scale == prior_scale) instead of two",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help=f"write fitted scales to {CALIBRATION}",
    )
    parser.add_argument(
        "--check-test",
        action="store_true",
        help="report one final check on the held-out test split (never used for fitting)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ckpt = Path(args.model or shape_model_path())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    prior = SizePrior.load()
    clf = ShapeClassifier(ckpt, device=device, size_prior=None)

    z, lp, y, groups = collect_split("val", clf, prior)
    print(
        f"[val] {len(set(groups))} photos, {len(y)} bricks, "
        f"model={ckpt.name} ({len(clf.parts)} parts)\n"
    )
    report("uncalibrated (1.0, 1.0)", z + lp, y, groups)

    for label, shared in (
        ("1-param LOO-CV (a=b)", True),
        ("2-param LOO-CV (a,b)", False),
    ):
        oof, fold_scales = leave_one_photo_out(z, lp, y, groups, shared=shared)
        report(label, oof, y, groups)
        aa = [s[0] for s in fold_scales]
        bb = [s[1] for s in fold_scales]
        print(
            f"    fold scales: a={np.mean(aa):.3f} [{min(aa):.3f}, {max(aa):.3f}]  "
            f"b={np.mean(bb):.3f} [{min(bb):.3f}, {max(bb):.3f}]"
        )

    a_all, b_all = fit_scales(z, lp, y, shared=args.shared_scale)
    mode = "1-param" if args.shared_scale else "2-param"
    print(f"\nFull val fit ({mode}): cnn_scale={a_all:.4f}, prior_scale={b_all:.4f}")
    report(f"val in-sample ({mode})", a_all * z + b_all * lp, y, groups)

    if args.check_test:
        zt, lpt, yt, gt = collect_split("test", clf, prior)
        print(f"\n[test] {len(set(gt))} photos, {len(yt)} bricks (check only):")
        report("uncalibrated (1.0, 1.0)", zt + lpt, yt, gt)
        a1, b1 = fit_scales(z, lp, y, shared=True)
        a2, b2 = fit_scales(z, lp, y, shared=False)
        report(f"1-param ({a1:.2f}, {b1:.2f})", a1 * zt + b1 * lpt, yt, gt)
        report(f"2-param ({a2:.2f}, {b2:.2f})", a2 * zt + b2 * lpt, yt, gt)

    if args.save:
        payload = {
            "cnn_scale": round(a_all, 4),
            "prior_scale": round(b_all, 4),
            "mode": mode,
            "model": ckpt.name,
            "val_photos": len(set(groups)),
            "val_bricks": len(y),
        }
        CALIBRATION.parent.mkdir(parents=True, exist_ok=True)
        CALIBRATION.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\n[done] saved -> {CALIBRATION}")


if __name__ == "__main__":
    main()
