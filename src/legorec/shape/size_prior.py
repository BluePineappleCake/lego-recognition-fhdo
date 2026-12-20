"""Size prior: how well do the measured dimensions of a brick fit each part?

On a sheet photo the brick area is warped to PX_PER_MM pixels per millimetre,
so the size of a crop is known in mm. Measured: the long and the short side of
the smallest rotated rectangle around its mask. A 1x1 brick (~14 mm) is then a
bad fit for 3004 (1x2), and a 1x2 (short side ~10 mm) a bad fit for 3003
(2x2, ~17 mm), however much they look alike from above. The CNN cannot know
that: it sees every brick scaled to 96 x 96.

The table data/reference/part_sizes.csv holds per part the median and the
spread of log(long side) and log(short side) in mm, measured on the train
sheet photos with the brick finder (scripts/size_check.py). It is the
same measurement as at prediction time, so the mask and perspective (the top
of a brick is closer to the camera than the sheet) are already in it.

Used as log P(dimensions | part), added to the scores of the CNN (= log
posterior up to a constant). A part without a row gets the size distribution
of all parts (see log_likelihood). Only for crops from a sheet: other photos
have no known scale. A brick and a plate with the same footprint stay
unsolved: same dimensions from above.
"""

import csv
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from legorec.paths import REPO_ROOT

TABLE = REPO_ROOT / "data" / "reference" / "part_sizes.csv"
PX_PER_MM = 8  # same as legorec.segment.sheet.PX_PER_MM (that module needs cv2)
# lower bound of the spread: ~5 % (1 mm at 20 mm); with few crops the
# measured spread can be smaller by chance, and the filter would be too strict
MIN_SD = 0.05
# Distinctness threshold (mm) between a brick's flat (L, W) and side (L, H) pose
POSE_DIFF_MM = 1.5
# Empirical-Bayes prior strength (in crops) shrinking small pose clusters
# toward the LDraw-calibrated physical dimensions and spread
PRIOR_STRENGTH = 5.0
# Per-axis log-distance cutoff rejecting touching-brick / gross outlier crops
OUTLIER_LOG_DIST = 0.25

# per part: median of log(long), of log(short), robust sd of each, n crops
Row = tuple[float, float, float, float, int]


def dimensions_px(crop) -> tuple[float, float]:
    """(long side, short side) in pixels of the smallest rotated rectangle
    around the mask of a BrickCrop. Unlike an upright box, it does not depend
    on how the brick is turned."""
    import cv2

    points = cv2.findNonZero(crop.mask.astype(np.uint8))
    if points is None:
        return 1.0, 1.0
    _, (width, height), _ = cv2.minAreaRect(points)
    return max(width, height, 1.0), max(min(width, height), 1.0)


def _median_and_sd(values: np.ndarray) -> tuple[float, float]:
    """Median and robust spread (1.4826 x median absolute deviation).

    Robust, because a few bad crops (two touching bricks found as one) would
    blow up a plain standard deviation.
    """
    median = float(np.median(values))
    sd = 1.4826 * float(np.median(np.abs(values - median)))
    return median, max(sd, MIN_SD)


def physical_poses(
    long_mm: float, short_mm: float, height_mm: float
) -> list[tuple[float, float, float]]:
    """Distinct resting poses of a part as `(floor_long, floor_short, thickness)`.

    Every part has its flat/upright footprint `(L, W)` with thickness `H`.
    When resting on its long side gives a meaningfully different 2D footprint
    `sorted(L, H)` (with thickness `W`), that second pose is included too so a
    brick lying on its side is modelled as its own mode instead of inflating
    the spread of a single Gaussian.
    """
    flat = (max(long_mm, short_mm), min(long_mm, short_mm), height_mm)
    side = (max(long_mm, height_mm), min(long_mm, height_mm), short_mm)
    poses = [flat]
    if abs(side[0] - flat[0]) > POSE_DIFF_MM or abs(side[1] - flat[1]) > POSE_DIFF_MM:
        poses.append(side)
    return poses


def _predict_pose_logs(
    poses: list[tuple[float, float, float]], coef: np.ndarray
) -> np.ndarray:
    """Predicted log(long, short) in mm for each `(a, b, thickness)` pose."""
    preds = np.array(
        [[coef[0] * a + coef[1] * t, coef[0] * b + coef[1] * t] for a, b, t in poses],
        dtype=np.float64,
    )
    return np.log(np.maximum(preds, 1.0))


def _assign_to_poses(
    dims: list,
    poses: list[tuple[float, float, float]],
    coef: np.ndarray,
    cutoff_sq: float = 2.0 * OUTLIER_LOG_DIST**2,
) -> tuple[list[list[tuple[float, float]]], list[tuple[int, float, float]]]:
    """Assign measured `(long, short)` pairs to their nearest physical pose,
    dropping gross outliers (e.g. touching bricks)."""
    clusters: list[list[tuple[float, float]]] = [[] for _ in poses]
    inliers: list[tuple[int, float, float]] = []
    if len(dims) == 0:
        return clusters, inliers
    log_preds = _predict_pose_logs(poses, coef)
    for l_mm, s_mm in np.asarray(dims, dtype=np.float64).reshape(-1, 2):
        dists = np.sum((np.log([l_mm, s_mm]) - log_preds) ** 2, axis=1)
        best = int(np.argmin(dists))
        if dists[best] <= cutoff_sq:
            clusters[best].append((l_mm, s_mm))
            inliers.append((best, l_mm, s_mm))
    return clusters, inliers


def _shrink_pose(
    pts: list[tuple[float, float]],
    pred_log: np.ndarray,
    cal_sd: tuple[float, float],
    prior_strength: float,
) -> Row:
    """Empirical-Bayes blend of observed pose crops with the calibrated prior."""
    pl, ps = float(pred_log[0]), float(pred_log[1])
    cal_l, cal_s = cal_sd
    n = len(pts)
    if n == 0:
        return (pl, ps, cal_l, cal_s, 0)
    lpts = np.log(np.asarray(pts, dtype=np.float64))
    el, emp_l = _median_and_sd(lpts[:, 0])
    es, emp_s = _median_and_sd(lpts[:, 1])
    ml = (n * el + prior_strength * pl) / (n + prior_strength)
    ms = (n * es + prior_strength * ps) / (n + prior_strength)
    if n < 5:
        return (ml, ms, cal_l, cal_s, n)
    sdl = float(
        np.sqrt((n * emp_l**2 + prior_strength * cal_l**2) / (n + prior_strength))
    )
    sds = float(
        np.sqrt((n * emp_s**2 + prior_strength * cal_s**2) / (n + prior_strength))
    )
    return (ml, ms, sdl, sds, n)


def _fit_projection_law(
    dimensions_mm_per_part: dict[str, list],
    nominal_mm: dict[str, tuple[float, float, float]],
) -> tuple[np.ndarray, float, float]:
    """Fit `measured = a * nominal + b * thickness` across all measured poses.

    Alternates assigning each measured crop to its nearest physical pose
    (rejecting gross outliers such as two touching bricks) and solving least
    squares. Returns `(coef, cal_sd_long, cal_sd_short)`.
    """
    coef = np.array([1.0, 0.15], dtype=np.float64)
    poses_by_part = {p: physical_poses(*dims) for p, dims in nominal_mm.items()}

    for _ in range(5):
        xs, ys = [], []
        for part, poses in poses_by_part.items():
            _, inliers = _assign_to_poses(
                dimensions_mm_per_part.get(part, []), poses, coef
            )
            for idx, l_mm, s_mm in inliers:
                a, b, t = poses[idx]
                xs.extend([[a, t], [b, t]])
                ys.extend([l_mm, s_mm])
        if len(xs) < 4:
            raise ValueError(
                "need at least 2 measured inlier bricks in nominal_mm to calibrate size prior"
            )
        coef, *_ = np.linalg.lstsq(np.asarray(xs), np.asarray(ys), rcond=None)

    res_long, res_short = [], []
    for part, poses in poses_by_part.items():
        log_preds = _predict_pose_logs(poses, coef)
        _, inliers = _assign_to_poses(dimensions_mm_per_part.get(part, []), poses, coef)
        for idx, l_mm, s_mm in inliers:
            res_long.append(float(np.log(l_mm) - log_preds[idx, 0]))
            res_short.append(float(np.log(s_mm) - log_preds[idx, 1]))

    sd_long = max(MIN_SD, float(np.sqrt(np.mean(np.square(res_long)))))
    sd_short = max(MIN_SD, float(np.sqrt(np.mean(np.square(res_short)))))
    return coef, sd_long, sd_short


def _fit_linear_size(
    x_long: np.ndarray, x_short: np.ndarray, y_long: np.ndarray, y_short: np.ndarray
) -> np.ndarray:
    """Solve `y = a * nominal + b * height` jointly across long and short sides."""
    coef, *_ = np.linalg.lstsq(
        np.vstack([x_long, x_short]), np.concatenate([y_long, y_short]), rcond=None
    )
    return coef


def _loo_calibration_rmse(
    x_long: np.ndarray, x_short: np.ndarray, y_long: np.ndarray, y_short: np.ndarray
) -> tuple[float, float]:
    """Leave-one-part-out log RMSE of the shared linear size calibration."""
    loo_l, loo_s = [], []
    for i in range(len(y_long)):
        keep = [j for j in range(len(y_long)) if j != i]
        c_i = _fit_linear_size(x_long[keep], x_short[keep], y_long[keep], y_short[keep])
        loo_l.append(np.log(max(float(x_long[i] @ c_i), 1.0)) - np.log(y_long[i]))
        loo_s.append(np.log(max(float(x_short[i] @ c_i), 1.0)) - np.log(y_short[i]))
    return float(np.sqrt(np.mean(np.square(loo_l)))), float(
        np.sqrt(np.mean(np.square(loo_s)))
    )


@dataclass
class SizePrior:
    sizes: dict[str, Row]
    px_per_mm: float = PX_PER_MM
    path: Path | None = field(default=None, compare=False)
    poses: dict[str, list[Row]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.poses:
            self.poses = {part: [row] for part, row in self.sizes.items()}
        elif not self.sizes:
            self.sizes = {part: rows[0] for part, rows in self.poses.items()}

    @classmethod
    def fit(cls, dimensions_mm_per_part: dict[str, list]) -> "SizePrior":
        """{part: [(long, short) in mm, ...]} -> SizePrior (one mode per part).

        A part without any measured brick gets no row (it then uses the size
        of all parts, see log_likelihood). An empty row would be NaN, and one
        NaN column makes every answer NaN.
        """
        sizes = {}
        for part, dims in sorted(dimensions_mm_per_part.items()):
            if len(dims) == 0:
                continue
            logs = np.log(np.asarray(dims, dtype=np.float64).reshape(-1, 2))
            long_mm, long_sd = _median_and_sd(logs[:, 0])
            short_mm, short_sd = _median_and_sd(logs[:, 1])
            sizes[part] = (long_mm, short_mm, long_sd, short_sd, len(logs))
        return cls(sizes)

    @classmethod
    def fit_multipose(
        cls,
        dimensions_mm_per_part: dict[str, list],
        nominal_mm: dict[str, tuple[float, float, float]],
        prior_strength: float = PRIOR_STRENGTH,
    ) -> "SizePrior":
        """Fit a multi-pose mixture SizePrior using LDraw CAD dimensions.

        Separates flat/upright and side-lying measurements into distinct modes
        for every part (both measured and unmeasured), calibrated by a shared
        linear projection model `measured = a * nominal + b * thickness`.
        Small clusters shrink toward the calibrated physical prior (Empirical
        Bayes with weight `prior_strength`), preventing both bimodal spread
        inflation on bricks and small-sample overfitting.
        """
        coef, cal_sd_long, cal_sd_short = _fit_projection_law(
            dimensions_mm_per_part, nominal_mm
        )
        cal_sd = (cal_sd_long, cal_sd_short)
        poses_out: dict[str, list[Row]] = {}

        for part, dims_cad in sorted(nominal_mm.items()):
            phys = physical_poses(*dims_cad)
            log_preds = _predict_pose_logs(phys, coef)
            clusters, _ = _assign_to_poses(
                dimensions_mm_per_part.get(part, []), phys, coef
            )
            poses_out[part] = [
                _shrink_pose(pts, log_preds[i], cal_sd, prior_strength)
                for i, pts in enumerate(clusters)
            ]

        # Keep any measured parts absent from nominal_mm as single-mode
        fallback = cls.fit(
            {p: d for p, d in dimensions_mm_per_part.items() if p not in poses_out}
        )
        for part, row in fallback.sizes.items():
            poses_out[part] = [row]
        return cls(sizes={}, poses=poses_out)

    def fill_from_nominal(
        self, nominal_mm: dict[str, tuple[float, float, float]]
    ) -> "SizePrior":
        """Fill unmeasured parts from nominal CAD sizes `(long, short, height)` in mm.

        Fits `measured = a * nominal + b * height` on measured parts (`n > 0`)
        and adds unmeasured parts (`n = 0`) with conservative log-space spreads
        combining mean empirical spread with leave-one-part-out RMSE.
        """
        measured = [
            p for p, row in sorted(self.sizes.items()) if row[4] > 0 and p in nominal_mm
        ]
        if len(measured) < 2:
            raise ValueError(
                "need at least 2 measured parts in nominal_mm to calibrate size prior"
            )

        x_long = np.array([[nominal_mm[p][0], nominal_mm[p][2]] for p in measured])
        x_short = np.array([[nominal_mm[p][1], nominal_mm[p][2]] for p in measured])
        y_long = np.array([np.exp(self.sizes[p][0]) for p in measured])
        y_short = np.array([np.exp(self.sizes[p][1]) for p in measured])
        coef = _fit_linear_size(x_long, x_short, y_long, y_short)
        cal_l, cal_s = _loo_calibration_rmse(x_long, x_short, y_long, y_short)

        emp_l = float(np.mean([self.sizes[p][2] for p in measured]))
        emp_s = float(np.mean([self.sizes[p][3] for p in measured]))
        sd_long = max(MIN_SD, float(np.hypot(emp_l, cal_l)))
        sd_short = max(MIN_SD, float(np.hypot(emp_s, cal_s)))

        filled = dict(self.sizes)
        for part, (nom_l, nom_s, nom_h) in sorted(nominal_mm.items()):
            if part not in filled:
                pl = max(float(coef[0] * nom_l + coef[1] * nom_h), 1.0)
                ps = max(float(coef[0] * nom_s + coef[1] * nom_h), 1.0)
                filled[part] = (
                    float(np.log(pl)),
                    float(np.log(ps)),
                    sd_long,
                    sd_short,
                    0,
                )
        return SizePrior(filled, px_per_mm=self.px_per_mm, path=self.path)

    @classmethod
    def load(cls, path=TABLE) -> "SizePrior":
        with open(path, newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        columns = ["log_long", "log_short", "sd_long", "sd_short"]
        poses: dict[str, list[Row]] = {}
        broken = []
        for row in rows:
            part = row["part"]
            vals = tuple(float(row[c]) for c in columns)
            if not np.all(np.isfinite(vals)):
                if part not in broken:
                    broken.append(part)
                continue
            poses.setdefault(part, []).append((*vals, int(row["n"])))
        if broken:
            raise ValueError(
                f"{path}: no valid size for {broken}. Rebuild the table with "
                "scripts/size_check.py"
            )
        return cls(sizes={}, poses=poses, path=Path(path))

    def save(self, path=TABLE) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(
                ["part", "n", "long_mm", "short_mm"]
                + ["log_long", "log_short", "sd_long", "sd_short"]
            )
            for part, modes in sorted(self.poses.items()):
                for log_long, log_short, sd_long, sd_short, n in modes:
                    writer.writerow(
                        [part, n, f"{np.exp(log_long):.1f}", f"{np.exp(log_short):.1f}"]
                        + [f"{v:.4f}" for v in (log_long, log_short, sd_long, sd_short)]
                    )

    def log_likelihood(self, crops, parts: list[str]) -> np.ndarray:
        """N crops of a sheet photo -> (N, len(parts)), to add to the scores.

        For a part with K resting-pose modes, evaluates a uniform log-mixture
        (`logsumexp`) over its 2D normal components (reducing to a single 2D
        normal when K = 1). A part without a row gets the wide distribution of
        all modes in the table: worse than a fitting size, better than a
        mismatching one.
        """
        dims = np.array([dimensions_px(crop) for crop in crops], dtype=np.float64)
        logs = np.log(dims.reshape(-1, 2) / self.px_per_mm)
        all_rows = np.array([row[:4] for modes in self.poses.values() for row in modes])
        everything = [
            (
                *all_rows[:, :2].mean(axis=0),
                *np.maximum(all_rows[:, :2].std(axis=0), MIN_SD),
            )
        ]
        out = np.empty((len(logs), len(parts)), dtype=np.float32)
        for j, part in enumerate(parts):
            modes = self.poses.get(part, everything)
            log_w = -np.log(len(modes))
            comp = np.empty((len(modes), len(logs)), dtype=np.float64)
            for m, mode in enumerate(modes):
                log_long, log_short, sd_long, sd_short = mode[:4]
                comp[m] = (
                    log_w
                    - np.log(sd_long)
                    - 0.5 * ((logs[:, 0] - log_long) / sd_long) ** 2
                    - np.log(sd_short)
                    - 0.5 * ((logs[:, 1] - log_short) / sd_short) ** 2
                )
            if len(modes) == 1:
                out[:, j] = comp[0]
            else:
                peak = comp.max(axis=0)
                out[:, j] = peak + np.log(np.sum(np.exp(comp - peak), axis=0))
        return out
