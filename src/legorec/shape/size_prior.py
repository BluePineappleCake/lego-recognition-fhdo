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
POSE_DIFF_MM = 1.5  # minimum difference (mm) between flat and side-lying pose
PRIOR_STRENGTH = 5.0  # weight of the LDraw estimate when a pose has few crops
OUTLIER_LOG_DIST = 0.25  # drops gross outliers like two touching bricks
# touching bricks can be partly covered by a neighbour (only shrinks visible size)
OCCLUSION_PROB = 0.15
OCCLUSION_SD = 0.45  # one-sided lower spread in log-mm (~50% visible at 1.5 sd)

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


def _occluded_log_density(
    logs: np.ndarray,
    log_long: float,
    log_short: float,
    sd_long: float,
    sd_short: float,
    norm_ll: np.ndarray,
) -> np.ndarray:
    """Mixture of the normal size density and an asymmetric lower-tail component.

    Partial occlusion by a neighbouring brick can shrink a brick's visible
    outline, never enlarge it. Keeping the upper tail sharp avoids confusing a
    small brick with a huge one while stopping a half-covered brick from being
    crushed by a 10-sigma lower-tail penalty.
    """
    sd_l_low = max(sd_long, OCCLUSION_SD)
    sd_s_low = max(sd_short, OCCLUSION_SD)
    sl = np.where(logs[:, 0] < log_long, sd_l_low, sd_long)
    ss = np.where(logs[:, 1] < log_short, sd_s_low, sd_short)
    occ_ll = (
        -np.log(0.5 * (sd_long + sd_l_low))
        - 0.5 * ((logs[:, 0] - log_long) / sl) ** 2
        - np.log(0.5 * (sd_short + sd_s_low))
        - 0.5 * ((logs[:, 1] - log_short) / ss) ** 2
    )
    a = np.log(1.0 - OCCLUSION_PROB) + norm_ll
    b = np.log(OCCLUSION_PROB) + occ_ll
    peak = np.maximum(a, b)
    return peak + np.log(np.exp(a - peak) + np.exp(b - peak))


def _median_and_sd(values: np.ndarray) -> tuple[float, float]:
    """Median and robust spread (1.4826 x median absolute deviation).

    Robust, because a few bad crops (two touching bricks found as one) would
    blow up a plain standard deviation.
    """
    median = float(np.median(values))
    sd = 1.4826 * float(np.median(np.abs(values - median)))
    return median, max(sd, MIN_SD)


def physical_poses(long_mm: float, short_mm: float, height_mm: float):
    """Resting poses of a part as (floor_long, floor_short, thickness) in mm.

    Always includes the flat pose (L, W) with thickness H. If resting on the
    long side gives a different footprint sorted(L, H), include that too so a
    side-lying brick gets its own mode instead of stretching one Gaussian.
    """
    flat = (max(long_mm, short_mm), min(long_mm, short_mm), height_mm)
    side = (max(long_mm, height_mm), min(long_mm, height_mm), short_mm)
    poses = [flat]
    if abs(side[0] - flat[0]) > POSE_DIFF_MM or abs(side[1] - flat[1]) > POSE_DIFF_MM:
        poses.append(side)
    return poses


def _predict_pose_logs(poses, coef: np.ndarray) -> np.ndarray:
    """Predicted log(long, short) in mm for each (a, b, thickness) pose."""
    preds = np.array(
        [[coef[0] * a + coef[1] * t, coef[0] * b + coef[1] * t] for a, b, t in poses],
        dtype=np.float64,
    )
    return np.log(np.maximum(preds, 1.0))


def _assign_to_poses(
    dims, poses, coef: np.ndarray, cutoff_sq=2.0 * OUTLIER_LOG_DIST**2
):
    """Assign measured (long, short) pairs to their nearest pose, skipping outliers."""
    clusters = [[] for _ in poses]
    inliers = []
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


def _shrink_pose(pts, pred_log: np.ndarray, cal_sd, prior_strength: float) -> Row:
    """Blend measured pose crops with the LDraw estimate when n is small."""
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


def _fit_projection_law(dimensions_mm_per_part, nominal_mm):
    """Fit measured = a * nominal + b * thickness across all measured poses.

    Assigns each crop to its nearest pose (dropping gross outliers) and solves
    least squares. Returns (coef, cal_sd_long, cal_sd_short).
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
        """Fit a flat + side-lying size prior using LDraw dimensions.

        Separates upright and side-lying measurements into two modes per part
        and fills unmeasured parts from the fitted linear projection law.
        Poses with few measured crops are pulled toward the LDraw estimate so
        small groups do not overfit.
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
        touch = np.array([getattr(crop, "touching", False) for crop in crops], bool)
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
                norm_ll = (
                    -np.log(sd_long)
                    - 0.5 * ((logs[:, 0] - log_long) / sd_long) ** 2
                    - np.log(sd_short)
                    - 0.5 * ((logs[:, 1] - log_short) / sd_short) ** 2
                )
                if touch.any():
                    occ_ll = _occluded_log_density(
                        logs, log_long, log_short, sd_long, sd_short, norm_ll
                    )
                    comp[m] = log_w + np.where(touch, occ_ll, norm_ll)
                else:
                    comp[m] = log_w + norm_ll
            if len(modes) == 1:
                out[:, j] = comp[0]
            else:
                peak = comp.max(axis=0)
                out[:, j] = peak + np.log(np.sum(np.exp(comp - peak), axis=0))
        return out
