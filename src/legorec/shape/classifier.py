"""Use a trained shape model on new bricks.

    from legorec.shape.classifier import load_classifier

    classifier = load_classifier()           # models/shape.pt + size prior
    classifier.predict(crops)                # [("3001", 0.93), ("3022", 0.71)]
    classifier.top_k(crops, k=3)             # the 3 most likely parts per crop
    classifier.scores(crops)                 # raw scores, N crops x parts

`crops` are BrickCrops: from a sheet photo (legorec.segment.bricks_on_sheet)
or from images with one brick each (legorec.segment.single). Every crop goes
through legorec.shape.preprocess.preprocess_crop, as in training.

The size prior only fits crops of a sheet photo (8 px/mm): the size of the
brick in mm weighs the answer (docs/experiments.md, 2026-11-21: ~56 % ->
~83 % on our test photos). For single images (unknown scale) use a classifier
without it: load_classifier(size_prior=None).

Confidences are softmax probabilities (0..1). When `data/reference/calibration.json`
is present (fitted on val sheet photos by `scripts/calibrate.py`), `load_classifier`
scales the fused scores so confidences stay close to real-sheet accuracy.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import torch

from legorec.paths import REPO_ROOT, shape_model_path
from legorec.shape.augment import normalize
from legorec.shape.model import SmallCNN, check_supported, load_checkpoint
from legorec.shape.preprocess import PREPROCESS_VERSION, preprocess_crop
from legorec.shape.size_prior import TABLE, SizePrior
from legorec.types import BrickCrop

CALIBRATION = REPO_ROOT / "data" / "reference" / "calibration.json"


def load_calibration(path: str | Path | None = None) -> tuple[float, float]:
    """Read (cnn_scale, prior_scale) fitted by scripts/calibrate.py."""
    data = json.loads(Path(path or CALIBRATION).read_text(encoding="utf-8"))
    return float(data["cnn_scale"]), float(data["prior_scale"])


def load_classifier(
    checkpoint: str | Path | None = None,
    device: str | None = None,
    size_prior="auto",
    calibration="auto",
) -> "ShapeClassifier":
    """The team's shape model, ready to use.

    checkpoint: a .pt file from scripts/train_shape.py, default models/shape.pt
        (or $LEGOREC_SHAPE_MODEL). Copy the checkpoint the team agreed on there.
    device: "cuda" or "cpu", default: the GPU if there is one
    size_prior: "auto" (default): the table data/reference/part_sizes.csv if it
        exists. None: off (for images that are not from a sheet photo).
    calibration: "auto" (default): load cnn_scale and prior_scale from
        data/reference/calibration.json when size_prior is on and the file
        exists. None: uncalibrated (1.0, 1.0). Or a (cnn_scale, prior_scale)
        pair or path to a JSON file.
    """
    checkpoint = Path(checkpoint or shape_model_path())
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"no shape model at {checkpoint}. Download one from W&B "
            "(artifact 'shape-cnn') or copy one from models/ to models/shape.pt, "
            "or set LEGOREC_SHAPE_MODEL."
        )
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if size_prior == "auto":
        size_prior = SizePrior.load() if TABLE.exists() else None
    if calibration == "auto":
        scales = (
            load_calibration(CALIBRATION)
            if size_prior is not None and CALIBRATION.exists()
            else (1.0, 1.0)
        )
    elif calibration is None:
        scales = (1.0, 1.0)
    elif isinstance(calibration, (str, Path)):
        scales = load_calibration(calibration)
    else:
        scales = (float(calibration[0]), float(calibration[1]))
    return ShapeClassifier(
        checkpoint,
        device=device,
        size_prior=size_prior,
        cnn_scale=scales[0],
        prior_scale=scales[1],
    )


class ShapeClassifier:
    """A trained model plus everything needed to use it on new bricks.

    Loads a checkpoint written by legorec.shape.model.save_checkpoint and
    preprocesses every crop as in training.

    size_prior: legorec.shape.size_prior.SizePrior or None. If given, every
        answer also weighs how well the measured size fits each part. Only for
        crops of a sheet photo (known px per mm).
    """

    def __init__(
        self,
        checkpoint: str | Path,
        device: str = "cpu",
        size_prior=None,
        cnn_scale: float = 1.0,
        prior_scale: float = 1.0,
    ):
        if cnn_scale <= 0 or prior_scale <= 0:
            raise ValueError(
                f"cnn_scale and prior_scale must be positive ({cnn_scale}, {prior_scale})"
            )
        saved = load_checkpoint(checkpoint, device)
        check_supported(saved)
        _warn_if_other_preprocessing(saved, checkpoint)
        config = saved["cfg"]

        self.parts = list(saved["parts"])  # part numbers in the order of the outputs
        self.names = saved.get("names", {})  # part number -> readable name
        self.size = config["size"]

        self.model = SmallCNN(len(self.parts), config["width"], config["dropout"])
        self.model.load_state_dict(saved["model"])
        self.model.to(device).eval()
        self.device = device
        self.size_prior = size_prior
        self.cnn_scale = float(cnn_scale)
        self.prior_scale = float(prior_scale)

    def predict(self, crops: list[BrickCrop]) -> list[tuple[str, float]]:
        """The most likely part of every crop, e.g. [("3001", 0.93), ("3022", 0.71)]."""
        return [best[0] for best in self.top_k(crops, k=1)]

    def top_k(
        self, crops: list[BrickCrop], k: int = 3
    ) -> list[list[tuple[str, float]]]:
        """The k most likely parts of every crop, with their probabilities."""
        probabilities = torch.from_numpy(self.scores(crops)).softmax(dim=1)
        top_probs, top_indices = probabilities.topk(min(k, len(self.parts)), dim=1)
        return [
            [(self.parts[i], float(p)) for i, p in zip(indices, probs)]
            for indices, probs in zip(top_indices.tolist(), top_probs.tolist())
        ]

    def scores(self, crops: list[BrickCrop]) -> np.ndarray:
        """Raw scores (N crops x parts), with the size prior if there is one.
        For evaluations that need every score; softmax gives probabilities."""
        scores = self.cnn_scale * self.scores_raw(crops)
        if self.size_prior is not None and crops:
            scores = scores + self.prior_scale * self.size_prior.log_likelihood(
                crops, self.parts
            )
        return scores

    def scores_raw(self, crops: list[BrickCrop]) -> np.ndarray:
        """Raw CNN scores (N crops x parts), without the size prior."""
        return self._model_scores([preprocess_crop(c, self.size) for c in crops])

    def predict_multiview(
        self,
        crops: list[BrickCrop],
        side_crops: list[BrickCrop | None] | list[list[BrickCrop | None]],
        side_weight: float = 0.5,
        outlines: np.ndarray | None = None,
    ) -> list[tuple[str, float]]:
        """Combine top-down crops with matched angled-view crops of the same bricks.

        `side_crops` can be a single side view (one entry per brick) or a list
        of several side views (e.g. from opposite angles). For each brick, raw
        CNN logits of all valid (non-None) side views are averaged and fused as
        `(1 - side_weight) * top + side_weight * side_mean` (bricks without a
        valid side view fall back to top-only). The size prior is applied only
        to the top-down `crops`.

        `outlines` (bricks x parts, from legorec.shape.outlines.outline_scores)
        replaces the size prior where it is not NaN.
        """
        if not crops:
            return []
        views = (
            list(side_crops)
            if side_crops and isinstance(side_crops[0], (list, tuple))
            else [side_crops]
        )
        for view in views:
            if len(view) != len(crops):
                raise ValueError(
                    f"need one side crop per brick ({len(crops)} != {len(view)})"
                )

        fused = self.scores_raw(crops).copy()
        valid_pairs = [
            (i, sc) for view in views for i, sc in enumerate(view) if sc is not None
        ]
        if valid_pairs:
            side_scores = self.scores_raw([sc for _, sc in valid_pairs])
            sums = np.zeros_like(fused)
            counts = np.zeros(len(crops), dtype=np.int32)
            for row, (idx, _) in enumerate(valid_pairs):
                sums[idx] += side_scores[row]
                counts[idx] += 1
            has_side = counts > 0
            fused[has_side] = (1.0 - side_weight) * fused[has_side] + side_weight * (
                sums[has_side] / counts[has_side, None]
            )
        fused = self.cnn_scale * fused
        if self.size_prior is not None:
            prior = self.prior_scale * self.size_prior.log_likelihood(crops, self.parts)
            if outlines is not None:
                prior = np.where(np.isnan(outlines), prior, outlines)
            fused = fused + prior
        probs = torch.from_numpy(fused).softmax(dim=1)
        top_probs, top_indices = probs.max(dim=1)
        return [
            (self.parts[int(i)], float(p))
            for i, p in zip(top_indices.tolist(), top_probs.tolist())
        ]

    @torch.no_grad()
    def _model_scores(self, arrays, batch_size=256) -> np.ndarray:
        """Preprocessed arrays -> scores of the network (N x parts)."""
        if not arrays:  # e.g. no brick found on a photo
            return np.empty((0, len(self.parts)), np.float32)
        out = []
        for start in range(0, len(arrays), batch_size):
            batch = np.stack(arrays[start : start + batch_size])
            images = normalize(torch.from_numpy(batch).unsqueeze(1))
            out.append(self.model(images.to(self.device)).cpu())
        return torch.cat(out).numpy()


def _warn_if_other_preprocessing(saved: dict, checkpoint) -> None:
    """Warn if the model was trained on crops preprocessed another way.

    It still loads: a small change of preprocess.py may hardly matter, and
    old models should stay comparable. But its answers can be worse than in
    training. Checkpoints from before 2026-11-24 do not store the version.
    """
    trained_with = saved.get("preprocess")
    if trained_with is not None and trained_with != PREPROCESS_VERSION:
        warnings.warn(
            f"{Path(checkpoint).name} was trained with preprocessing "
            f"{trained_with!r}, this code uses {PREPROCESS_VERSION!r}: its "
            "answers can be worse than in training. Train it again, or use the "
            "code of that time (git log src/legorec/shape/preprocess.py).",
            stacklevel=3,
        )
