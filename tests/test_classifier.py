import numpy as np
import pytest

torch = pytest.importorskip("torch")

from legorec.shape import classifier as shape_classifier
from legorec.shape.classifier import ShapeClassifier, load_classifier
from legorec.shape.model import SmallCNN, save_checkpoint
from legorec.types import BrickCrop

PARTS = ["3001", "3002", "3003"]


def _save_tiny_checkpoint(path):
    """An untrained model, saved the same way as by scripts/train_shape.py."""
    model = SmallCNN(len(PARTS), width=8)
    config = {"size": 96, "width": 8, "dropout": 0.3}
    names = {p: f"brick {p}" for p in PARTS}
    save_checkpoint(path, model, PARTS, names, config, "test")
    return path


def _crop_with_two_bricks():
    """Like a crop from segmentation: the mask marks one brick, a neighbour
    brick is also visible in the cut-out but must be ignored."""
    image = np.full((120, 160, 3), 220, np.uint8)
    image[30:90, 20:100] = (200, 30, 30)  # our brick (red)
    image[10:40, 120:150] = (30, 30, 200)  # neighbour (blue)
    mask = np.zeros((120, 160), bool)
    mask[30:90, 20:100] = True
    return BrickCrop(image=image, mask=mask, bbox=(500, 300, 160, 120))


def test_predict_returns_part_and_confidence(tmp_path):
    classifier = load_classifier(_save_tiny_checkpoint(tmp_path / "shape.pt"))

    [(part, confidence)] = classifier.predict([_crop_with_two_bricks()])

    assert part in PARTS
    assert isinstance(confidence, float) and 0 < confidence <= 1


def test_top_k_and_scores_agree_with_predict(tmp_path):
    classifier = load_classifier(_save_tiny_checkpoint(tmp_path / "shape.pt"))
    crops = [_crop_with_two_bricks()] * 2

    top = classifier.top_k(crops, k=3)
    scores = classifier.scores(crops)

    assert len(top) == 2 and len(top[0]) == 3
    assert abs(sum(p for _, p in top[0]) - 1) < 1e-5
    assert scores.shape == (2, len(PARTS))
    assert top[0][0] == classifier.predict(crops)[0]
    assert PARTS[int(scores[0].argmax())] == top[0][0][0]


def test_missing_model_gives_a_helpful_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LEGOREC_SHAPE_MODEL", str(tmp_path / "does_not_exist.pt"))
    with pytest.raises(FileNotFoundError, match="LEGOREC_SHAPE_MODEL"):
        load_classifier()


def test_photo_without_bricks_gives_an_empty_list(tmp_path):
    classifier = ShapeClassifier(_save_tiny_checkpoint(tmp_path / "shape.pt"))
    assert classifier.predict([]) == []
    assert classifier.scores([]).shape == (0, len(PARTS))


def test_checkpoint_of_a_real_run_loads_without_pickled_code(tmp_path):
    """train_shape.py saves asdict(TrainConfig); load_checkpoint only accepts
    plain values (weights_only=True), so every setting must be one."""
    from dataclasses import asdict

    from legorec.shape.model import load_checkpoint
    from legorec.shape.training import TrainConfig

    model = SmallCNN(len(PARTS), width=8)
    path = tmp_path / "run.pt"
    names = {p: f"brick {p}" for p in PARTS}
    config = asdict(TrainConfig(width=8))
    save_checkpoint(path, model, PARTS, names, config, "test")
    assert load_checkpoint(path)["cfg"] == config


def test_checkpoint_stores_its_preprocessing(tmp_path):
    from legorec.shape.model import load_checkpoint
    from legorec.shape.preprocess import PREPROCESS_VERSION

    path = _save_tiny_checkpoint(tmp_path / "shape.pt")
    assert load_checkpoint(path)["preprocess"] == PREPROCESS_VERSION


def _with_preprocess_version(path, version):
    """Rewrite a checkpoint as if it came from code with another preprocessing
    (version None: from before checkpoints stored it)."""
    saved = torch.load(path, weights_only=True)
    if version is None:
        del saved["preprocess"]
    else:
        saved["preprocess"] = version
    torch.save(saved, path)
    return path


def test_a_model_of_other_preprocessing_loads_with_a_warning(tmp_path):
    path = _with_preprocess_version(_save_tiny_checkpoint(tmp_path / "s.pt"), "mask1")
    with pytest.warns(UserWarning, match="mask1"):
        ShapeClassifier(path)


def test_an_older_checkpoint_without_the_version_loads_quietly(tmp_path):
    import warnings

    path = _with_preprocess_version(_save_tiny_checkpoint(tmp_path / "s.pt"), None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ShapeClassifier(path)
    assert not [w for w in caught if "preprocessing" in str(w.message)]


def test_size_prior_is_on_by_default_and_can_be_switched_off(tmp_path, monkeypatch):
    from legorec.shape import size_prior

    table = tmp_path / "sizes.csv"
    size_prior.SizePrior.fit({"3001": [(36.0, 18.0)] * 5}).save(table)
    monkeypatch.setattr(shape_classifier, "TABLE", table)
    checkpoint = _save_tiny_checkpoint(tmp_path / "shape.pt")
    assert load_classifier(checkpoint, device="cpu").size_prior is not None
    off = load_classifier(checkpoint, device="cpu", size_prior=None)
    assert off.size_prior is None
    monkeypatch.setattr(shape_classifier, "TABLE", tmp_path / "missing.csv")
    assert load_classifier(checkpoint, device="cpu").size_prior is None


def test_size_prior_picks_the_part_of_the_right_size(tmp_path):
    """The CNN gives both parts the same score: then the measured size alone
    decides, and it must decide for the part of that size (the prior is added
    to the scores, not subtracted)."""
    from test_shape_model import _rectangle_crop

    from legorec.shape.size_prior import SizePrior

    model = SmallCNN(2, width=8)
    torch.nn.init.zeros_(model.fc.weight)  # every crop: score 0 for each part
    torch.nn.init.zeros_(model.fc.bias)
    path = tmp_path / "shape.pt"
    config = {"size": 96, "width": 8, "dropout": 0.3}
    save_checkpoint(path, model, ["3003", "3004"], {}, config, "test")
    prior = SizePrior.fit(
        {  # brick 1x2: 20 x 10 mm, brick 2x2: 20 x 18 mm
            "3004": [(20.0, 10.0), (20.4, 10.2), (19.7, 9.9)],
            "3003": [(20.0, 18.0), (19.6, 17.8), (20.3, 18.3)],
        }
    )
    classifier = ShapeClassifier(path, size_prior=prior)

    answers = classifier.predict([_rectangle_crop(20, 10), _rectangle_crop(20, 18)])

    assert [part for part, _ in answers] == ["3004", "3003"]


def test_pipeline_names_every_brick_it_finds(tmp_path, monkeypatch):
    from legorec import pipeline

    crops = [_crop_with_two_bricks()] * 3
    monkeypatch.setattr(pipeline, "bricks_on_sheet", lambda photo, model=None: crops)
    classifier = ShapeClassifier(_save_tiny_checkpoint(tmp_path / "shape.pt"))

    found = pipeline.find_and_name(np.zeros((10, 10, 3), np.uint8), classifier)

    assert len(found) == 3 and found[0].crop is crops[0]
    assert (found[0].part, found[0].confidence) == classifier.predict(crops)[0]


def test_predict_multiview_fuses_scores_and_keeps_top_size_prior(tmp_path):
    from test_shape_model import _rectangle_crop

    from legorec.shape.size_prior import SizePrior

    model = SmallCNN(2, width=8)
    torch.nn.init.zeros_(model.fc.weight)
    torch.nn.init.zeros_(model.fc.bias)
    path = tmp_path / "shape.pt"
    save_checkpoint(
        path, model, ["3003", "3004"], {}, {"size": 96, "width": 8, "dropout": 0.3}, "t"
    )
    prior = SizePrior.fit({"3004": [(20.0, 10.0)] * 3, "3003": [(20.0, 18.0)] * 3})
    classifier = ShapeClassifier(path, size_prior=prior)

    # Top crop is 1x2 (3004); side crop is oversized (would look like 3003 if prior used it)
    top_crops = [_rectangle_crop(20, 10)]
    side_crops = [_rectangle_crop(20, 18)]
    assert classifier.predict_multiview(top_crops, side_crops)[0][0] == "3004"

    # None side crop (rejected by quality gate) falls back cleanly to top-only
    assert classifier.predict_multiview(top_crops, [None]) == classifier.predict(
        top_crops
    )

    # Multiple side views (e.g. two opposite angles), with one gated out
    multi = classifier.predict_multiview(top_crops, [[None], side_crops])
    single = classifier.predict_multiview(top_crops, side_crops)
    assert multi == single

    # exact outlines replace the size prior, NaN (no side view) keeps it
    outlines = np.array([[5.0, 0.0], [np.nan, np.nan]])
    answers = classifier.predict_multiview(
        top_crops * 2, side_crops * 2, outlines=outlines
    )
    assert answers[0] == ("3003", pytest.approx(1 / (1 + np.exp(-5)), abs=1e-4))
    assert answers[1] == single[0]

    with pytest.raises(ValueError, match="side crop"):
        classifier.predict_multiview(top_crops, [])


def test_calibration_scales_scores_and_loads_only_with_size_prior(
    tmp_path, monkeypatch
):
    import json

    from legorec.shape import size_prior

    table = tmp_path / "sizes.csv"
    size_prior.SizePrior.fit({"3001": [(36.0, 18.0)] * 5}).save(table)
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"cnn_scale": 0.5, "prior_scale": 0.5}), encoding="utf-8")
    monkeypatch.setattr(shape_classifier, "TABLE", table)
    monkeypatch.setattr(shape_classifier, "CALIBRATION", cal)
    ckpt = _save_tiny_checkpoint(tmp_path / "shape.pt")

    calibrated = load_classifier(ckpt, device="cpu")
    uncalibrated = load_classifier(ckpt, device="cpu", calibration=None)
    no_prior = load_classifier(ckpt, device="cpu", size_prior=None)

    assert (calibrated.cnn_scale, calibrated.prior_scale) == (0.5, 0.5)
    assert (uncalibrated.cnn_scale, uncalibrated.prior_scale) == (1.0, 1.0)
    assert (no_prior.cnn_scale, no_prior.prior_scale) == (1.0, 1.0)

    crops = [_crop_with_two_bricks()]
    np.testing.assert_allclose(
        calibrated.scores(crops), 0.5 * uncalibrated.scores(crops), rtol=1e-5
    )
    # Scaling by 0.5 keeps the same top-1 part but softens confidence
    p_cal = calibrated.predict(crops)[0]
    p_raw = uncalibrated.predict(crops)[0]
    assert p_cal[0] == p_raw[0] and p_cal[1] <= p_raw[1] + 1e-6
    assert calibrated.predict_multiview(crops, [None]) == calibrated.predict(crops)

    with pytest.raises(ValueError, match="positive"):
        ShapeClassifier(ckpt, cnn_scale=0.0)
