import numpy as np
import pytest

from legorec.colour import Palette, brick_lab, card_gains, name_colour, sheet_gains
from legorec.colour.lab import (
    delta_e_2000,
    hex_to_lab,
    linear_to_lab,
    linear_to_srgb,
    srgb_to_linear,
)
from legorec.types import BrickCrop

# Rebrickable ids and RGB values of a few colours (colors.csv)
COLOURS = [
    (0, "Black", "05131D"),
    (1, "Blue", "0055BF"),
    (4, "Red", "C91A09"),
    (14, "Yellow", "F2CD37"),
    (15, "White", "FFFFFF"),
    (71, "Light Bluish Gray", "A0A5A9"),
    (72, "Dark Bluish Gray", "6C6E68"),
]


def _palette():
    return Palette(
        [c[0] for c in COLOURS],
        [c[1] for c in COLOURS],
        np.array([hex_to_lab(c[2]) for c in COLOURS]),
        [0] * len(COLOURS),
    )


def _rgb(hex_rgb):
    return np.array([int(hex_rgb[i : i + 2], 16) for i in (0, 2, 4)], np.uint8)


def _crop(rgb, size=80, lamp=(1.0, 1.0, 1.0), exposure=1.0):
    """A square brick of one colour under a coloured lamp, with a dark rim,
    a shadow stripe and a shiny spot, on a blue background."""
    linear = srgb_to_linear(rgb) * np.array(lamp) * exposure
    image = np.zeros((size + 40, size + 40, 3), np.uint8)
    image[:] = (40, 70, 160)  # background
    image[20:-20, 20:-20] = linear_to_srgb(linear)
    image[20:24, 20:-20] = linear_to_srgb(linear * 0.3)  # dark edge
    image[50:53, 30:90] = linear_to_srgb(linear * 0.5)  # stud shadow
    image[60:64, 60:64] = 255  # reflection
    mask = np.zeros(image.shape[:2], bool)
    mask[18:-18, 18:-18] = True  # a bit larger than the brick, like YOLO
    return BrickCrop(image=image, mask=mask, bbox=(0, 0, *image.shape[1::-1]))


def _card(lamp=(1.0, 1.0, 1.0), exposure=1.0, reflectance=0.18):
    linear = np.full((40, 40, 3), reflectance) * np.array(lamp) * exposure
    return linear_to_srgb(linear)


# --- colour maths ---------------------------------------------------------


@pytest.mark.parametrize(
    "lab1, lab2, expected",
    [  # test pairs 1, 7, 17 and 25 from Sharma et al. (2005)
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, 2.5, 0), (56, -27, -3), 31.9030),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ],
)
def test_delta_e_2000_matches_the_published_values(lab1, lab2, expected):
    assert delta_e_2000(np.array(lab1), np.array(lab2)) == pytest.approx(
        expected, abs=1e-4
    )


def test_lab_of_white_and_black():
    assert linear_to_lab(np.ones(3)) == pytest.approx([100, 0, 0], abs=1e-3)
    assert linear_to_lab(np.zeros(3)) == pytest.approx([0, 0, 0], abs=1e-3)


def test_srgb_round_trip():
    values = np.arange(256, dtype=np.uint8)
    assert (linear_to_srgb(srgb_to_linear(values)) == values).all()


# --- white balance --------------------------------------------------------


def test_card_gains_undo_lamp_and_exposure():
    lamp, exposure = (1.3, 1.0, 0.6), 0.7  # warm, dark photo
    gains = card_gains(_card(lamp, exposure))
    corrected = srgb_to_linear(_card(lamp, exposure)[0, 0]) * gains
    assert corrected == pytest.approx([0.18] * 3, rel=0.02)


def test_overexposed_card_is_refused():
    with pytest.raises(ValueError, match="overexposed"):
        card_gains(np.full((10, 10, 3), 255, np.uint8))


def test_almost_black_card_is_refused():
    with pytest.raises(ValueError, match="almost black"):
        card_gains(np.zeros((10, 10, 3), np.uint8))


def test_missing_grey_card_is_refused():
    paper = np.full((20, 20, 3), 200, np.uint8)
    with pytest.raises(ValueError, match="missing"):
        card_gains(paper, paper_rgb=paper)


def test_sheet_gains_refuses_sheet_without_grey_card():
    from test_segment import _fake_sheet

    # Dim the sheet below CLIPPED so the empty white paper is not caught by overexposure
    photo = (_fake_sheet().astype(np.float32) * 0.8).astype(np.uint8)
    with pytest.raises(ValueError, match="missing"):
        sheet_gains(photo)


def test_sheet_gains_needs_the_card_position(monkeypatch):
    from legorec.colour import white_balance

    monkeypatch.setattr(white_balance, "GREY_CARD_MM", None)
    with pytest.raises(ValueError, match="GREY_CARD_MM"):
        sheet_gains(np.zeros((100, 100, 3), np.uint8))


# --- measuring and naming -------------------------------------------------


def test_brick_lab_ignores_edge_shadow_and_reflection():
    red = _rgb("C91A09")
    measured = brick_lab(_crop(red), gains=None)
    assert delta_e_2000(measured, hex_to_lab("C91A09")) < 1.0


def test_empty_mask_raises_without_warning():
    import warnings

    empty = BrickCrop(
        image=np.zeros((20, 20, 3), np.uint8),
        mask=np.zeros((20, 20), bool),
        bbox=(0, 0, 20, 20),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="empty brick mask"):
            brick_lab(empty)


@pytest.mark.parametrize("cid, name, hex_rgb", COLOURS)
def test_every_colour_is_found_under_a_warm_dark_lamp(cid, name, hex_rgb):
    lamp, exposure = (1.25, 1.0, 0.7), 0.8
    crop = _crop(_rgb(hex_rgb), lamp=lamp, exposure=exposure)
    # card and brick are lit by the same lamp: the gains undo it for both
    gains = card_gains(_card(lamp, exposure))
    match = name_colour(crop, _palette(), gains)
    assert (match.colour_id, match.name) == (cid, name)


def test_without_white_balance_the_lamp_misleads():
    # a light grey brick under a strong orange lamp looks like yellow/tan,
    # i.e. not like a grey: this is why we need the card
    crop = _crop(_rgb("A0A5A9"), lamp=(1.5, 1.1, 0.4))
    assert name_colour(crop, _palette(), gains=None).colour_id != 71


def test_confidence_is_shared_by_close_colours():
    palette = _palette()
    between = (hex_to_lab("6C6E68") + hex_to_lab("A0A5A9")) / 2  # two greys
    best, second = palette.nearest(between, k=2)
    assert {best.colour_id, second.colour_id} == {71, 72}
    assert best.confidence < 0.7
    sure = palette.nearest(hex_to_lab("C91A09"))[0]
    assert sure.colour_id == 4 and sure.confidence > 0.9


# --- palette files --------------------------------------------------------


def test_palette_from_rebrickable_skips_pseudo_and_trans(tmp_path):
    csv = tmp_path / "colors.csv"
    csv.write_text(
        "id,name,rgb,is_trans,num_parts\n"
        "-1,[Unknown],0033B2,False,10\n"
        "4,Red,C91A09,False,100\n"
        "36,Trans-Red,C91A09,True,5\n"
        "9999,[No Color/Any Color],05131D,False,1\n",
        encoding="utf-8",
    )
    palette = Palette.from_rebrickable(csv)
    assert palette.ids == [4] and palette.names == ["Red"]
    with pytest.raises(KeyError):
        Palette.from_rebrickable(csv, ids=[4, 1])


def test_palette_csv_round_trip(tmp_path):
    palette = _palette()
    path = tmp_path / "p.csv"
    palette.to_csv(path)
    assert b"\r\n" not in path.read_bytes()
    again = Palette.from_csv(path)
    assert again.ids == palette.ids and again.names == palette.names
    assert again.lab == pytest.approx(palette.lab, abs=0.01)
    assert again.subset([4, 0]).names == ["Red", "Black"]


def test_palette_refuses_non_finite_lab(tmp_path):
    with pytest.raises(ValueError, match="non-finite"):
        Palette([4], ["Red"], np.array([[50.0, np.nan, 0.0]]), [1])
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("id,name,L,a,b,n_bricks\n4,Red,nan,0,0,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite"):
        Palette.from_csv(bad_csv)


def test_sheet_gains_find_the_card_on_a_sheet_photo():
    from test_segment import OFFSET, SCALE, _fake_sheet

    photo = _fake_sheet()
    card_mm = (180, 220, 50, 100)  # right of the brick area, between markers
    x0, x1, y0, y1 = ((v + OFFSET) * SCALE for v in card_mm)
    lamp = (1.3, 1.0, 0.6)
    photo[y0:y1, x0:x1] = _card(lamp)[0, 0][::-1]  # RGB -> BGR
    inner = (185, 215, 55, 95)  # a few mm inside the card
    gains = sheet_gains(photo, region_mm=inner)
    assert gains == pytest.approx(1 / np.array(lamp), rel=0.03)


def test_find_and_name_adds_colour_when_palette_given(monkeypatch):
    from test_segment import OFFSET, SCALE, _fake_sheet

    from legorec import pipeline
    from legorec.colour.white_balance import GREY_CARD_MM

    lamp = (1.25, 1.0, 0.7)
    photo = _fake_sheet()
    x0, x1, y0, y1 = (round((v + OFFSET) * SCALE) for v in GREY_CARD_MM)
    photo[y0 - 6 : y1 + 6, x0 - 6 : x1 + 6] = _card(lamp)[0, 0][::-1]
    crop = _crop(_rgb("C91A09"), lamp=lamp)

    class _DummyClassifier:
        def predict(self, crops):
            return [("3001", 0.95) for _ in crops]

    monkeypatch.setattr(pipeline, "bricks_on_sheet", lambda p, m=None: [crop])
    without = pipeline.find_and_name(photo, classifier=_DummyClassifier())
    assert len(without) == 1 and without[0].colour is None

    with_pal = pipeline.find_and_name(
        photo, classifier=_DummyClassifier(), palette=_palette()
    )
    assert len(with_pal) == 1
    assert with_pal[0].part == "3001"
    assert with_pal[0].colour is not None
    assert with_pal[0].colour.colour_id == 4
    assert with_pal[0].colour.name == "Red"


def test_find_bricks_cli_uses_palette_and_falls_back_without_grey_card(
    monkeypatch, capsys
):
    import importlib.util

    from test_segment import OFFSET, SCALE, _fake_sheet

    from legorec import pipeline
    from legorec.colour.white_balance import GREY_CARD_MM
    from legorec.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location(
        "find_bricks", REPO_ROOT / "scripts" / "find_bricks.py"
    )
    find_bricks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(find_bricks)

    lamp = (1.25, 1.0, 0.7)
    photo_with_card = _fake_sheet()
    x0, x1, y0, y1 = (round((v + OFFSET) * SCALE) for v in GREY_CARD_MM)
    photo_with_card[y0 - 6 : y1 + 6, x0 - 6 : x1 + 6] = _card(lamp)[0, 0][::-1]
    crop = _crop(_rgb("C91A09"), lamp=lamp)

    class _DummyClassifier:
        def predict(self, crops):
            return [("3001", 0.95) for _ in crops]

    monkeypatch.setattr(pipeline, "bricks_on_sheet", lambda p, m=None: [crop])
    monkeypatch.setattr(find_bricks, "bricks_on_sheet", lambda p, m=None: [crop])

    _, labels = find_bricks.run_on_photo(
        photo_with_card, _DummyClassifier(), None, _palette()
    )
    assert labels == ["3001 95% Red 100%"]

    # --no-shape with palette: colour only
    _, colour_only = find_bricks.run_on_photo(photo_with_card, None, None, _palette())
    assert colour_only == ["Red 100%"]

    # photo without grey card: warns and falls back to shape only
    photo_no_card = (_fake_sheet().astype(np.float32) * 0.8).astype(np.uint8)
    _, fallback = find_bricks.run_on_photo(
        photo_no_card, _DummyClassifier(), None, _palette()
    )
    assert fallback == ["3001 95%"]
    assert "grey card missing" in capsys.readouterr().out


def test_v3_sheet_uses_v3_grey_card_and_paper_regions():
    from test_segment import OFFSET, SCALE, _fake_sheet_v3

    from legorec.colour.white_balance import GREY_CARD_MM_V3, sheet_gains

    lamp = (1.2, 1.0, 0.75)
    photo = _fake_sheet_v3()
    x0, x1, y0, y1 = (round((v + OFFSET) * SCALE) for v in GREY_CARD_MM_V3)
    photo[y0 - 6 : y1 + 6, x0 - 6 : x1 + 6] = _card(lamp)[0, 0][::-1]

    gains = sheet_gains(photo)
    # Neutral white balance inverts the lamp tint
    assert np.allclose(gains / gains[1], [1.0 / 1.2, 1.0, 1.0 / 0.75], atol=0.05)


def test_a3_sheet_uses_its_own_grey_card_and_paper_regions():
    from test_segment import OFFSET, SCALE, _fake_sheet_a3

    from legorec.colour.white_balance import GREY_CARD_MM_A3, sheet_gains

    lamp = (1.2, 1.0, 0.75)
    photo = _fake_sheet_a3()
    with pytest.raises(ValueError, match="overexposed|missing"):  # no card yet
        sheet_gains(photo)
    x0, x1, y0, y1 = (round((v + OFFSET) * SCALE) for v in GREY_CARD_MM_A3)
    photo[y0 - 6 : y1 + 6, x0 - 6 : x1 + 6] = _card(lamp)[0, 0][::-1]

    gains = sheet_gains(photo)
    assert np.allclose(gains / gains[1], [1.0 / 1.2, 1.0, 1.0 / 0.75], atol=0.05)
