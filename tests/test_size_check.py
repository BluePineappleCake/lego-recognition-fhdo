import importlib.util

import cv2
from test_bricks import _red_pixels
from test_segment import _fake_sheet

from legorec.data import sheets
from legorec.data.sheets import SheetPhoto
from legorec.paths import REPO_ROOT
from legorec.segment import bricks


def _size_check():
    spec = importlib.util.spec_from_file_location(
        "size_check", REPO_ROOT / "scripts" / "size_check.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_unreadable_photo_is_skipped_not_fatal(tmp_path, monkeypatch, capsys):
    good = tmp_path / "IMG_1.png"
    cv2.imwrite(str(good), _fake_sheet())
    broken = tmp_path / "IMG_2.jpg"
    broken.write_bytes(b"not a jpeg")
    photos = [
        SheetPhoto(str(good), "3001", "3001 brick 2x4", "3001_IMG_1"),
        SheetPhoto(str(broken), "3001", "3001 brick 2x4", "3001_IMG_2"),
        SheetPhoto(str(broken), "3002", "3002 brick 2x3", "3002_IMG_2"),
    ]
    monkeypatch.setattr(sheets, "index_sheet_photos", lambda root: photos)
    monkeypatch.setattr(
        sheets, "load_or_create_sheet_split", lambda photos: ({"train": photos}, "x")
    )
    monkeypatch.setattr(
        bricks, "brick_masks", lambda area, model=None: _red_pixels(area)
    )

    crops = _size_check().train_sheet_crops()

    assert len(crops["3001"]) == 2  # the two bricks of the readable photo
    assert crops["3002"] == []  # no usable photo: main() names the part
    assert "3001_IMG_2" in capsys.readouterr().out
