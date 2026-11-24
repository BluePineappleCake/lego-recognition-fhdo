import importlib.util
import zipfile

from legorec.paths import REPO_ROOT

DRAFT = "0 0.10000 0.10000 0.20000 0.10000 0.20000 0.20000\n"
CORRECTED = "0 0.30000 0.30000 0.50000 0.30000 0.50000 0.50000\n"
# the same draft as CVAT exports it: other decimals, not changed
DRAFT_FROM_CVAT = "0 0.100000 0.100000 0.200000 0.100000 0.200000 0.200000\n"


def _cvat_labels():
    spec = importlib.util.spec_from_file_location(
        "cvat_labels", REPO_ROOT / "scripts" / "cvat_labels.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _export_with_drafts(data, names):
    """What export_yolo.py writes: one image and one draft label per photo."""
    for kind in ("images", "labels"):
        (data / kind / "val").mkdir(parents=True)
    for name in names:
        (data / "images" / "val" / f"{name}.jpg").write_bytes(b"")
        (data / "labels" / "val" / f"{name}.txt").write_text(DRAFT)


def _cvat_export(path, labels: dict[str, str]):
    """A CVAT task export: a label file for every photo of the task."""
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in labels.items():
            archive.writestr(f"labels/train/{name}.txt", text)
    return path


def test_unpack_stores_only_the_labels_changed_in_cvat(tmp_path, monkeypatch):
    cvat = _cvat_labels()
    fixed = tmp_path / "fixed"
    monkeypatch.setattr(cvat, "FIXED_DIR", fixed)
    data = tmp_path / "yolo_bricks"
    names = ["3001_IMG_1", "3001_IMG_2", "3001_IMG_3"]
    _export_with_drafts(data, names)
    cvat.pack(data, names)  # upload.zip: the three drafts
    export = _cvat_export(
        tmp_path / "task.zip",
        {"3001_IMG_1": CORRECTED, "3001_IMG_2": DRAFT_FROM_CVAT, "3001_IMG_3": DRAFT},
    )

    cvat.unpack(data, export)

    assert [p.name for p in fixed.iterdir()] == ["3001_IMG_1.txt"]
    assert (data / "labels" / "val" / "3001_IMG_1.txt").read_text() == CORRECTED

    cvat.unpack(data, export, all_checked=True)  # all looked at: keep all
    assert len(list(fixed.iterdir())) == 3


def test_a_deleted_polygon_counts_as_a_change():
    cvat = _cvat_labels()
    two = DRAFT + CORRECTED
    assert cvat.same_label(DRAFT_FROM_CVAT, DRAFT)
    assert not cvat.same_label(DRAFT, two)
    assert not cvat.same_label(two, CORRECTED + DRAFT)  # other order
