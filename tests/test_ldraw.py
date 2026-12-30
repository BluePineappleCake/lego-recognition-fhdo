import numpy as np
import pytest

from legorec.data.ldraw import load_ldraw, nominal_size_mm, outer_corners_mm


def _write_fake_ldraw(root):
    """Minimal LDraw tree: one box part composed from a subfile quad."""
    (root / "parts").mkdir(parents=True)
    (root / "p").mkdir(parents=True)
    # 40 x 20 LDU rectangle in XZ plane (16 x 8 mm), shifted along Y by parent
    (root / "p" / "face.dat").write_text(
        "0 Face primitive\n0 BFC CERTIFY CCW\n4 16  0 0 0  40 0 0  40 0 20  0 0 20\n",
        encoding="utf-8",
    )
    (root / "parts" / "3004.dat").write_text(
        "0 Brick 1 x 2\n"
        "0 BFC CERTIFY CCW\n"
        "1 16 0 0 0 1 0 0 0 1 0 0 0 1 face.dat\n"
        "0 BFC INVERTNEXT\n"
        "1 16 0 24 0 1 0 0 0 1 0 0 0 1 face.dat\n",
        encoding="utf-8",
    )


def test_load_ldraw_parses_subfiles_winding_and_description(tmp_path):
    _write_fake_ldraw(tmp_path)

    verts, tris, desc = load_ldraw(tmp_path, "3004", hires=False)

    assert desc == "Brick 1 x 2"
    assert verts.shape == (8, 3)
    assert tris.shape == (4, 3)
    # Second face was inverted via BFC INVERTNEXT -> opposite winding normal
    n0 = np.cross(
        verts[tris[0, 1]] - verts[tris[0, 0]], verts[tris[0, 2]] - verts[tris[0, 0]]
    )
    n1 = np.cross(
        verts[tris[2, 1]] - verts[tris[2, 0]], verts[tris[2, 2]] - verts[tris[2, 0]]
    )
    assert np.dot(n0, n1) < 0


def test_nominal_size_mm_computes_exact_dimensions_and_suffix_fallback(tmp_path):
    _write_fake_ldraw(tmp_path)

    assert nominal_size_mm("3004", tmp_path) == pytest.approx((16.0, 8.0, 9.6))
    # Suffix fallback: 3004b -> 3004.dat
    assert nominal_size_mm("3004b", tmp_path) == pytest.approx((16.0, 8.0, 9.6))

    with pytest.raises(FileNotFoundError, match="9999"):
        nominal_size_mm("9999", tmp_path)


def test_outer_corners_are_in_mm_with_z_up(tmp_path):
    _write_fake_ldraw(tmp_path)

    corners = outer_corners_mm("3004", tmp_path)

    assert corners.shape == (8, 3)
    assert corners.max(axis=0) == pytest.approx([16.0, 8.0, 0.0])
    assert corners.min(axis=0) == pytest.approx([0.0, 0.0, -9.6])  # LDraw: y is down
