"""Colour maths: sRGB <-> linear RGB -> CIE Lab, and the colour distance
CIEDE2000 (delta E). No OpenCV here: its 8-bit Lab is rounded and scaled, and
we compare colours that differ by only a few units (dark vs light grey).

Linear RGB: the camera's 8-bit values with the sRGB gamma removed, 0 to 1.
Light adds up linearly only there, so white balance happens on linear RGB.

Lab: L = lightness 0 (black) to 100 (white), a = green (-) to red (+),
b = blue (-) to yellow (+). D65 white, the white point of sRGB.

delta E 2000: distance between two Lab colours. About 1 is the smallest
difference a person sees, more than 10 is clearly another colour.
"""

import numpy as np

# sRGB (D65) -> XYZ, IEC 61966-2-1
_RGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ]
)
_WHITE_D65 = _RGB_TO_XYZ.sum(axis=1)  # XYZ of RGB (1, 1, 1)


def srgb_to_linear(rgb8: np.ndarray) -> np.ndarray:
    """8-bit sRGB (any shape, last axis RGB) -> linear RGB 0..1 (float64)."""
    c = np.asarray(rgb8, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Linear RGB 0..1 -> 8-bit sRGB (uint8), clipped."""
    c = np.clip(np.asarray(linear, np.float64), 0, 1)
    c = np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)
    return np.round(c * 255).astype(np.uint8)


def linear_to_lab(linear: np.ndarray) -> np.ndarray:
    """Linear RGB (..., 3) -> CIE Lab (..., 3), D65."""
    xyz = np.asarray(linear, np.float64) @ _RGB_TO_XYZ.T / _WHITE_D65
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], axis=-1)


def hex_to_lab(hex_rgb: str) -> np.ndarray:
    """'C91A09' or '#C91A09' -> Lab (3,)."""
    h = hex_rgb.lstrip("#")
    rgb = [int(h[i : i + 2], 16) for i in (0, 2, 4)]
    return linear_to_lab(srgb_to_linear(np.array(rgb)))


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 distance between Lab colours; broadcasts like numpy.

    Formulas and test values: G. Sharma, W. Wu, E. N. Dalal, "The CIEDE2000
    color-difference formula", Color Res. Appl. 30 (2005).
    """
    lab1, lab2 = np.asarray(lab1, np.float64), np.asarray(lab2, np.float64)
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c_mean = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(c_mean**7 / (c_mean**7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360

    dL = L2 - L1
    dC = c2p - c1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, np.where(dh < -180, dh + 360, dh))
    dh = np.where(c1p * c2p == 0, 0, dh)
    dH = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh / 2))

    L_mean = (L1 + L2) / 2
    cp_mean = (c1p + c2p) / 2
    h_sum = h1p + h2p
    h_mean = np.where(
        np.abs(h1p - h2p) <= 180,
        h_sum / 2,
        np.where(h_sum < 360, (h_sum + 360) / 2, (h_sum - 360) / 2),
    )
    h_mean = np.where(c1p * c2p == 0, h_sum, h_mean)

    t = (
        1
        - 0.17 * np.cos(np.radians(h_mean - 30))
        + 0.24 * np.cos(np.radians(2 * h_mean))
        + 0.32 * np.cos(np.radians(3 * h_mean + 6))
        - 0.20 * np.cos(np.radians(4 * h_mean - 63))
    )
    s_l = 1 + 0.015 * (L_mean - 50) ** 2 / np.sqrt(20 + (L_mean - 50) ** 2)
    s_c = 1 + 0.045 * cp_mean
    s_h = 1 + 0.015 * cp_mean * t
    d_theta = 30 * np.exp(-(((h_mean - 275) / 25) ** 2))
    r_c = 2 * np.sqrt(cp_mean**7 / (cp_mean**7 + 25.0**7))
    r_t = -np.sin(np.radians(2 * d_theta)) * r_c

    return np.sqrt(
        (dL / s_l) ** 2
        + (dC / s_c) ** 2
        + (dH / s_h) ** 2
        + r_t * (dC / s_c) * (dH / s_h)
    )
