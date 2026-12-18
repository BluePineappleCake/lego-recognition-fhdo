"""The LEGO colours we choose from, and the nearest one to a measured colour.

Colour ids and names are Rebrickable's (colors.csv from
https://rebrickable.com/downloads/), so the inventory can be compared with
set part lists directly (legorec.sets).

Two sources of reference colours, one file format:

- nominal: Rebrickable's RGB value of each colour. Good to start, but a
  photo of real plastic differs from it (gloss, camera, print of the card).
  `Palette.from_rebrickable("colors.csv", ids=[...])`
- measured: the median Lab of many bricks of known colour on our white-
  balanced sheet photos (scripts/measure_colours.py). This is what the
  README means by "the nearest measured LEGO colour".
  `Palette.from_csv("data/reference/lego_colours.csv")`

File format (data/reference/lego_colours.csv): id,name,L,a,b,n_bricks
(n_bricks = 0 for a nominal colour).
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from legorec.colour.lab import delta_e_2000, hex_to_lab

TEMPERATURE = 3.0  # delta E units; spreads the confidence, not calibrated yet


@dataclass
class ColourMatch:
    """A LEGO colour for one brick."""

    colour_id: int  # Rebrickable colour id, e.g. 4
    name: str  # e.g. "Red"
    delta_e: float  # distance to the reference colour (CIEDE2000)
    confidence: float  # share among all colours, 0 to 1 (not calibrated)


@dataclass
class Palette:
    ids: list[int]
    names: list[str]
    lab: np.ndarray  # (n, 3)
    n_bricks: list[int]  # bricks measured per colour; 0 = nominal

    def __post_init__(self):
        self.lab = np.asarray(self.lab, np.float64).reshape(-1, 3)
        if not (
            len(self.ids) == len(self.names) == len(self.lab) == len(self.n_bricks)
        ):
            raise ValueError("ids, names, lab and n_bricks must have the same length")
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("colour ids must be unique")
        if not self.ids:
            raise ValueError("empty palette")
        if not np.all(np.isfinite(self.lab)):
            raise ValueError("palette contains non-finite Lab values")

    def nearest(self, lab, k: int = 1) -> list[ColourMatch]:
        """The k nearest colours to one Lab value, nearest first.

        confidence: softmax over -delta_e / TEMPERATURE across *all* colours,
        so two close references (dark grey vs black) share it.
        """
        d = delta_e_2000(np.asarray(lab, np.float64)[None, :], self.lab)
        scores = np.exp(-(d - d.min()) / TEMPERATURE)
        p = scores / scores.sum()
        return [
            ColourMatch(self.ids[i], self.names[i], float(d[i]), float(p[i]))
            for i in np.argsort(d)[:k]
        ]

    def subset(self, ids) -> "Palette":
        """Only these colour ids (e.g. the colours we own bricks in)."""
        index = {c: i for i, c in enumerate(self.ids)}
        missing = [c for c in ids if c not in index]
        if missing:
            raise KeyError(f"colour ids not in palette: {missing}")
        rows = [index[c] for c in ids]
        return Palette(
            [self.ids[i] for i in rows],
            [self.names[i] for i in rows],
            self.lab[rows],
            [self.n_bricks[i] for i in rows],
        )

    @classmethod
    def from_rebrickable(cls, colors_csv, ids=None, trans: bool = False) -> "Palette":
        """Nominal palette from Rebrickable's colors.csv (id,name,rgb,is_trans,...).

        ids: keep only these colours (recommended: the colours of our bricks;
        Rebrickable has ~250). trans: keep transparent colours too.
        Skips the pseudo-colours "[Unknown]" (-1) and "[No Color...]" (9999).
        """
        rows = []
        with open(colors_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cid = int(row["id"])
                if cid < 0 or cid == 9999:
                    continue
                if not trans and row.get("is_trans", "f").strip().lower() in (
                    "t",
                    "true",
                ):
                    continue
                if ids is not None and cid not in ids:
                    continue
                rows.append((cid, row["name"], hex_to_lab(row["rgb"])))
        if ids is not None:
            found = {r[0] for r in rows}
            missing = [c for c in ids if c not in found]
            if missing:
                raise KeyError(f"colour ids not in {colors_csv}: {missing}")
        return cls(
            [r[0] for r in rows],
            [r[1] for r in rows],
            np.array([r[2] for r in rows]),
            [0] * len(rows),
        )

    @classmethod
    def from_csv(cls, path) -> "Palette":
        """Palette from our file format (id,name,L,a,b,n_bricks)."""
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        return cls(
            [int(r["id"]) for r in rows],
            [r["name"] for r in rows],
            np.array([[float(r["L"]), float(r["a"]), float(r["b"])] for r in rows]),
            [int(r["n_bricks"]) for r in rows],
        )

    def to_csv(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["id", "name", "L", "a", "b", "n_bricks"])
            for cid, name, (L, a, b), n in zip(
                self.ids, self.names, self.lab, self.n_bricks
            ):
                w.writerow([cid, name, f"{L:.2f}", f"{a:.2f}", f"{b:.2f}", n])
