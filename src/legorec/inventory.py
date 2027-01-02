"""Step 5 of the pipeline: count the bricks on one photo per part and colour.

    import cv2
    from legorec.colour import Palette
    from legorec.inventory import count_bricks
    from legorec.pipeline import find_and_name

    palette = Palette.from_csv("data/reference/lego_colours.csv")
    bricks = find_and_name(cv2.imread("IMG_8844.jpg"), palette=palette)
    for (part, colour), n in count_bricks(bricks).items():
        print(part, colour, n)            # e.g. 3001 Red 2

The inventory is what "What can I build?" compares with a set list, so its
keys are the same as Rebrickable's: part number and colour name. Two of our 79
part numbers do not exist there and must be mapped first: 4073 (6141 on
Rebrickable) and 64288 (cone 1x1).

How we score it (metric on slide 11, "correct count per photo"):
compare_inventories gives, for one photo, whether

    total   the number of bricks is right
    parts   the count of every part is right (colour ignored)
    exact   the count of every part in every colour is right

A photo only counts as right if the whole inventory is right: one brick too
many (e.g. a long brick found twice by YOLO) makes the photo wrong.
"""

from collections import Counter
from dataclasses import dataclass

NO_COLOUR = "-"  # the pipeline ran without a palette


def count_bricks(bricks) -> Counter:
    """FoundBricks of one photo -> Counter {(part, colour name): count}."""
    keys = []
    for brick in bricks:
        colour = brick.colour.name if brick.colour is not None else NO_COLOUR
        keys.append((brick.part, colour))
    return Counter(keys)


def parts_only(inventory: Counter) -> Counter:
    """Drop the colour: {(part, colour): n} -> {part: n}."""
    parts = Counter()
    for (part, _colour), n in inventory.items():
        parts[part] += n
    return parts


@dataclass(frozen=True)
class CountCheck:
    """How the counted inventory of one photo compares with the truth."""

    total: bool  # same number of bricks
    parts: bool  # same count for every part, colour ignored
    exact: bool  # same count for every part and colour
    found: int  # bricks counted
    expected: int  # bricks really on the photo


def compare_inventories(counted: Counter, truth: Counter) -> CountCheck:
    """Both as {(part, colour): n}. Missing keys count as 0."""
    found, expected = sum(counted.values()), sum(truth.values())
    return CountCheck(
        total=found == expected,
        parts=_same(parts_only(counted), parts_only(truth)),
        exact=_same(counted, truth),
        found=found,
        expected=expected,
    )


def _same(a: Counter, b: Counter) -> bool:
    # +a / +b drop zero entries, so {x: 0} equals {}
    return +a == +b


def inventory_rows(inventory: Counter) -> list[dict]:
    """For a CSV or a table: one row per part and colour, most bricks first."""
    items = sorted(inventory.items(), key=lambda kv: (-kv[1], kv[0]))
    return [{"part": p, "colour": c, "count": n} for (p, c), n in items]
