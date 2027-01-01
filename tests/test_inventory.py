from collections import Counter
from types import SimpleNamespace

from legorec.inventory import (
    NO_COLOUR,
    compare_inventories,
    count_bricks,
    inventory_rows,
    parts_only,
)


def _brick(part, colour=None):
    # count_bricks only reads .part and .colour.name, like a FoundBrick
    return SimpleNamespace(
        part=part, colour=None if colour is None else SimpleNamespace(name=colour)
    )


def test_count_per_part_and_colour():
    bricks = [
        _brick("3001", "Red"),
        _brick("3001", "Red"),
        _brick("3004", "Blue"),
        _brick("3001", "Yellow"),
    ]
    assert count_bricks(bricks) == Counter(
        {("3001", "Red"): 2, ("3004", "Blue"): 1, ("3001", "Yellow"): 1}
    )


def test_no_palette_gives_no_colour():
    assert count_bricks([_brick("3001"), _brick("3001")]) == Counter(
        {("3001", NO_COLOUR): 2}
    )


def test_empty_photo():
    assert count_bricks([]) == Counter()


def test_parts_only_adds_up_the_colours():
    inv = Counter({("3001", "Red"): 2, ("3001", "Yellow"): 1, ("3004", "Blue"): 1})
    assert parts_only(inv) == Counter({"3001": 3, "3004": 1})


def test_all_right():
    truth = Counter({("3001", "Red"): 2, ("3004", "Blue"): 1})
    check = compare_inventories(Counter(truth), truth)
    assert check.total and check.parts and check.exact


def test_wrong_colour_is_only_not_exact():
    truth = Counter({("3001", "Red"): 2})
    counted = Counter({("3001", "Red"): 1, ("3001", "Orange"): 1})
    check = compare_inventories(counted, truth)
    assert check.total and check.parts and not check.exact


def test_one_brick_found_twice_makes_the_photo_wrong():
    truth = Counter({("3009", "Black"): 1})
    counted = Counter({("3009", "Black"): 2})  # YOLO split the long brick
    check = compare_inventories(counted, truth)
    assert not (check.total or check.parts or check.exact)
    assert (check.found, check.expected) == (2, 1)


def test_rows_most_bricks_first():
    inv = Counter({("3004", "Blue"): 1, ("3001", "Red"): 3})
    assert inventory_rows(inv)[0] == {"part": "3001", "colour": "Red", "count": 3}
