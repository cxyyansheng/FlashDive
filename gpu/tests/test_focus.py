"""No display or GPU is needed to exercise the second-pass contract."""

from __future__ import annotations

import pytest

from focus import focus, region


class Screen:
    def __init__(self, w: int = 2400, h: int = 1350) -> None:
        self.shape = (h, w, 3)
        self.crop: tuple[int, ...] = ()

    def __getitem__(self, box: tuple[slice, slice]) -> Screen:
        y, x = box
        self.crop = (x.start, y.start, x.stop, y.stop)
        return Screen(x.stop - x.start, y.stop - y.start)


@pytest.mark.parametrize(
    ("x", "y", "box"),
    [
        (0, 0, (0, 0, 800, 800)),
        (1200, 675, (800, 275, 1600, 1075)),
        (2399, 1349, (1600, 550, 2400, 1350)),
    ],
)
def test_window_edges(x: int, y: int, box: tuple[int, ...]) -> None:
    assert region(2400, 1350, [x, y], 800) == box


@pytest.mark.parametrize(("mode", "budget", "side"), [("quick", 640, 640), ("detail", 992, 800)])
def test_focus_lifts_local_result(mode: str, budget: int, side: int) -> None:
    screen = Screen()
    calls: list[tuple[str, int]] = []

    def locate(s: Screen, goal: str, edge: int) -> dict:
        calls.append((goal, edge))
        if s is screen:
            return dict(point=[1800, 1200], compiled=True)
        assert s.shape == (side, side, 3)
        return dict(point=[110, 80], compiled=False)

    out = focus(screen, "寻找图层", mode, locate)
    assert calls[0][0] == calls[1][0] and calls[0][0].startswith("寻找图层")
    assert [n for _, n in calls] == [budget, side]
    assert list(screen.crop) == out["view"]
    assert out["passes"] == 2 and out["compiled"]
    assert out["point"] == [1800 - side // 2 + 110, 1350 - side + 80]


def test_small_image_needs_just_one_prediction() -> None:
    out = focus(Screen(512, 240), "target", "detail", lambda *_: {"point": [511, 239]})
    assert out["point"] == [511, 239] and out["passes"] == 1


@pytest.mark.parametrize("bad", [None, [0, 640], [-1, 2], [True, False], [0.5, 3], [0], [2400, 1350]])
def test_invalid_second_pass_never_converted_to_a_point(bad: object) -> None:
    screen = Screen()
    seq = iter([[1300, 900], bad])
    out = focus(screen, "target", "quick", lambda *_: {"point": next(seq)})
    assert out["point"] is None and out["passes"] == 2


def test_absence_stops_before_second_pass() -> None:
    screen = Screen()
    out = focus(screen, "target", "quick", lambda *_: {"point": None})
    assert not screen.crop and out["point"] is None and out["passes"] == 1
    with pytest.raises(ValueError):
        focus(screen, "target", "unrecognized", lambda *_: {})
