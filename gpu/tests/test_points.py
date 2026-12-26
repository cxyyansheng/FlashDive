"""Validate the actual dispatch coordinate. No recentering permitted."""

from __future__ import annotations

import pytest

from policy import NoAction, checked_point, parse


def test_point_preserved() -> None:
    assert checked_point([11, 20], [10, 20, 30, 40], 200, 200) == (11, 20)


@pytest.mark.parametrize("point", [[0, 12], [30, 20], [11, 40], [12.5, 22], [True, 11], [-1, 22], [], None])
def test_bad_dispatch(point: object) -> None:
    with pytest.raises(NoAction):
        checked_point(point, [10, 20, 30, 40], 200, 200)


@pytest.mark.parametrize("query", ["click Purchase", "open sponsor", "点赞助"])
def test_commercial_actions_blocked(query: str) -> None:
    with pytest.raises(NoAction):
        parse(query)
