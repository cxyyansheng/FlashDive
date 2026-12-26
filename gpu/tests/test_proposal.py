"""A proposal can affect the amount of work, never the verified token path."""

import random

import pytest

from proposal_tree import commit, layout


def test_ancestry() -> None:
    group = layout([[], [0], [1], [0, 0], [1, 0], [0, 1]])
    assert group.depths == [0, 1, 1, 2, 2, 2]
    assert group.ranks == [0, 0, 1, 8, 8, 9]
    assert group.ancestors[4] == [True, False, True, False, True, False]
    assert group.ancestors[5] == [True, True, False, False, False, True]


@pytest.mark.parametrize("paths", [[], [[1]], [[], [1, 1]], [[], [8]], [[], [-1]], [[], []], [[], [True]]])
def test_invalid_tree(paths: list[list[int]]) -> None:
    with pytest.raises(ValueError):
        layout(paths)


def test_stop_and_budget() -> None:
    group = layout([[], [0], [1], [1, 0]])
    guesses = [0, 2, 3, 4]
    main = [3, 8, 4, 11]
    assert commit(group, guesses, main, set(), 12) == ([3, 4, 11], [0, 2, 3])
    assert commit(group, guesses, main, {4}, 12) == ([3, 4], [0, 2])
    assert commit(group, guesses, main, {3}, 12) == ([3], [0])
    assert commit(group, guesses, main, set(), 1) == ([3], [0])
    with pytest.raises(ValueError):
        commit(group, guesses, main[:-1], set(), 1)


def test_tree_equals_greedy_for_variable_proposals() -> None:
    rng = random.Random(5108)
    # A different ground-truth next token at every prefix. Include EOS and lengths close to the limit.
    for _ in range(1000):
        width = rng.randint(2, 16)
        paths = [()]
        while len(paths) < width:
            path = rng.choice(paths) + (rng.randrange(4),)
            if len(path) <= 4 and path not in paths:
                paths.append(path)
        tree = layout([list(node) for node in paths])
        orders = [rng.sample(range(5), 4) for _ in range(4)]
        proposals = [0] + [orders[len(path) - 1][path[-1]] for path in paths[1:]]
        truth = [rng.randrange(5) for _ in paths]
        available = rng.randint(1, 8)
        result, selected = commit(tree, proposals, truth, {4}, available)
        prefix = ()
        expected = []
        while len(expected) < available and prefix in paths:
            value = truth[paths.index(prefix)]
            expected.append(value)
            if value == 4 or len(prefix) == 4 or value not in orders[len(prefix)]:
                break
            prefix += (orders[len(prefix)].index(value),)
        assert expected == result
        assert [truth[i] for i in selected] == expected
        assert [proposals[i] for i in selected[1:]] == expected[:-1]
        assert all(tree.ancestors[selected[-1]][i] == (i in selected) for i in range(width))
