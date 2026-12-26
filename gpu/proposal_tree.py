"""Validated ancestry and token commitment for multi-branch speculative decoding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Tree:
    depths: list[int]
    ranks: list[int]
    ancestors: list[list[bool]]
    children: list[list[int]]


def layout(paths: list[list[int]]) -> Tree:
    n = len(paths)
    if not 1 <= n <= 32 or paths[0] != []:
        raise ValueError("草稿树缺少根节点或节点数量无效")
    index: dict[tuple[int, ...], int] = {}
    children: list[list[int]] = [[] for _ in range(n)]
    depths = []
    ranks = []
    mask = [[False] * n for _ in range(n)]
    for i, branch in enumerate(paths):
        if len(branch) > 4 or any(type(rank) is not int or not 0 <= rank < 8 for rank in branch):
            raise ValueError("草稿节点超出可用范围")
        key = tuple(branch)
        if key in index or (i and key[:-1] not in index):
            raise ValueError("草稿节点重复，或父节点没有排在子节点前")
        index[key] = i
        if i:
            children[index[key[:-1]]].append(i)
        depths.append(len(key))
        ranks.append(8 * (len(key) - 1) + key[-1] if key else 0)
        for j in range(len(key) + 1):
            mask[i][index[key[:j]]] = True
    return Tree(depths, ranks, mask, children)


def commit(
    tree: Tree, proposal: list[int], verified: list[int], stop: set[int], remaining: int
) -> tuple[list[int], list[int]]:
    """Only append tokens returned by the main model along a coherent, already verified path."""
    if not 0 < remaining <= 16 or len(verified) != len(proposal) or len(verified) != len(tree.children):
        raise ValueError("验证输入长度与草稿树不匹配")
    nodes = [0]
    output = []
    while True:
        node = nodes[-1]
        token = verified[node]
        output.append(token)
        if token in stop or len(output) >= remaining:
            break
        match = next((j for j in tree.children[node] if proposal[j] == token), None)
        if match is None:
            break
        nodes.append(match)
    return output, nodes
