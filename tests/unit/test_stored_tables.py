#!/usr/bin/env python3
"""The stored tables the builder computes beside the nodes and edges (:py:mod:`idtrack.build.stored`).

Each table is made from the graph of a real organism built from the cut tables of ``tests/data/real`` and checked
row by row against those tables, read by ``tests._real_tables.Ensembl`` or by code in this file that shares nothing
with the package; its dtypes, shapes and row order are those the graph layer reads.
"""

from __future__ import annotations

import collections

import numpy as np
import pytest

from idtrack import ids
from idtrack.build import stored
from idtrack.build.builder import GraphMaker
from idtrack.build.database_manager import DatabaseManager
from tests._real_tables import ORGANISMS, SNAPSHOT, tables_path

ORGANISMS_CUT = [o for o in ORGANISMS if tables_path(o).is_file()]


class Cut:
    """The graph of an organism built from its cut tables, with a maker over the same repository."""

    def __init__(self, world, monkeypatch):
        """Serve the cut tables to the world's repository and read the maker's gene history there."""
        world.tables.install(monkeypatch, world.repository)
        manager = DatabaseManager(
            organism=world.organism,
            form=ids.BACKBONE_FORM,
            local_repository=world.repository,
            snapshot_release=SNAPSHOT,
        )
        self.world = world
        self.maker = GraphMaker(manager)
        self.graph = world.built.graph
        self.store = self.graph._frozen()
        self.number = {name: i for i, name in enumerate(self.store.names)}
        self.history_edges, _report = self.maker.history(self.maker._form_manager(ids.BACKBONE_FORM))


@pytest.fixture(scope="module")
def cut(real_world):
    """Return ``get(organism)``: the cut graph of an organism and its maker, the cut tables served."""
    patch = pytest.MonkeyPatch()
    made: dict[str, Cut] = {}

    def get(organism: str) -> Cut:
        if organism not in made:
            made[organism] = Cut(real_world(organism), patch)
        return made[organism]

    yield get
    patch.undo()


# ---------------------------------------------------------------------------------------------- masks


def test_masks_are_rows_of_words_lowest_first():
    """Bit ``r`` of release ``r`` lies in word ``r // 64``; every mask of a graph has the words of its highest release."""
    assert stored.mask_words([48, 63]) == 1 and stored.mask_words([48, 115]) == 2 and stored.mask_words([128]) == 3
    rows = stored.masks_of([1 << 115 | 1 << 3, 0], 2)
    assert rows.dtype == np.uint64 and rows.shape == (2, 2)
    assert rows[0].tolist() == [1 << 3, 1 << (115 - 64)] and rows[1].tolist() == [0, 0]
    assert (stored.bits_of(np.array([3, 115]), 2) == stored.masks_of([1 << 3, 1 << 115], 2)).all()
    keys, masks = stored.grouped_masks(
        [np.array([2, 1, 2]), np.array([5, 0, 5])], stored.bits_of(np.array([60, 61, 70]), 2)
    )
    assert [k.tolist() for k in keys] == [[1, 2], [0, 5]]
    assert masks.tolist() == stored.masks_of([1 << 61, 1 << 60 | 1 << 70], 2).tolist()


# ---------------------------------------------------------------------------------------------- 1.1 history groups


def test_history_groups_on_a_constructed_history():
    """A split, a merge, a change of version and the marks of birth and retirement, numbered by base node and release."""
    number = {name: i for i, name in enumerate(sorted(["A", "A.1", "A.2", "B", "B.1", "C", "C.1", "D", "D.1"]))}
    edges = [
        ("A.1", "A.2", 50, 51, 1.0, 0),  # a change of version beside a split: A stays and B is new
        ("A.1", "B.1", 50, 51, 0.9, 0),
        ("A.2", "C.1", 60, 61, 0.8, 0),  # a merge of A and D into C
        ("D.1", "C.1", 60, 61, 0.7, 0),
        ("A.Void", "A.1", 49, 50, float("nan"), 0),
        ("C.1", "C.Retired", 70, 71, float("nan"), 0),
        ("C.1", "C.1", 71, float("inf"), 1.0, 0),
    ]
    groups = stored.history_groups(edges, number)
    assert groups.h_fork.dtype == groups.h_merge.dtype == groups.hf_size.dtype == groups.hm_size.dtype == np.int32
    assert groups.h_fork.tolist() == [0, 0, 1, 2, -1, -1, -1]  # (A, 50), (A, 60), (D, 60)
    assert groups.hf_size.tolist() == [2, 1, 1]
    assert groups.h_merge.tolist() == [0, 1, 2, 2, -1, -1, -1]  # (A, 51), (B, 51), (C, 61)
    assert groups.hm_size.tolist() == [1, 1, 2]


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_history_groups_of_the_cut_graph_against_the_tables(organism, cut):
    """Every event edge of the graph is in the group of its old id and step; a fork's ids are Ensembl's events."""
    made = cut(organism)
    store, edges = made.store, made.history_edges
    # the history edges of the maker are the graph's history rows, in their order
    assert [int(e[2]) for e in edges] == store.h_old.tolist()
    assert [-1 if e[3] == float("inf") else int(e[3]) for e in edges] == store.h_new.tolist()
    groups = stored.history_groups(edges, made.number)
    assert len(groups.h_fork) == len(groups.h_merge) == len(store.h_old)

    # an independent reading of the groups: event edges by (old stable id, old release) and (new stable id, new release)
    forks: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    merges: dict[tuple[str, int], set[str]] = collections.defaultdict(set)
    for row, (old, new, old_at, new_at, *_rest) in enumerate(edges):
        sentinel = any(name.endswith((".Void", ".Retired")) for name in (old, new))
        if sentinel or new_at == float("inf"):
            assert groups.h_fork[row] == -1 and groups.h_merge[row] == -1
            continue
        forks[(old.split(".")[0], int(old_at))].add(new.split(".")[0])
        merges[(new.split(".")[0], int(new_at))].add(old.split(".")[0])
    order = sorted(forks, key=lambda key: (made.number[key[0]], key[1]))
    assert groups.hf_size.tolist() == [len(forks[key]) for key in order]
    order_m = sorted(merges, key=lambda key: (made.number[key[0]], key[1]))
    assert groups.hm_size.tolist() == [len(merges[key]) for key in order_m]
    for row, (old, new, old_at, new_at, *_rest) in enumerate(edges):
        if groups.h_fork[row] >= 0:
            assert order[groups.h_fork[row]] == (old.split(".")[0], int(old_at))
            assert order_m[groups.h_merge[row]] == (new.split(".")[0], int(new_at))

    # a fork's other ids are the new ids of Ensembl's own events from the old id
    world = made.world
    events = world.ensembl.events(world.backbone[SNAPSHOT], SNAPSHOT).dropna(subset=["old_stable_id", "new_stable_id"])
    recorded = collections.defaultdict(set)
    for old, new in zip(events["old_stable_id"], events["new_stable_id"]):
        recorded[old].add(new)
    forks_seen = 0
    for (old, _release), named in forks.items():
        if len(named) > 1:
            forks_seen += 1
            assert named - {old} <= recorded[old]
    assert forks_seen >= 5 and max(groups.hm_size) > 1
