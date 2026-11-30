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
        self.record = self.graph.record
        self.words = stored.mask_words(self.record.releases)
        self.links = stored.ServedLinks(self.store, self.record.serving_assembly, self.words)
        self.label_names = set(self.record.label_names.values())
        self._made: dict[str, object] = {}

    def made(self, name: str):
        """Return one of the tables (made once)."""
        if name not in self._made:
            store = self.store
            if name == "part_events":
                placed = {form: stored.placed_part_events(self.maker, form) for form in ("transcript", "translation")}
                types = [store.node_types[c] for c in store.ntype_list]
                self._made[name] = stored.part_events(placed, store.names, types)
            elif name == "part_holders":
                self._made[name] = stored.part_holders(self.links)
            elif name == "record_keys":
                rows = [
                    (release, self.maker._backbone_manager(form, release).create_record_rows())
                    for form in ids.FORMS
                    for release in self.record.releases
                    if release in self.record.externals_settings
                ]
                self._made[name] = stored.record_keys(
                    rows, store, self.links, self.made("part_holders"), self.label_names
                )
            elif name == "gene_facts":
                facts, joined = stored.store_gene_facts(
                    store, self.graph.repeated_regions, self.graph.exception_regions
                )
                self._made["facts"] = (facts, joined)
                self._made[name] = stored.gene_facts(facts, joined, self.number, self.words)
            elif name == "meanings":
                self.made("gene_facts")
                found = stored.meanings(
                    store, self.links, self.made("part_holders"), self.made("record_keys"), self.label_names,
                    self._made["facts"][1],
                )  # fmt: skip
                self._made[name] = found
                self._made["coded"] = stored.key_databases(self.made("record_keys"), found)
        return self._made[name]

    def releases(self, mask_row: np.ndarray) -> list[int]:
        """Return the releases of one mask row."""
        value = sum(int(word) << (64 * i) for i, word in enumerate(mask_row.tolist()))
        return [r for r in range(value.bit_length()) if value >> r & 1]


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


# ---------------------------------------------------------------------------------------------- 1.2 part events


def test_part_events_on_constructed_events():
    """Only events between two stable ids of nodes of the form are rows; an event placed twice is one row."""
    names = sorted(["T1.1", "T1.2", "T2.1", "T3.1", "P1.1", "P2.1", "X.1"])
    types = ["ensembl_translation" if n.startswith("P") else "ensembl_transcript" for n in names]
    types[names.index("X.1")] = "ensembl_translation"  # an id that another form took over
    placed = {
        "transcript": (
            [
                ("T1.1", "T2.1", 50, 51, 0.9),
                ("T1.1", "T3.1", 50, 51, 0.5),
                ("T1.2", "T2.1", 60, 61, 0.7),
                ("T1.2", "T2.1", 60, 61, 0.8),  # two sessions placed at one step, two scores: unscored
                ("T3.1", "X.1", 60, 61, 0.4),  # X is a translation node
                ("T3.1", "T9.1", 60, 61, 0.4),  # no node
            ],
            {"events": 6},
        ),
        "translation": ([("P1.1", "P2.1", 70, 71, float("nan"))], {"events": 1}),
    }
    events = stored.part_events(placed, names, types)
    number = {n: i for i, n in enumerate(names)}
    rows = list(zip(events.pe_old.tolist(), events.pe_old_release.tolist(), events.pe_new.tolist()))
    assert rows == sorted(
        [(number["T1.1"], 50, number["T2.1"]), (number["T1.1"], 50, number["T3.1"]),
         (number["T1.2"], 60, number["T2.1"]), (number["P1.1"], 70, number["P2.1"])]
    )  # fmt: skip
    assert events.pe_old.dtype == events.pe_fork.dtype == events.pf_size.dtype == np.int32
    assert events.pe_score.dtype == np.float64 and events.pe_new_release.tolist() == [71, 51, 51, 61]
    score = dict(zip(rows, events.pe_score.tolist()))
    assert score[(number["T1.1"], 50, number["T3.1"])] == 0.5
    assert np.isnan(score[(number["T1.2"], 60, number["T2.1"])]) and np.isnan(
        score[(number["P1.1"], 70, number["P2.1"])]
    )
    assert events.report["transcript"]["events_between_ids_of_another_form"] == 2
    assert events.report["transcript"]["events_scored_twice"] == 1
    # groups: (P1, 70), (T1, 50) of size 2, (T1, 60), by the least node number of the stable id
    fork = dict(zip(rows, events.pe_fork.tolist()))
    assert events.pf_size.tolist() == [1, 2, 1]
    assert fork[(number["T1.1"], 50, number["T2.1"])] == fork[(number["T1.1"], 50, number["T3.1"])] == 1
    assert events.pm_size.tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_part_events_of_the_cut_tables_against_the_tables(organism, cut):
    """Every event between two part ids that the id tables place is a row, with Ensembl's score, and nothing else."""
    made = cut(organism)
    world, store = made.world, made.store
    events = made.made("part_events")
    assert len(events.pe_old) >= 20, "the cut tables hold part events"
    releases = sorted(world.backbone)
    following = dict(zip(releases, releases[1:]))
    alive: dict[str, dict[int, set[str]]] = {"transcript": {}, "translation": {}}
    for release in releases:
        for form, table in world.ensembl.products(world.backbone[release], release).items():
            alive[form][release] = {f"{i}.{v}" for i, (v, _gene) in table.items()}
    raw = world.ensembl._frame(world.backbone[SNAPSHOT], SNAPSHOT, "stable_id_event")
    sessions = world.ensembl._frame(world.backbone[SNAPSHOT], SNAPSHOT, "mapping_session")
    recorded = dict(zip(sessions["mapping_session_id"], zip(sessions["old_release"], sessions["new_release"])))
    expected: dict[tuple[str, int, str], set[float]] = collections.defaultdict(set)
    for row in raw[raw["type"] != "gene"].itertuples(index=False):
        old, new = f"{row.old_stable_id}.{int(row.old_version)}", f"{row.new_stable_id}.{int(row.new_version)}"
        fits = [r for r in releases[:-1] if old in alive[row.type][r] and new in alive[row.type][following[r]]]
        pair = int(float(recorded[row.mapping_session_id][0]))
        at = pair if pair in fits else fits[0] if len(fits) == 1 else None
        if at is not None:
            expected[(old, at, new)].add(float(row.score) if row.score and row.score == row.score else -1.0)
    found = {
        (store.names[a], r, store.names[b]): s
        for a, r, b, s in zip(events.pe_old.tolist(), events.pe_old_release.tolist(), events.pe_new.tolist(),
                              events.pe_score.tolist())  # fmt: skip
    }
    assert set(found) == set(expected)
    for key, scores in expected.items():
        assert np.isnan(found[key]) if len(scores) > 1 or scores == {-1.0} else found[key] == scores.pop()
    rows = list(zip(events.pe_old.tolist(), events.pe_old_release.tolist(), events.pe_new.tolist()))
    assert rows == sorted(rows) and len(set(rows)) == len(rows)
    assert all(following[a] == b for a, b in zip(events.pe_old_release.tolist(), events.pe_new_release.tolist()))
    assert all(
        store.ntype_list[a] == store.ntype_list[b] for a, b in zip(events.pe_old.tolist(), events.pe_new.tolist())
    )
    forks = collections.defaultdict(set)
    for old, release, new in found:
        forks[(old.split(".")[0], release)].add(new.split(".")[0])
    assert sorted(events.pf_size.tolist()) == sorted(len(v) for v in forks.values())


# ---------------------------------------------------------------------------------------------- 1.3 part holders


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_part_holders_against_the_tables(organism, cut):
    """The holders of every transcript and translation at every release are those of the id tables."""
    made = cut(organism)
    world, store = made.world, made.store
    holders = made.made("part_holders")
    assert holders.hp_part.dtype == holders.hp_gene.dtype == holders.hp_via.dtype == np.int32
    assert holders.hp_mask.dtype == np.uint64 and holders.hp_mask.shape == (len(holders.hp_part), made.words)
    found = {
        (store.names[p], store.names[g], store.names[v] if v >= 0 else None): set(made.releases(m))
        for p, g, v, m in zip(holders.hp_part.tolist(), holders.hp_gene.tolist(), holders.hp_via.tolist(),
                              holders.hp_mask)  # fmt: skip
    }
    expected: dict[tuple, set[int]] = collections.defaultdict(set)
    for release, assembly in world.backbone.items():
        genes = world.ensembl.genes(assembly, release)
        transcripts = world.ensembl._ids(assembly, release, "transcript")
        gene_ids = world.ensembl._ids(assembly, release, "gene")
        gene_of = dict(zip(gene_ids["gene_id"], gene_ids["stable_id"]))
        named = {}
        for tid, stable, version, gid in zip(transcripts["transcript_id"], transcripts["stable_id"],
                                             transcripts["version"], transcripts["gene_id"]):  # fmt: skip
            gene = gene_of[gid]
            name = f"{stable}.{int(version)}"
            named[tid] = (name, f"{gene}.{genes[gene]}")
            expected[(name, f"{gene}.{genes[gene]}", None)].add(release)
        translations = world.ensembl._ids(assembly, release, "translation")
        for stable, version, tid in zip(
            translations["stable_id"], translations["version"], translations["transcript_id"]
        ):
            transcript, gene = named[tid]
            expected[(f"{stable}.{int(version)}", gene, transcript)].add(release)
    assert found == dict(expected)
    rows = list(zip(holders.hp_part.tolist(), holders.hp_gene.tolist(), holders.hp_via.tolist()))
    assert rows == sorted(rows) and len(set(rows)) == len(rows)
