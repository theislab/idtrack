#!/usr/bin/env python3
"""The stored tables the builder computes beside the nodes and edges (:py:mod:`idtrack.build.stored`).

Each table is made from the graph of a real organism built from the cut tables of ``tests/data/real`` and checked
row by row against those tables, read by ``tests._real_tables.Ensembl`` or by code in this file that shares nothing
with the package; its dtypes, shapes and row order are those the graph layer reads.
"""

from __future__ import annotations

import collections
from typing import Any

import numpy as np
import pytest

from idtrack import ids
from idtrack.build import stored
from idtrack.build.builder import GraphMaker
from idtrack.build.database_manager import DatabaseManager
from idtrack.graph import derive
from tests._real_tables import (
    NETWORK_DIGESTS,
    ORGANISMS,
    SNAPSHOT,
    _form_of,
    linked_store,
    read_as_typed,
    tables_path,
)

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
        self._made: dict[str, Any] = {}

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
                    (release, self.maker._backbone_manager(form, release).get_db("external_pairs"))
                    for form in ids.FORMS
                    for release in self.record.releases
                    if release in self.record.externals_settings
                ]
                dm = self.maker.database_manager
                filing = dm.database_filing()
                self._made[name] = stored.record_keys(
                    rows, store, self.links, self.made("part_holders"), self.label_names, dm.record_database_names(),
                    filing.key_spellings, filing.key_schemes,
                )  # fmt: skip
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


# ---------------------------------------------------------------------------------------------- history groups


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


# ---------------------------------------------------------------------------------------------- part events


def test_part_events_on_constructed_events():
    """Events between two stable ids of part nodes are rows at their level; an event placed twice is one row."""
    names = sorted(["T1.1", "T1.2", "T2.1", "T3.1", "P1.1", "P2.1", "X.1", "G.1"])
    types = ["ensembl_translation" if n.startswith("P") else "ensembl_transcript" for n in names]
    types[names.index("X.1")] = "ensembl_translation"  # an id that Ensembl also gave to a translation: one node
    types[names.index("G.1")] = "ensembl_gene"
    placed = {
        "transcript": (
            [
                ("T1.1", "T2.1", 50, 51, 0.9),
                ("T1.1", "T3.1", 50, 51, 0.5),
                ("T1.2", "T2.1", 60, 61, 0.7),
                ("T1.2", "T2.1", 60, 61, 0.8),  # two sessions placed at one step, two scores: unscored
                ("T3.1", "X.1", 60, 61, 0.4),  # a transcript event to a node of the translation type: its level
                ("T3.1", "T9.1", 60, 61, 0.4),  # no node
                ("T3.1", "G.1", 60, 61, 0.4),  # a gene node: no part
            ],
            {"events": 7},
        ),
        "translation": ([("P1.1", "P2.1", 70, 71, float("nan")), ("X.1", "P2.1", 70, 71, 0.6)], {"events": 2}),
    }
    events = stored.part_events(placed, names, types)
    number = {n: i for i, n in enumerate(names)}
    rows = list(
        zip(events.pe_old.tolist(), events.pe_old_release.tolist(), events.pe_new.tolist(), events.pe_level.tolist())
    )
    assert rows == sorted(
        [(number["T1.1"], 50, number["T2.1"], 0), (number["T1.1"], 50, number["T3.1"], 0),
         (number["T1.2"], 60, number["T2.1"], 0), (number["T3.1"], 60, number["X.1"], 0),
         (number["P1.1"], 70, number["P2.1"], 1), (number["X.1"], 70, number["P2.1"], 1)]
    )  # fmt: skip
    assert events.pe_old.dtype == events.pe_fork.dtype == events.pf_size.dtype == np.int32
    assert events.pe_level.dtype == np.int8 and events.pe_score.dtype == np.float64
    score = dict(zip([r[:3] for r in rows], events.pe_score.tolist()))
    assert score[(number["T1.1"], 50, number["T3.1"])] == 0.5
    assert np.isnan(score[(number["T1.2"], 60, number["T2.1"])]) and np.isnan(
        score[(number["P1.1"], 70, number["P2.1"])]
    )
    assert events.report["transcript"]["events_of_ids_that_are_no_part"] == 2
    assert events.report["transcript"]["events_scored_twice"] == 1
    # groups inside one level, by (level, stable id by name, release): transcript (T1, 50) of size 2, (T1, 60),
    # (T3, 60); translation (P1, 70), (X, 70)
    fork = dict(zip([r[:3] for r in rows], events.pe_fork.tolist()))
    assert events.pf_size.tolist() == [2, 1, 1, 1, 1]
    assert fork[(number["T1.1"], 50, number["T2.1"])] == fork[(number["T1.1"], 50, number["T3.1"])] == 0
    assert fork[(number["X.1"], 70, number["P2.1"])] == 4
    # merges: transcript (T2, 51) of T1, (T2, 61) of T1, (T3, 51), (X, 61); translation (P2, 71) of P1 and X
    assert events.pm_size.tolist() == [1, 1, 1, 1, 2]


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
    levels = dict(zip(rows, events.pe_level.tolist()))
    forks = collections.defaultdict(set)
    for (a, release, b), level in levels.items():
        forks[(level, store.names[a].split(".")[0], release)].add(store.names[b].split(".")[0])
    assert sorted(events.pf_size.tolist()) == sorted(len(v) for v in forks.values())


# ---------------------------------------------------------------------------------------------- part holders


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


# ---------------------------------------------------------------------------------------------- record keys


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_record_keys_against_the_tables(organism, cut):
    """A label and its record share an xref row at every release of a ``kl`` row; holders and own as the tables say."""
    made = cut(organism)
    world, store, record = made.world, made.store, made.record
    keys = made.made("record_keys")
    assert len(keys.kl_label) >= 100 and len(keys.hk_key) >= 1000
    for column in (keys.kl_label, keys.kl_label_db, keys.kl_key, keys.kl_db, keys.hk_key, keys.hk_db, keys.hk_object,
                   keys.hk_gene):  # fmt: skip
        assert column.dtype == np.int32
    assert keys.kl_mask.dtype == keys.hk_mask.dtype == keys.hk_own.dtype == np.uint64
    assert not (keys.hk_own & ~keys.hk_mask).any() and keys.hk_mask.any(axis=1).all() and keys.kl_mask.any(axis=1).all()
    kl = list(zip(keys.kl_label.tolist(), keys.kl_label_db.tolist(), keys.kl_key.tolist(), keys.kl_db.tolist()))
    assert kl == sorted(kl) and len(set(kl)) == len(kl)
    hk = list(zip(keys.hk_key.tolist(), keys.hk_db.tolist(), keys.hk_gene.tolist(), keys.hk_object.tolist()))
    assert hk == sorted(hk) and len(set(hk)) == len(hk)
    assert keys.databases == sorted(keys.databases)

    # the raw rows of every serving release: (label, accession, database name, label name) read as typed, lower case
    # the Ensembl names a database is filed from (``RefSeq_dna`` for ``RefSeq_mRNA``; a name on another form)
    ensembl_names = {db: {name.split(" (on ")[0] for name in held} for db, held in record.database_names.items()}
    # a record is named by the spelling of the latest release of its database's scheme: the affix of every joined
    # boundary of the record's ``spellings`` applied to an accession of the boundary's earlier form
    joined = {db: [e for e in entry["spellings"] if e["joined"]] for db, entry in record.identifier_schemes.items()}

    def respelt(accession: str, database: str) -> str:
        for entry in joined.get(database, ()):
            if _form_of(accession) != entry["form"]:
                continue
            affix = entry["affix"]
            for candidate in (affix + accession, accession + affix, accession.removeprefix(affix),
                              accession.removesuffix(affix)):  # fmt: skip
                if candidate != accession and _form_of(candidate) == entry["canonical_form"]:
                    accession = candidate
                    break
        return accession

    # per release, the database names of the rows that pair a label with an accession
    raw_pairs: dict[int, dict[tuple[str, str], set[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(set)
    )
    for release, assembly in world.backbone.items():
        if release not in record.externals_settings:
            continue
        x = world.ensembl._frame(assembly, release, "xref")
        ed = world.ensembl._frame(assembly, release, "external_db")
        db_of = dict(zip(ed["external_db_id"], ed["db_name"]))
        synonyms = world.ensembl._frame(assembly, release, "external_synonym")
        labels_of = collections.defaultdict(set)
        for xref, synonym in zip(synonyms["xref_id"], synonyms["synonym"]):
            labels_of[xref].add(ids.SYNONYM_PREFIX + str(synonym).strip())
        for xref, db, accession, label in zip(
            x["xref_id"], x["external_db_id"], x["dbprimary_acc"], x["display_label"]
        ):
            named = respelt(read_as_typed(str(accession).strip()), db_of.get(db, ""))
            for text in {str(label).strip()} | labels_of[xref]:
                raw_pairs[release][(read_as_typed_label(text).lower(), named.lower())].add(db_of.get(db, ""))
    # a database's identifier scheme: the form of nearly all its identifiers (rows of another database that have it
    # are filed under it: Havana's ``OTTHUMG#`` names under Vega's gene ids)
    scheme_of = {}
    for name in keys.databases:
        src, _dst, _m = made.links.of(name)
        forms = collections.Counter(_form_of(store.names[n]) for n in set(src.tolist()))
        if forms:
            form, count = forms.most_common(1)[0]
            scheme_of[name] = form if count >= 0.99 * sum(forms.values()) else None
    for (label, _ldb, key, kdb), mask in zip(kl, keys.kl_mask):
        accession_db = keys.databases[kdb]
        names_of_db = ensembl_names.get(accession_db, set()) | {accession_db}
        pair = (store.names[label].lower(), store.names[key].lower())
        for release in made.releases(mask):
            held = raw_pairs[release].get(pair, set())
            assert held, (store.names[label], store.names[key], release)
            assert held & names_of_db or scheme_of.get(accession_db) == _form_of(store.names[key]), (
                store.names[label], store.names[key], accession_db, release, held
            )  # fmt: skip

    # holders: each attachment is a link of the store, and the gene holds the object then
    holders = made.made("part_holders")
    held_by = collections.defaultdict(int)
    for p, g, m in zip(holders.hp_part.tolist(), holders.hp_gene.tolist(), holders.hp_mask):
        held_by[(p, g)] |= sum(int(w) << (64 * i) for i, w in enumerate(m.tolist()))
    for _key, _db, gene, obj, mask in zip(*zip(*hk), keys.hk_mask):
        value = sum(int(w) << (64 * i) for i, w in enumerate(mask.tolist()))
        if gene != obj:
            assert value & ~held_by[(obj, gene)] == 0

    # own: a display cross reference, or no other stable id on the reference sequence holds the key then
    non_reference = {release: world.ensembl.non_reference_genes(a, release) for release, a in world.backbone.items()}
    holders_at = collections.defaultdict(set)
    on_the_gene = collections.defaultdict(set)  # the releases of a gene's own row of a key (a display is one)
    for key, db, gene, obj, mask in zip(*zip(*hk), keys.hk_mask):
        stable = store.names[gene].split(".")[0]
        for release in made.releases(mask):
            if stable not in non_reference[release]:
                holders_at[(key, db, release)].add(stable)
            if store.ntype_list[obj] == store.backbone_code:
                on_the_gene[(key, db, gene)].add(release)
    for key, db, gene, _obj, mask, own in zip(*zip(*hk), keys.hk_mask, keys.hk_own):
        stable = store.names[gene].split(".")[0]
        owned = set(made.releases(own))
        for release in made.releases(mask):
            alone = holders_at[(key, db, release)] <= {stable}
            if alone:
                assert release in owned
            elif release in owned:  # only by a display cross reference of the gene: a row on the gene itself
                assert release in on_the_gene[(key, db, gene)]


def read_as_typed_label(text: str) -> str:
    """Return a label or a synonym (with its prefix) read as a typed identifier is read."""
    prefix = ids.SYNONYM_PREFIX
    if text.startswith(prefix):
        return prefix + read_as_typed(text[len(prefix) :])
    return read_as_typed(text)


# ---------------------------------------------------------------------------------------------- meanings, identifier schemes


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_meanings_cover_every_attachment_and_every_record(organism, cut):
    """Every record of a label is a meaning over its releases; every release a label is attached is in a meaning."""
    made = cut(organism)
    store = made.store
    found = made.made("meanings")
    keys, coded, databases = made._made["coded"]
    assert coded.databases == keys.databases == databases == sorted(databases)
    rows = list(zip(coded.mn_label.tolist(), coded.mn_db.tolist(),
                    [made.releases(m)[0] for m in coded.mn_mask], coded.mn_key.tolist(), coded.mn_gene.tolist()))  # fmt: skip
    assert rows == sorted(rows)
    assert all((k < 0) == (d < 0) and (k < 0) != (g < 0) for k, d, g in zip(coded.mn_key.tolist(),
               coded.mn_key_db.tolist(), coded.mn_gene.tolist()))  # fmt: skip
    meaning_of = collections.defaultdict(int)
    for label, db, key, key_db, mask in zip(coded.mn_label.tolist(), coded.mn_db.tolist(), coded.mn_key.tolist(),
                                            coded.mn_key_db.tolist(), coded.mn_mask):  # fmt: skip
        meaning_of[(label, db, key, key_db)] |= sum(int(w) << (64 * i) for i, w in enumerate(mask.tolist()))
    for label, ldb, key, kdb, mask in zip(keys.kl_label.tolist(), keys.kl_label_db.tolist(), keys.kl_key.tolist(),
                                          keys.kl_db.tolist(), keys.kl_mask):  # fmt: skip
        value = sum(int(w) << (64 * i) for i, w in enumerate(mask.tolist()))
        assert value & ~meaning_of[(label, ldb, key, kdb)] == 0
    covered = collections.defaultdict(int)
    for (label, db, _k, _kd), value in meaning_of.items():
        covered[(label, databases[db])] |= value
    for name in databases:
        if name not in made.label_names and not name.startswith(ids.SYNONYM_PREFIX):
            continue
        src, dst, masks = made.links.of(name)
        for label, mask in zip(src.tolist(), masks):
            if store.ntype_list[label] != store.external_code:
                continue
            value = sum(int(w) << (64 * i) for i, w in enumerate(mask.tolist()))
            assert value & ~covered[(label, name)] == 0 or store.ntype_list[dst[0]] != store.backbone_code
    assert found.report["meanings_without"] > 0 and found.report["meanings_with_a_record"] > 0
    for gene in coded.mn_gene[coded.mn_gene >= 0].tolist():
        assert store.node_types[store.ntype_list[gene]] == ids.BASE_GENE


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_identifier_schemes_count_forms_and_find_embedded_ids(organism, cut):
    """The forms of every database's identifiers are counted; NCBI's ``LOC<gene id>`` labels embed the gene id."""
    from idtrack.build import continuity

    made = cut(organism)
    store = made.store
    keys, _coded, _names = made._made.get("coded") or (made.made("meanings") and made._made["coded"])
    filing = made.maker.database_manager.database_filing()
    schemes = stored.identifier_schemes(store, made.links, keys, filing.key_spellings, filing.key_schemes)
    assert schemes == made.record.identifier_schemes
    records = {keys.databases[d] for d in keys.hk_db.tolist()} - set(made.links.databases)
    for database, entry in schemes.items():
        src, _dst, _m = made.links.of(database) if database in made.links.databases else (np.zeros(0, int),) * 3
        nodes = {s for s in src.tolist() if store.ntype_list[s] == store.external_code}
        if database in records:
            nodes |= {k for k, d in zip(keys.hk_key.tolist(), keys.hk_db.tolist()) if keys.databases[d] == database}
        expected = collections.Counter(continuity.identifier_form(store.names[n].removeprefix(ids.SYNONYM_PREFIX))
                                       for n in nodes)  # fmt: skip
        assert entry["forms"] == dict(sorted(expected.items()))
        assert entry["spellings"] == [stored._spelling_entry(e) for e in filing.key_spellings.get(database, ())]
        assert entry["scheme"] == filing.key_schemes.get(database)
    ncbi = [e for e in schemes.get("NCBI gene (formerly Entrezgene)", {}).get("embeds", []) if e["form"] == "LOC#"]
    assert ncbi and ncbi[0]["prefix"] == "LOC" and ncbi[0]["database"] == "EntrezGene" and ncbi[0]["share"] >= 0.99


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_meanings_against_a_second_reading_of_the_rule(organism, cut):
    """The graph's meanings are those of the rule read a second time, over the graph's own look-ups.

    The attachments of a label come from its links and the read side's holders of the parts; two gene stable ids are
    one entity when one of the graph's gene events joins them or two of their places (on their assembly or carried)
    are identical, closed inside the holders of the label at its releases without a record.
    """
    made = cut(organism)
    graph, store = made.graph, made.store
    keys = made.made("record_keys")

    def value(row) -> int:
        return sum(int(w) << (64 * i) for i, w in enumerate(row.tolist()))

    def stable(node: int) -> str:
        return ids.split(store.names[node])[0]

    holders = derive.part_holders(graph)
    held: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    for part, gene, mask in zip(holders.part.tolist(), holders.gene.tolist(), holders.masks):
        held[part].append((gene, value(mask)))
    versions = [i for i in np.flatnonzero(store.ntype == store.backbone_code).tolist()
                if ids.is_versioned_name(store.names[i])]  # fmt: skip
    near: dict[str, set[str]] = collections.defaultdict(set)
    spots: dict[str, set[tuple]] = collections.defaultdict(set)
    for node in versions:
        name = store.names[node]
        for event in graph.gene_events(name):
            a, b = ids.split(event.old)[0], ids.split(event.new)[0]
            if a != b:
                near[a].add(b)
                near[b].add(a)
        for place in (*graph.places(name), *graph.carried_places(name)):
            spots[ids.split(name)[0]].add((place.assembly, place.region, place.strand, place.start, place.end))
    kl: dict[tuple[int, str], dict[tuple[str, str], int]] = collections.defaultdict(dict)
    table = store.key_labels
    for label, ldb, key, kdb, mask in zip(table.label.tolist(), table.label_db.tolist(), table.key.tolist(),
                                          table.db.tolist(), table.masks):  # fmt: skip
        kl[(label, table.databases[ldb])][(table.databases[kdb], store.names[key])] = value(mask)
    carried: dict[tuple[int, str, str], set[tuple[str, str]]] = collections.defaultdict(set)
    (c_label, c_db, c_key, c_key_db, c_gene), _masks = keys.carriers
    for label, db, key, key_db, gene in zip(c_label.tolist(), c_db.tolist(), c_key.tolist(), c_key_db.tolist(),
                                            c_gene.tolist()):  # fmt: skip
        carried[(label, keys.databases[db], stable(gene))].add((keys.databases[key_db], store.names[key]))

    expected: dict[str, list[tuple]] = collections.defaultdict(list)
    for database in made.links.databases:
        if database not in made.label_names and not ids.is_synonym_database(database):
            continue
        src, dst, masks = made.links.of(database)
        attached: dict[int, dict[str, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
        for label, target, mask in zip(src.tolist(), dst.tolist(), masks):
            if store.ntype_list[label] != store.external_code:
                continue
            if store.ntype_list[target] == store.backbone_code:
                attached[label][stable(target)] |= value(mask)
            else:
                for gene, releases in held.get(target, ()):
                    if value(mask) & releases:
                        attached[label][stable(gene)] |= value(mask) & releases
        for label, per_stable in attached.items():
            meaning = dict(kl.get((label, database), {}))
            with_keys = 0
            for mask in meaning.values():
                with_keys |= mask
            there = {s: m & ~with_keys for s, m in per_stable.items() if m & ~with_keys}
            seen: set[str] = set()
            for start in sorted(there):
                if start in seen:
                    continue
                group, queue = set(), [start]
                while queue:
                    s = queue.pop()
                    if s in group:
                        continue
                    group.add(s)
                    queue.extend(o for o in near[s] if o in there)
                    queue.extend(o for o in there if o not in group and spots[o] & spots[s])
                seen |= group
                releases = 0
                for s in group:
                    releases |= there[s]
                records = set().union(*(carried.get((label, database, s), set()) for s in group))
                for record in records:
                    meaning[record] = meaning.get(record, 0) | releases
                if not records:
                    first = (releases & -releases).bit_length() - 1
                    gene = min((s for s in group if there[s] >> first & 1), key=lambda s: store.index[s])
                    expected[store.names[label]].append((database, None, gene, releases))
            for (key_db, key), mask in meaning.items():
                expected[store.names[label]].append((database, (key_db, key), None, mask))
    labels = {store.names[n] for n in store.meanings.label.tolist()} | set(expected)
    assert len(labels) > 100
    for label in labels:
        found = [
            (m.database, tuple(m.key) if m.key else None, m.gene, m.releases.mask)
            for m in graph.meanings(label)
            if m.database in made.label_names or ids.is_synonym_database(m.database)
        ]  # the stored table's databases (the meanings of a string in other databases are computed beside them)
        assert sorted(found, key=repr) == sorted(expected[label], key=repr), label


def _same_table(table, derived, words: int) -> bool:
    """Whether a stored table equals one the read side derives: column by column, a mask at the graph's width.

    The read side gives a table it derives the width of its own highest release; a graph file gives every mask the
    width of the graph's highest release.
    """
    assert vars(table).keys() == vars(derived).keys()
    for name, value in vars(table).items():
        other = vars(derived)[name]
        if isinstance(value, np.ndarray):
            if value.dtype == np.uint64 and value.ndim == 2:
                assert value.shape[1] == words and other.shape[1] <= words
                other = np.pad(other, ((0, 0), (0, words - other.shape[1])))
            if value.dtype != other.dtype or not np.array_equal(value, other):
                return False
        elif value != other:
            return False
    return True


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_the_built_graph_holds_the_tables(organism, cut):
    """The graph the builder writes holds each table as the stored functions make it and as the read side derives it."""
    from idtrack.graph import store as tables

    made = cut(organism)
    graph, store = made.graph, made.store
    for table, derived in ((store.gene_groups, derive.gene_groups(graph)), (store.part_holders, derive.part_holders(graph)),
                           (store.gene_facts, derive.gene_facts(graph))):  # fmt: skip
        assert _same_table(table, derived, made.words)
    events = made.made("part_events")
    assert store.part_events.digest_bytes() == tables._PartEvents(
        events.pe_old, events.pe_new, events.pe_old_release, events.pe_new_release, events.pe_level, events.pe_score,
        events.pe_fork, events.pf_size, events.pe_merge, events.pm_size,
    ).digest_bytes()  # fmt: skip
    made.made("meanings")
    keys, found, databases = made._made["coded"]
    assert store.key_databases == databases
    labels = tables._KeyLabels(keys.kl_label, keys.kl_label_db, keys.kl_key, keys.kl_db, keys.kl_mask, databases)
    holders = tables._KeyHolders(
        keys.hk_key, keys.hk_db, keys.hk_object, keys.hk_gene, keys.hk_mask, keys.hk_own, databases
    )
    meanings = tables._Meanings(
        found.mn_label, found.mn_db, found.mn_key, found.mn_key_db, found.mn_gene, found.mn_mask, databases
    )
    assert store.key_labels.digest_bytes() == labels.digest_bytes()
    assert store.key_holders.digest_bytes() == holders.digest_bytes()
    assert store.meanings.digest_bytes() == meanings.digest_bytes()
    counts = made.record.counts
    assert counts["record_keys"] == len(keys.kl_label) and counts["meanings"] == len(found.mn_label)
    for name, count in keys.counts.items():
        assert made.record.counts[name] == count


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_every_database_of_accessions_holds_keys_and_none_of_labels(organism, cut):
    """A database whose accession rows the graph holds as links holds records; the databases of label rows hold none.

    A database is one of labels by the name its label rows are filed under (the database manager's), never because
    some row carries a label under the name of a database's accessions.
    """
    made = cut(organism)
    store = made.store
    names = made.maker.database_manager.label_names()
    held = {store.key_holders.databases[d] for d in store.key_holders.db.tolist()}
    accessions = set(names) & set(made.links.databases)
    assert accessions and accessions <= held
    assert not held & set(names.values())


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_a_database_of_the_records_class_holds_keys_and_gives_no_link(organism, cut):
    """The records of the records class are keys with their holders, on nodes of their own, and no link of the graph."""
    made = cut(organism)
    store, graph = made.store, made.graph
    records = made.maker.database_manager.record_database_names()
    table = store.key_holders
    held = collections.Counter(table.databases[d] for d in table.db.tolist())
    assert records and any(held[d] for d in records)
    assert not records & set(graph.available_external_databases)
    keys = {table.key[i] for i in range(len(table.key)) if table.databases[table.db[i]] in records}
    assert made.record.counts["record_nodes"] > 0
    linked = np.zeros(store.n, dtype=bool)
    linked[store.e_src] = True
    linked[store.e_dst] = True
    assert sum(not linked[k] for k in keys) >= made.record.counts["record_nodes"]


@pytest.mark.parametrize("organism", sorted(NETWORK_DIGESTS))
def test_the_network_of_a_cut_graph_has_its_digest(organism, cut):
    """The network of the cut graph, its nodes without a link set aside, has this digest whatever the evidence holds."""
    from idtrack.build.builder import _network_digest

    made = cut(organism)
    assert _network_digest(linked_store(made.store)) == NETWORK_DIGESTS[organism]


# ---------------------------------------------------------------------------------------------- gene facts


@pytest.mark.parametrize("organism", ORGANISMS_CUT)
def test_gene_facts_read_back_are_the_graphs_own(organism, cut):
    """The stored facts, read back, are the facts the graph computes from what it holds today."""
    from idtrack.graph.genes import GeneFacts

    made = cut(organism)
    store = made.store
    table = made.made("gene_facts")
    assert table.facts_gene.tolist() == sorted(table.facts_gene.tolist())
    assert table.facts_alive.shape == (len(table.facts_gene), made.words) and table.facts_flags.dtype == np.uint8
    segments = list(zip(table.facts_seg_gene.tolist(), table.facts_seg_kind.tolist(), table.facts_seg_assembly.tolist(),
                        table.facts_seg_region.tolist(), table.facts_seg_start.tolist(), table.facts_seg_end.tolist(),
                        table.facts_seg_strand.tolist()))  # fmt: skip
    assert segments == sorted(segments) and table.regions == sorted(table.regions)
    ints = [made.releases(m) for m in table.facts_seg_mask]
    decoded = {}
    for row, gene in enumerate(table.facts_gene.tolist()):
        mine = [i for i, s in enumerate(segments) if s[0] == row]
        spans = tuple(sorted((segments[i][2], (table.regions[segments[i][3]], *segments[i][4:7]),
                              sum(1 << r for r in ints[i])) for i in mine if segments[i][1] == 0))  # fmt: skip
        reference: dict = {}
        for assembly, segment, _mask in spans:
            reference.setdefault(assembly, set()).add(segment)
        carried: dict = {}
        regions: dict = {}
        for i in mine:
            a, region = segments[i][2], table.regions[segments[i][3]]
            start, end, strand = segments[i][4:7]
            if segments[i][1] == 1:
                carried.setdefault(a, set()).add((region, start, end, strand))
            elif segments[i][1] == 2:
                regions.setdefault(a, set()).add((region, start, end))
        names = [(k, table.regions[n]) for g, k, n in zip(table.facts_seq_gene.tolist(), table.facts_seq_kind.tolist(),
                                                          table.facts_seq_name.tolist()) if g == row]  # fmt: skip
        flags = int(table.facts_flags[row])
        outside = sum(1 << r for r in made.releases(table.facts_outside[row]))
        decoded[store.names[gene]] = GeneFacts(
            {a: tuple(sorted(s)) for a, s in reference.items()}, bool(outside), bool(flags & 1), spans,
            sum(1 << r for r in made.releases(table.facts_alive[row])), outside,
            frozenset(n for k, n in names if k == 0) if flags & 2 else None,
            {a: tuple(sorted(s)) for a, s in carried.items()}, {a: tuple(sorted(s)) for a, s in regions.items()},
            frozenset(n for k, n in names if k == 1) if flags & 4 else None,
        )  # fmt: skip
    facts, joined = derive.gene_fact_maps(made.graph)
    assert decoded == facts
    pairs = {tuple(sorted((store.names[table.facts_gene[a]], store.names[table.facts_gene[b]])))
             for a, b in zip(table.facts_join_a.tolist(), table.facts_join_b.tolist())}  # fmt: skip
    assert pairs == {tuple(sorted((a, b))) for a, others in joined.items() for b in others}
    assert all(a < b for a, b in zip(table.facts_join_a.tolist(), table.facts_join_b.tolist()))


# ---------------------------------------------------------------------------------------------- spellings of a record


def _links(rows):
    """Accession rows of one release as the filing reads them: name, form, identifier, gene, label."""
    import pandas as pd

    return pd.DataFrame(
        [(name, "gene", identifier, gene, label) for name, identifier, gene, label in rows],
        columns=["name", "form", "identifier", "gene", "label"],
    )


def test_a_scheme_that_gains_an_affix_is_one_record_in_both_spellings():
    """The links that leave the bare spelling arrive under one prefix on the same gene or label: the forms are joined."""
    from idtrack.build import continuity

    older = [("C", str(n), f"G{n}", f"S{n}") for n in range(1, 21)]
    newer = [("C", f"C:{n}", f"G{n}", f"S{n}") for n in range(1, 20)] + [("C", "C:99", "G99", "S99")]
    frames = {75: _links(older), 76: _links(newer), 77: _links(newer)}
    filing = continuity.database_filing(
        lambda r: frames[r], [75, 76, 77], {("gene", "C")}, {"C": ["C"]}, key_names=["C"]
    )
    (entry,) = filing.key_spellings["C"]
    assert (entry["form"], entry["canonical_form"], entry["affix"], entry["side"], entry["how"]) == (
        "#",
        "C:#",
        "C:",
        "prefix",
        "added",
    )
    assert (
        entry["links_leaving"] == 20
        and entry["links_arriving"] == 20
        and entry["links_moved"] == 19
        and entry["joined"]
    )
    assert continuity.canonical_spelling("7", filing.key_spellings["C"]) == "C:7"
    assert continuity.canonical_spelling("C:7", filing.key_spellings["C"]) == "C:7"
    assert filing.key_schemes["C"] == "C:#"  # the two spellings taken as one form


def test_a_boundary_below_the_share_joins_nothing():
    """Where too few links move under the affix, the spellings stay two keys and the boundary is listed unjoined."""
    from idtrack.build import continuity

    older = [("C", str(n), f"G{n}", f"S{n}") for n in range(1, 21)]
    newer = [("C", f"C:{n}", f"G{n}", f"S{n}") for n in range(1, 5)] + [
        ("C", f"C:{n}", f"H{n}", f"T{n}") for n in range(50, 70)
    ]
    frames = {75: _links(older), 76: _links(newer)}
    filing = continuity.database_filing(lambda r: frames[r], [75, 76], {("gene", "C")}, {"C": ["C"]}, key_names=["C"])
    (entry,) = filing.key_spellings["C"]
    assert entry["affix"] == "C:" and not entry["joined"] and entry["share"] < continuity.CONTINUITY_SHARE
    assert continuity.canonical_spelling("7", filing.key_spellings["C"]) == "7"


def test_labels_in_the_accession_column_are_no_scheme_of_their_own():
    """A release whose accessions repeat the labels changes the leading form; no affix relates it, nothing joins."""
    from idtrack.build import continuity

    records = [("C", f"C:{n}", f"G{n}", f"SYM{n}") for n in range(1, 30)]
    symbols = [("C", f"SYM{n}", f"G{n}", f"SYM{n}") for n in range(1, 30)]
    frames = {98: _links(records), 99: _links(symbols), 100: _links(records)}
    filing = continuity.database_filing(
        lambda r: frames[r], [98, 99, 100], {("gene", "C")}, {"C": ["C"]}, key_names=["C"]
    )
    assert [e["joined"] for e in filing.key_spellings["C"]] == [False, False]
    assert all(e["affix"] is None for e in filing.key_spellings["C"])
    assert filing.key_schemes["C"] == "C:#"  # measured over the accessions that differ from their label


def test_the_spellings_are_stored_with_the_filing():
    """The boundaries and schemes measured travel with the stored filing and stay out of its digest."""
    from idtrack.build import continuity

    older = [("C", str(n), f"G{n}", f"S{n}") for n in range(1, 21)]
    newer = [("C", f"C:{n}", f"G{n}", f"S{n}") for n in range(1, 21)]
    frames = {75: _links(older), 76: _links(newer)}
    filing = continuity.database_filing(lambda r: frames[r], [75, 76], {("gene", "C")}, {"C": ["C"]}, key_names=["C"])
    again = continuity.Filing.from_tables(*filing.to_tables())
    assert again.key_spellings == filing.key_spellings and again.key_schemes == filing.key_schemes
    without = continuity.database_filing(lambda r: frames[r], [75, 76], {("gene", "C")}, {"C": ["C"]})
    assert without.digest() == filing.digest() and not without.key_spellings
