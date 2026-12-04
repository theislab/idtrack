#!/usr/bin/env python3
"""What a built graph must say, and how it is stored: tests of ``GraphMaker`` and ``TheGraph`` on small worlds.

A *world* is a synthetic organism: the gene tables of each assembly and release, Ensembl's id events with their
mapping sessions, and the external identifiers of each release. The ``DatabaseManager`` reads it through its usual
methods (no network); the graph is built by the real builder.
"""

from __future__ import annotations

import os
import pickle  # noqa: S403
import socket
import time

import networkx as nx
import numpy as np
import pandas as pd
import pytest

import idtrack.graph.graph as graph_module
import idtrack.graph.record
from idtrack import ids, organisms
from idtrack.build.builder import GraphMaker
from idtrack.build.database_manager import ASSEMBLY_EXCEPTION_COLUMNS, DatabaseManager
from idtrack.engine.track import Conversion, Track
from idtrack.errors import (
    ArgumentTypeError,
    BuildError,
    GraphFileError,
    GraphMismatchError,
    HistoryValidationError,
    IntegrityError,
    InvalidArgumentError,
    UnknownDatabaseError,
    UnknownIdentifierError,
)
from idtrack.graph import Connection, HistoryEdge, ReleaseSet, TheGraph, files
from idtrack.releases import ReleaseRange
from idtrack.results import Candidate
from tests._results import release_given, release_inferred, release_read
from tests.unit._paths import raw_steps


def frozen(graph: TheGraph) -> bool:
    """Tell whether a graph is frozen: it refuses a change (a graph that takes one is given it back unchanged)."""
    try:
        graph.add_node("__probe_of_frozen__")
    except nx.NetworkXError:
        return True
    graph.remove_node("__probe_of_frozen__")
    return False


def genes_of(result: Conversion, best: bool = False) -> list[str]:
    """The genes of an engine's conversion (the best answer only with *best*), each once, in rank order."""
    return list(dict.fromkeys(c.gene for c in result.candidates if c.best or not best))


def cand_of(result: Conversion, gene: str) -> Candidate:
    """The first candidate of a gene."""
    return next(c for c in result.candidates if c.gene == gene)


def targets_of(result: Conversion, gene: str, best: bool = False) -> list[str]:
    """The targets of one gene, in rank order."""
    return [c.target for c in result.candidates if c.gene == gene and (c.best or not best)]


def path_of(result: Conversion, gene: str) -> tuple:
    """The steps from the identifier to a gene as the engine records them (tuples)."""
    assert result.path is not None, "the conversion was not explained"
    return tuple(tuple(step) for step in raw_steps(result.path, cand_of(result, gene).path))


def nothing(result: Conversion) -> bool:
    """Whether a conversion has no candidate (it then says why)."""
    return not result.candidates and result.reason is not None


INF = float("inf")


class World:
    """A synthetic organism served to ``DatabaseManager`` in place of Ensembl."""

    def __init__(
        self,
        organism,
        assemblies,
        events=(),
        sessions=(),
        externals=None,
        unversioned=False,
        non_reference=None,
        places=None,
        transcripts=None,
    ):
        """Describe the organism: gene tables per assembly and release, events, sessions, external ids, regions."""
        self.organism = organism
        self.assemblies = assemblies  # {assembly: {release: {gene id: version}}}
        self.events = list(events)  # (session id, old id, old version, new id, new version, score)
        self.sessions = list(sessions)  # (session id, old release, new release)
        self.externals = externals or {}  # {release: [(graph id, external id, database, assembly), ...]}
        self.unversioned = unversioned  # True, or the releases whose gene ids carry no version
        self.non_reference = non_reference or {}  # {assembly: {release: [gene id on a patch, ...]}}
        self.places = places or {}  # {gene id: (start, end)}: a place of its own, on the forward strand
        self.transcripts = transcripts or {}  # {release: {transcript id: gene id}}: more transcripts, version 1

    def core_index(self, *, organism, assembly, **_):
        """Return the core-database index of an assembly, as ``DatabaseManager._get_core_db_index`` does.

        An assembly of the organism table that this world does not have gets an index without releases, as Ensembl's
        complete answer "no core database of this assembly" does.
        """
        if organism != self.organism:
            raise ValueError("unexpected organism")
        releases = sorted(self.assemblies.get(int(assembly), {}))
        names = {r: f"{organism}_core_{r}_{assembly}" for r in releases}
        return {
            "organism": organism,
            "genome_assembly": int(assembly),
            "ports": (3306,),
            "releases_by_port": {3306: set(releases)},
            "db_by_port_release": {3306: names.copy()},
            "releases": releases,
            "port_for_release": {r: 3306 for r in releases},
            "db_for_release": names,
            "releases_on_mysql": releases,
        }

    def table(self, manager, table_key):
        """Return the raw Ensembl table that the manager asks for."""
        release, assembly = int(manager.release), int(manager.assembly)
        if table_key == "gene":
            genes = self.assemblies[assembly][release]
            beside = set(self.non_reference.get(assembly, {}).get(release, ()))
            return pd.DataFrame(
                {
                    "gene_id": list(range(1, len(genes) + 1)),
                    "stable_id": list(genes),
                    "version": [np.nan] * len(genes) if self.without_versions(release) else list(genes.values()),
                    # sequence region 1 is a chromosome, region 2 a patch beside the reference sequence
                    "seq_region_id": [2 if gene in beside else 1 for gene in genes],
                    "biotype": ["protein_coding"] * len(genes),
                    "display_xref_id": [np.nan] * len(genes),
                    # gene k (in the order of the table) lies at 1000 k to 1000 k + 500 on the forward strand,
                    # moved by the version, so that a new version has a new place
                    "seq_region_start": [
                        self.places[g][0] if g in self.places else 1000 * (k + 1) + int(v or 0)
                        for k, (g, v) in enumerate(genes.items())
                    ],
                    "seq_region_end": [
                        self.places[g][1] if g in self.places else 1000 * (k + 1) + 500 for k, g in enumerate(genes)
                    ],
                    "seq_region_strand": [1] * len(genes),
                }
            )
        if table_key == "seq_region":  # both in the chromosome coordinate system, as Ensembl keeps patches
            return pd.DataFrame({"seq_region_id": [1, 2], "name": ["1", "CHR_PATCH_1"], "coord_system_id": [1, 1]})
        if table_key == "coord_system":
            return pd.DataFrame({"coord_system_id": [1], "name": ["chromosome"]})
        if table_key == "assembly_exception":  # the patch's place on the reference sequence is not given
            return pd.DataFrame(columns=ASSEMBLY_EXCEPTION_COLUMNS)
        if table_key == "attrib_type":
            return pd.DataFrame({"attrib_type_id": [6, 16], "code": ["toplevel", "non_ref"]})
        if table_key == "seq_region_attrib":
            return pd.DataFrame({"seq_region_id": [1, 2, 2], "attrib_type_id": [6, 6, 16]})
        if table_key in ("transcript", "translation"):
            # one transcript and one translation per gene, named after it (ENSG1 -> ENST1 -> ENSP1), version 1
            genes = list(self.assemblies[assembly][release])
            letter, parent = ("T", "gene_id") if table_key == "transcript" else ("P", "transcript_id")
            frame = pd.DataFrame(
                {
                    f"{table_key}_id": list(range(1, len(genes) + 1)),
                    "stable_id": [g[::-1].replace("G", letter, 1)[::-1] for g in genes],
                    "version": [1] * len(genes),
                    parent: list(range(1, len(genes) + 1)),
                }
            )
            more = self.transcripts.get(release, {}) if table_key == "transcript" else {}
            if more:  # a transcript of the gene given, at this release (internal ids after the default ones)
                frame = pd.concat(
                    [
                        frame,
                        pd.DataFrame(
                            {
                                "transcript_id": list(range(len(genes) + 1, len(genes) + 1 + len(more))),
                                "stable_id": list(more),
                                "version": [1] * len(more),
                                "gene_id": [genes.index(gene) + 1 for gene in more.values()],
                            }
                        ),
                    ],
                    ignore_index=True,
                )
            return frame
        if table_key == "stable_id_event":
            return pd.DataFrame(
                {
                    "mapping_session_id": [e[0] for e in self.events],
                    "old_stable_id": [e[1] for e in self.events],
                    "old_version": [e[2] for e in self.events],
                    "new_stable_id": [e[3] for e in self.events],
                    "new_version": [e[4] for e in self.events],
                    "score": [e[5] for e in self.events],
                    "type": ["gene"] * len(self.events),
                }
            )
        if table_key == "mapping_session":
            return pd.DataFrame(
                {
                    "mapping_session_id": [s[0] for s in self.sessions],
                    "old_db_name": [f"{self.organism}_core_{s[1]}" for s in self.sessions],
                    "new_db_name": [f"{self.organism}_core_{s[2]}" for s in self.sessions],
                    "old_release": [s[1] for s in self.sessions],
                    "new_release": [s[2] for s in self.sessions],
                    "old_assembly": ["a"] * len(self.sessions),
                    "new_assembly": ["a"] * len(self.sessions),
                    "created": ["2020-01-01"] * len(self.sessions),
                }
            )
        if table_key == "external_db":  # the world names its external ids by their databases' names directly
            return pd.DataFrame(columns=["external_db_id", "db_name", "db_display_name"])
        return pd.DataFrame()

    def without_versions(self, release):
        """Tell whether the gene ids of a release carry no version."""
        return self.unversioned is True or (self.unversioned is not False and release in self.unversioned)

    def external_rows(self, manager):
        """Return the external-identifier table of the manager's release."""
        release = int(manager.release)
        rows = []
        for graph_id, external_id, database, assembly, *rest in self.externals.get(release, []):
            # an optional form, then an optional dict of the row's facts: {"version": 3, "display": True}
            form = next((part for part in rest if isinstance(part, str)), "gene")
            facts = next((part for part in rest if isinstance(part, dict)), {})
            if form != manager.form:
                continue
            rows.append(
                {
                    "release": release,
                    "graph_id": graph_id,
                    "id_db": external_id,
                    "name_db": database,
                    "ensembl_identity": np.nan,
                    "xref_identity": np.nan,
                    "version": int(facts.get("version", 0)),
                    "is_display": bool(facts.get("display", False)),
                    "assembly": assembly,
                }
            )
        columns = [
            "release", "graph_id", "id_db", "name_db", "ensembl_identity", "xref_identity", "version", "is_display",
            "assembly",
        ]  # fmt: skip
        return pd.DataFrame(rows, columns=columns)

    def install(self, monkeypatch):
        """Make ``DatabaseManager`` read this world instead of Ensembl."""
        world = self

        def available_releases(self):
            releases = sorted(world.assemblies.get(int(self.assembly), {}))
            return [r for r in releases if self.snapshot_release >= r >= self.first_release]

        def download_table(self, table_key, usecols=None):
            df = world.table(self, table_key)
            return df.copy(deep=True) if usecols is None or not len(df.columns) else df.loc[:, usecols].copy(deep=True)

        def create_external_all(self, all_external=False, **kwargs):
            return world.external_rows(self)

        get_db = DatabaseManager.get_db

        def paired_rows(self, table_key, *args, **kwargs):
            if table_key == "external_pairs":  # the world's links are its cross references: no row pairs a label
                return pd.DataFrame(columns=["graph_id", "label", "label_db", "key", "key_db", "is_display"])
            return get_db(self, table_key, *args, **kwargs)

        monkeypatch.setattr(
            DatabaseManager, "_get_core_db_index", classmethod(lambda cls, **kw: world.core_index(**kw))
        )
        monkeypatch.setattr(DatabaseManager, "available_releases", property(available_releases))
        monkeypatch.setattr(DatabaseManager, "download_table", download_table)
        monkeypatch.setattr(DatabaseManager, "create_external_all", create_external_all)
        monkeypatch.setattr(DatabaseManager, "get_db", paired_rows)

    def manager(self, repository, primary, first=None, last=None):
        """Return a manager at the newest release of the primary assembly."""
        releases = sorted(self.assemblies[primary])
        every = sorted({r for per in self.assemblies.values() for r in per})
        return DatabaseManager(
            organism=self.organism,
            form="gene",
            local_repository=str(repository),
            release=releases[-1] if last is None else last,
            first_release=every[0] if first is None else first,
            snapshot_release=every[-1] if last is None else last,
            assembly=primary,
            store_raw_always=True,
        )


def build(world, monkeypatch, tmp_path, primary, **kwargs):
    """Build the gene graph of a world with the given primary assembly."""
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    return GraphMaker(world.manager(tmp_path, primary)).construct_graph(forms=["gene"], **kwargs)


def lifetimes(genes_by_release):
    """Return ``{release: {id: version}}`` from ``{id: [(first, last, version), ...]}`` over all releases named."""
    releases = sorted({r for spans in genes_by_release.values() for a, b, _ in spans for r in range(a, b + 1)})
    return {r: {g: v for g, spans in genes_by_release.items() for a, b, v in spans if a <= r <= b} for r in releases}


# ------------------------------------------------------------------------------------- the history tells the truth


def pig_like(recorded_old, recorded_new):
    """Gene A becomes gene B between releases 106 and 107; the session is recorded as given."""
    genes = lifetimes({"ENSSSCG1": [(104, 106, 1)], "ENSSSCG2": [(107, 108, 1)], "ENSSSCG9": [(104, 108, 3)]})
    return World(
        "sus_scrofa",
        {111: genes},
        events=[(7, "ENSSSCG1", 1, "ENSSSCG2", 1, 0.9)],
        sessions=[(7, recorded_old, recorded_new)],
    )


def test_session_recorded_with_wrong_releases_is_placed_where_the_ids_change(monkeypatch, tmp_path):
    """Ensembl's pig session 106 to 107 is recorded as 106 to 104: the new id must start at 107, not 104."""
    g = build(pig_like(106, 104), monkeypatch, tmp_path, 111)

    assert g.active_ranges("ENSSSCG2.1") == [[107, INF]]
    assert g.active_ranges("ENSSSCG1.1") == [[104, 106]]
    incoming = {e.node: (e.old_release, e.new_release) for e in g.history_edges("ENSSSCG2.1", reverse=True)}
    assert incoming == {"ENSSSCG1.1": (106, 107), "ENSSSCG2.Void": (106, 107), "ENSSSCG2.1": (107, INF)}
    assert g.history_edges("ENSSSCG1.1") == (
        HistoryEdge("ENSSSCG1.Retired", 106, 107, pytest.approx(float("nan"), nan_ok=True), 0),
        HistoryEdge("ENSSSCG2.1", 106, 107, 0.9, 0),
    )
    assert not g.is_active("ENSSSCG2.1", 104) and not g.is_active("ENSSSCG2.1", 106)
    assert g.record.history["corrections"] == [{"recorded": [106, 104], "used": [106, 107], "events": 1, "edges": 1}]


def test_session_over_a_gap_is_placed_at_the_transition_of_the_ids(monkeypatch, tmp_path):
    """A session recorded over two releases (rhesus 50 to 52) belongs to the pair at which its ids change."""
    g = build(pig_like(105, 107), monkeypatch, tmp_path, 111)

    (edge,) = (e for e in g.history_edges("ENSSSCG1.1") if e.node == "ENSSSCG2.1")
    assert (edge.old_release, edge.new_release) == (106, 107)
    assert g.record.history["corrections"][0]["used"] == [106, 107]


def test_correctly_recorded_session_is_not_a_correction(monkeypatch, tmp_path):
    """A session whose recorded releases agree with the id tables is used as recorded."""
    g = build(pig_like(106, 107), monkeypatch, tmp_path, 111)

    assert g.record.history["corrections"] == []
    assert g.record.history["event_edges"] == 1


def test_every_history_edge_agrees_with_the_id_tables(monkeypatch, tmp_path):
    """Source alive at old_release, target alive at new_release, old before new: for every event edge."""
    genes = lifetimes(
        {
            "G1": [(100, 102, 1), (103, 105, 2)],
            "G2": [(100, 101, 1)],
            "G3": [(102, 105, 1)],
            "G4": [(100, 105, 1)],
        }
    )
    world = World(
        "homo_sapiens",
        {38: genes},
        events=[(1, "G2", 1, "G3", 1, 0.8), (1, "G2", 1, "G4", 1, 0.5), (2, "G1", 1, "G1", 2, 0.7)],
        sessions=[(1, 101, 101), (2, 102, 103)],  # the first one mislabelled like human 114 to 114
    )
    g = build(world, monkeypatch, tmp_path, 38)

    checked = 0
    for node in g.nodes:
        if g.is_backbone(node) and g.version(node) not in ids.SENTINEL_VERSIONS:
            for edge in g.history_edges(node):
                if edge.new_release == INF or g.version(edge.node) in ids.SENTINEL_VERSIONS:
                    continue
                assert edge.old_release < edge.new_release
                assert g.is_active(node, edge.old_release) and g.is_active(edge.node, edge.new_release)
                checked += 1
    assert checked == 3
    assert g.active_ranges("G3.1") == [[102, INF]]


def split_and_merge_world(g1_onto_itself):
    """Session 100 to 101 maps G1 to the new gene G2 and merges G3 into G4; G1, G4 and G9 live on unchanged.

    ``g1_onto_itself`` is the score with which the session also maps G1 onto itself (``None``: it does not).
    """
    genes = lifetimes(
        {
            "G1": [(100, 102, 1)],
            "G2": [(101, 102, 1)],
            "G3": [(100, 100, 1)],
            "G4": [(100, 102, 1)],
            "G9": [(100, 102, 1)],
        }
    )
    events = [
        (1, "G1", 1, "G2", 1, 0.4),
        (1, "G3", 1, "G4", 1, 0.6),
        (1, "G4", 1, "G4", 1, 1.0),
        (1, "G9", 1, "G9", 1, 1.0),
        (2, "G1", 1, "G1", 1, 1.0),
        (2, "G4", 1, "G4", 1, 1.0),
        (2, "G9", 1, "G9", 1, 1.0),
    ]
    if g1_onto_itself is not None:
        events.append((1, "G1", 1, "G1", 1, g1_onto_itself))
    return World("homo_sapiens", {38: genes}, events=events, sessions=[(1, 100, 101), (2, 101, 102)])


def self_events(g, node):
    """Return ``(old_release, new_release, weight)`` of the self events of a node (not the loop to infinity)."""
    loops = [e for e in g.history_edges(node) if e.node == node and e.new_release != INF]
    return [(e.old_release, e.new_release, e.weight) for e in loops]


def test_perfect_self_event_is_kept_beside_other_events_of_its_session(monkeypatch, tmp_path):
    """An id mapped onto itself with score 1 and to or from another id in one session: the self event is history."""
    g = build(split_and_merge_world(1.0), monkeypatch, tmp_path, 38)

    assert self_events(g, "G1.1") == [(100, 101, 1.0)]  # G1 lived on beside G2, which branched off
    assert self_events(g, "G4.1") == [(100, 101, 1.0)]  # G4 lived on and took G3 in
    assert self_events(g, "G9.1") == []  # nothing else happened to G9: its perfect self events say nothing
    assert g.active_ranges("G1.1") == g.active_ranges("G4.1") == [[100, INF]]
    assert {e.node for e in g.history_edges("G1.1")} == {"G1.1", "G2.1"}
    # the loop to infinity starts after the latest event of the id with itself
    assert [(e.old_release, e.new_release) for e in g.history_edges("G1.1") if e.new_release == INF] == [(101, INF)]


def test_id_mapped_only_to_another_id_has_no_self_event(monkeypatch, tmp_path):
    """Without Ensembl's self event the graph does not invent one: the id is mapped to the other id only."""
    g = build(split_and_merge_world(None), monkeypatch, tmp_path, 38)

    assert self_events(g, "G1.1") == []
    assert [(e.node, e.old_release, e.new_release, e.weight) for e in g.history_edges("G1.1") if e.node != "G1.1"] == [
        ("G2.1", 100, 101, 0.4)
    ]
    assert [(e.old_release, e.new_release) for e in g.history_edges("G1.1") if e.new_release == INF] == [(100, INF)]


def test_imperfect_self_event_is_kept_whatever_else_the_session_holds(monkeypatch, tmp_path):
    """A self event with a score below 1 is a re-mapping of the id and is kept, whatever else the session holds."""
    world = split_and_merge_world(0.8)
    world.events.append((2, "G9", 1, "G9", 1, 0.9))
    world.events.remove((2, "G9", 1, "G9", 1, 1.0))
    g = build(world, monkeypatch, tmp_path, 38)

    assert self_events(g, "G1.1") == [(100, 101, 0.8)]
    assert self_events(g, "G9.1") == [(101, 102, 0.9)]


def test_engine_walks_an_id_that_lived_on_beside_a_branch(monkeypatch, tmp_path):
    """The kept self event changes no answer: the id is its own counterpart, the branch the lesser successor."""
    track = Track(build(split_and_merge_world(1.0), monkeypatch, tmp_path, 38))

    result = track.convert("G1.1", from_release=100, to_release=102)
    assert genes_of(result, best=False) == ["G1.1", "G2.1"]
    scores = {row.gene: [e[4] for e in row.events] for row in result.evidence if row.statement == "record"}
    assert scores["G2.1"] == [0.4]
    assert genes_of(track.convert("G1.1", from_release=100, to_release=102), best=True) == ["G1.1"]
    assert genes_of(track.convert("G4.1", from_release=102, to_release=100), best=False) == ["G4.1", "G3.1"]


def test_event_that_fits_no_release_pair_stops_the_build(monkeypatch, tmp_path):
    """A session whose ids never meet at consecutive releases cannot be reconciled with the id tables."""
    genes = lifetimes({"G1": [(100, 100, 1)], "G2": [(103, 104, 1)], "G9": [(100, 104, 1)]})
    world = World("homo_sapiens", {38: genes}, events=[(1, "G1", 1, "G2", 1, 0.9)], sessions=[(1, 100, 101)])
    world.install(monkeypatch)

    with pytest.raises(HistoryValidationError, match="fit no pair of consecutive releases"):
        GraphMaker(world.manager(tmp_path, 38)).construct_graph(forms=["gene"])


def test_session_that_two_pairs_fit_equally_stops_the_build(monkeypatch, tmp_path):
    """A session whose events fit two pairs equally, the recorded one not among them, is refused.

    No such session exists in the five organisms' graphs. Fails if the build takes the pair nearest to the recorded
    old release (here 101 to 102) without a word.
    """
    genes = lifetimes({"G1": [(101, 102, 1)], "G2": [(102, 103, 1)], "G9": [(100, 103, 1)]})
    world = World("homo_sapiens", {38: genes}, events=[(1, "G1", 1, "G2", 1, 0.9)], sessions=[(1, 100, 101)])
    world.install(monkeypatch)

    with pytest.raises(HistoryValidationError, match="101 to 102, 102 to 103 equally well"):
        GraphMaker(world.manager(tmp_path, 38)).construct_graph(forms=["gene"])


def rat_like(recorded_old, recorded_new):
    """A session with no event between two different ids: G9 re-mapped onto itself, G5 changing version at 106 to 107.

    Ensembl's rat session named ``..._core_109_72`` to ``..._core_110_72`` is recorded as releases 109 to 109.
    """
    genes = lifetimes({"G5": [(104, 106, 1), (107, 108, 2)], "G9": [(104, 108, 1)]})
    return World(
        "homo_sapiens",
        {38: genes},
        events=[(7, "G9", 1, "G9", 1, 0.7), (7, "G5", 1, "G5", 2, 0.5)],
        sessions=[(7, recorded_old, recorded_new)],
    )


def test_session_placed_by_nothing_else_is_placed_by_its_version_changes(monkeypatch, tmp_path):
    """No event between two ids and recorded releases that are no pair: the version changes decide the pair."""
    g = build(rat_like(106, 106), monkeypatch, tmp_path, 38)

    assert self_events(g, "G9.1") == [(106, 107, 0.7)]
    assert g.record.history["corrections"] == [{"recorded": [106, 106], "used": [106, 107], "events": 1, "edges": 1}]


def test_version_changes_do_not_move_a_session_with_a_valid_recorded_pair(monkeypatch, tmp_path):
    """A session without an event between two ids keeps a recorded pair of consecutive releases."""
    g = build(rat_like(105, 106), monkeypatch, tmp_path, 38)

    assert self_events(g, "G9.1") == [(105, 106, 0.7)]
    assert g.record.history["corrections"] == []


def test_event_naming_a_version_that_did_not_exist_is_placed_with_the_version_of_the_release(monkeypatch, tmp_path):
    """Ensembl's event names the gene; a version the id did not have at the old release is its slip.

    ``G1`` had version 1 at 100 and version 2 at 101; the session 101 to 102 splits it into ``G2`` and ``G3``, and
    the event to ``G3`` names version 1 (human ``ENSG00000233776`` at 107 to 108). The event is placed as
    ``G1.2 -> G3.1``, counted and listed in the report. Fails if the event is left out as contradicting the id
    tables (``G1.2`` would reach ``G2`` only).
    """
    genes = lifetimes({"G1": [(100, 100, 1), (101, 101, 2)], "G2": [(102, 103, 1)], "G3": [(102, 103, 1)]})
    events = [(1, "G1", 2, "G2", 1, 0.8), (1, "G1", 1, "G3", 1, 0.7)]
    g = build(World("homo_sapiens", {38: genes}, events=events, sessions=[(1, 101, 102)]), monkeypatch, tmp_path, 38)

    assert ("G3.1", 101, 102, 0.7, 0) in g.history_edges("G1.2")
    assert {edge.node for edge in g.history_edges("G1.2")} >= {"G2.1", "G3.1"}
    report = g.record.history
    assert report["events_placed_with_the_version_of_the_release"] == [
        {"event": ["G1.1", "G3.1"], "placed": ["G1.2", "G3.1"], "releases": [101, 102]}
    ]
    assert report["events_contradicting_tables"] == 0
    assert set(genes_of(Track(g).convert("G1.2", from_release=101, to_release=103))) == {"G2.1", "G3.1"}


def test_id_history_computed_for_another_window_stops_the_build(monkeypatch, tmp_path):
    """A stored id-history table that starts later than Ensembl's sessions lost history: never build from it."""
    genes = lifetimes({"G1": [(100, 100, 1)], "G2": [(101, 103, 1)], "G3": [(100, 102, 1)], "G4": [(103, 103, 1)]})
    world = World(
        "homo_sapiens",
        {38: genes},
        events=[(1, "G1", 1, "G2", 1, 0.9), (2, "G3", 1, "G4", 1, 0.9)],
        sessions=[(1, 100, 101), (2, 102, 103)],
    )
    world.install(monkeypatch)
    real_get_db = DatabaseManager.get_db

    def stale(self, table_key, *args, **kwargs):
        table = real_get_db(self, table_key, *args, **kwargs)
        return table[table["old_release"] >= 102] if table_key.startswith("idhistory") else table

    monkeypatch.setattr(DatabaseManager, "get_db", stale)
    with pytest.raises(HistoryValidationError, match="another release window"):
        GraphMaker(world.manager(tmp_path, 38)).construct_graph(forms=["gene"])


def test_retired_reborn_and_retired_again_has_complete_ranges(monkeypatch, tmp_path):
    """The ``Retired`` node of an id with two stays ends its second range at the last release.

    Fails if the second range of the ``Retired`` node is left open or missing.
    """
    genes = lifetimes({"G1": [(77, 81, 1), (87, 91, 1)], "G9": [(76, 96, 1)]})
    g = build(World("homo_sapiens", {38: genes}), monkeypatch, tmp_path, 38)

    assert g.active_ranges("G1.Retired") == [[82, 86], [92, 96]]
    assert g.active_ranges("G1.1") == [[77, 81], [87, 91]]
    assert g.active_ranges("G1.Void") == [[76, 76]]
    g.calculate_caches()
    _ = (g.external_database_connection_form, g.available_releases_given_database_assembly)
    assert ("assembly_38_ensembl_gene", 38, 96) in g.trios("G1.Retired")
    assert all(len(pair) == 2 for node in g.nodes if g.is_backbone(node) for pair in g.active_ranges(node))


def test_open_range_of_a_version_is_an_error():
    """A version whose last range never ends is a malformed history, named in the error.

    Fails if such a history is accepted, or its error does not name the version.
    """
    g = TheGraph(assembly=38, confident_for_release=[60, 61, 62, 63, 64])
    for name in ("G.Void", "G.1", "G.Retired"):
        g.add_node(name, **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["gene"]})
    g.add_edge("G.Void", "G.1", weight=float("nan"), old_release=60, new_release=61)
    g.add_edge("G.1", "G.Retired", weight=float("nan"), old_release=61, new_release=62)
    g.add_edge("G.Retired", "G.1", weight=float("nan"), old_release=62, new_release=63)  # and no end after 63

    with pytest.raises(IntegrityError, match="'G.1'.*never ends"):
        g.active_ranges("G.1")


def test_a_mirbase_entry_on_a_transcript_counts_for_the_gene_that_holds_it_then(monkeypatch, tmp_path):
    """A link read on a transcript counts for the gene that holds the transcript at the link's releases.

    ``MI0000010`` is on transcript ENSSSCT10 at 113, which gene 1 holds then, and on gene 1 itself at 114 and 115; from
    114 Ensembl puts the transcript in gene 2 (human: the miRNA transcript ENST00000384838 of ENSG00000207570, which
    ``MI0000467`` is on at 48 to 62, is later also a transcript of its host gene ENSG00000245526). One gene at each
    release: the entry stays. ``MI0000011`` names genes 1 and 2 at 114 at once: left out. Fails if a transcript counts
    for every gene it ever belonged to (``MI0000010`` left out with 36 human entries such as hsa-mir-21).
    """
    genes = lifetimes({"ENSSSCG1": [(113, 115, 1)], "ENSSSCG2": [(113, 115, 1)]})
    externals = {
        113: [("ENSSSCT10.1", "MI0000010", "miRBase", 111, "transcript")],
        114: [
            ("ENSSSCG1.1", "MI0000010", "miRBase", 111),
            ("ENSSSCG1.1", "MI0000011", "miRBase", 111),
            ("ENSSSCG2.1", "MI0000011", "miRBase", 111),
        ],
        115: [("ENSSSCG1.1", "MI0000010", "miRBase", 111)],
    }
    world = World(
        "sus_scrofa",
        {111: genes},
        externals=externals,
        transcripts={113: {"ENSSSCT10": "ENSSSCG1"}, 114: {"ENSSSCT10": "ENSSSCG2"}, 115: {"ENSSSCT10": "ENSSSCG2"}},
    )
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 111)).construct_graph(forms=["gene", "transcript"])
    assert g.connection("MI0000010", "ENSSSCT10.1").as_dict == {"miRBase": {111: {113}}}
    assert g.connection("MI0000010", "ENSSSCG1.1").as_dict == {"miRBase": {111: {114, 115}}}
    assert "MI0000011" not in g
    assert g.record.entries_of_several_genes == ("mi0000011",)


# ----------------------------------------------------------------------------------------------------- spelling


def symbols_world():
    """Three pig genes with symbols in several spellings and databases."""
    genes = lifetimes({"ENSSSCG1": [(113, 115, 1)], "ENSSSCG2": [(113, 115, 1)], "ENSSSCG3": [(113, 115, 1)]})
    externals = {
        113: [("ENSSSCG1.1", "stat2", "UniProtKB Gene Name", 111), ("ENSSSCG2.1", "Wnt4", "Old Symbol", 111)],
        114: [("ENSSSCG1.1", "stat2", "UniProtKB Gene Name", 111), ("ENSSSCG1.1", "STAT2", "VGNC Symbol", 111)],
        115: [
            ("ENSSSCG1.1", "STAT2", "VGNC Symbol", 111),
            ("ENSSSCG1.1", "stat2", "UniProtKB Gene Name", 111),
            ("ENSSSCG2.1", "WNT4", "VGNC Symbol", 111),
            ("ENSSSCG3.1", "SLA", "VGNC Symbol", 111),
            ("ENSSSCG2.1", "SLA-1", "VGNC Symbol", 111),
            ("ENSSSCG3.1", "14-3-3 ", "Synonym", 111),
        ],
    }
    return World("sus_scrofa", {111: genes}, externals=externals)


def test_releases_after_the_externals_settings_take_the_last_settings_and_say_so(monkeypatch, tmp_path):
    """With settings listed up to 114, release 115 takes those of 114, and the record says so.

    Fails if release 115 gets no external ids (``SLA`` would be found nowhere) or the record names nothing.
    """
    from idtrack.build.externals import write_externals_yaml

    os.makedirs(tmp_path, exist_ok=True)
    selection = {"Ensembl release": "113,114", "Include": True}
    write_externals_yaml(
        {"sus_scrofa": {"gene": {db: {"Assembly": {"111": dict(selection)}} for db in ("VGNC Symbol", "Old Symbol")}}},
        os.path.join(str(tmp_path), "sus_scrofa_externals_modified.yml"),
    )
    g = build(symbols_world(), monkeypatch, tmp_path, 111)
    assert g.record.externals_settings == {113: 113, 114: 114, 115: 114}
    assert g.connection("SLA", "ENSSSCG3.1").as_dict == {"VGNC Symbol": {111: {115}}}


def test_a_release_between_listed_ones_is_one_without_cross_references_at_ensembl(monkeypatch, tmp_path):
    """No entry at 114 between entries at 113 and 115: Ensembl has no cross references there, and the build says so."""
    from idtrack.build.externals import write_externals_yaml

    os.makedirs(tmp_path, exist_ok=True)
    selection = {"Ensembl release": "113,115", "Include": True}
    write_externals_yaml(
        {"sus_scrofa": {"gene": {"VGNC Symbol": {"Assembly": {"111": dict(selection)}}}}},
        os.path.join(str(tmp_path), "sus_scrofa_externals_modified.yml"),
    )
    with pytest.warns(UserWarning, match=r"releases \[114\] hold no cross reference of any database") as caught:
        g = build(symbols_world(), monkeypatch, tmp_path, 111)
    assert not any("extend_modified_yaml" in str(w.message) for w in caught)
    assert g.record.externals_settings == {113: 113, 115: 115}


def test_a_release_before_the_listed_ones_is_one_the_file_does_not_cover(monkeypatch, tmp_path):
    """No entry at 113, before the listed releases: the file does not cover it, and the build says how to extend it."""
    from idtrack.build.externals import write_externals_yaml

    os.makedirs(tmp_path, exist_ok=True)
    selection = {"Ensembl release": "114,115", "Include": True}
    write_externals_yaml(
        {"sus_scrofa": {"gene": {"VGNC Symbol": {"Assembly": {"111": dict(selection)}}}}},
        os.path.join(str(tmp_path), "sus_scrofa_externals_modified.yml"),
    )
    with pytest.warns(UserWarning, match=r"no entry for sus_scrofa Ensembl releases \[113\].*extend_modified_yaml"):
        build(symbols_world(), monkeypatch, tmp_path, 111)


def test_a_mirbase_entry_links_only_where_it_names_one_gene_over_the_releases(monkeypatch, tmp_path):
    """A miRBase entry given to genes at several loci, at once or one after the other, links no gene.

    ``MI0000002`` and its label name genes 1 and 3 at 113 (rhesus ``mml-mir-663-7`` named many copies at 69 to 85);
    ``MI0000003`` names gene 2 at 114 and gene 3 at 115 (mouse ``MI0000399`` carried a retired gene back to another
    locus). Both are no nodes; ``MI0000001``, gene 1's own, stays, and the VGNC symbol that shares a node's text with
    nothing is untouched. Fails if entries are judged per release only (the moving entry would stay and the shared
    label would read the name at another release: two right answers would be wrong).

    One gene is not one stable id (:py:func:`idtrack.graph.genes.count_genes`): ``MI0000004`` names gene 1 and its
    copy on a patch (gene 4) at once; ``MI0000005`` names gene 5 at 113 and gene 6, which Ensembl's history made of it,
    at 114 and 115, at another place; ``MI0000007`` names gene 7 at 113 and gene 8, at an overlapping place without an
    event, after it. All three stay. Fails if genes are counted by stable id (the three would be left out; human has
    247 such entries of copies and 500 of successive ids).
    """
    genes = lifetimes(
        {
            "ENSSSCG1": [(113, 115, 1)],
            "ENSSSCG2": [(113, 115, 1)],
            "ENSSSCG3": [(113, 115, 1)],
            "ENSSSCG4": [(113, 115, 1)],
            "ENSSSCG5": [(113, 113, 1)],
            "ENSSSCG6": [(114, 115, 1)],
            "ENSSSCG7": [(113, 113, 1)],
            "ENSSSCG8": [(114, 115, 1)],
        }
    )
    externals = {
        113: [
            ("ENSSSCG1.1", "MI0000001", "miRBase", 111),
            ("ENSSSCG1.1", "MI0000002", "miRBase", 111),
            ("ENSSSCG3.1", "MI0000002", "miRBase", 111),
            ("ENSSSCG1.1", "ssc-mir-2", "miRBase label", 111),
            ("ENSSSCG3.1", "ssc-mir-2", "miRBase label", 111),
            ("ENSSSCG1.1", "STAT2", "VGNC Symbol", 111),
            ("ENSSSCG1.1", "MI0000004", "miRBase", 111),
            ("ENSSSCG4.1", "MI0000004", "miRBase", 111),
            ("ENSSSCG5.1", "MI0000005", "miRBase", 111),
            ("ENSSSCG7.1", "MI0000007", "miRBase", 111),
        ],
        114: [
            ("ENSSSCG2.1", "MI0000003", "miRBase", 111),
            ("ENSSSCG1.1", "MI0000001", "miRBase", 111),
            ("ENSSSCG6.1", "MI0000005", "miRBase", 111),
            ("ENSSSCG8.1", "MI0000007", "miRBase", 111),
        ],
        115: [("ENSSSCG3.1", "MI0000003", "miRBase", 111), ("ENSSSCG1.1", "MI0000001", "miRBase", 111)],
    }
    world = World(
        "sus_scrofa",
        {111: genes},
        events=[(1, "ENSSSCG5", 1, "ENSSSCG6", 1, 0.9)],
        sessions=[(1, 113, 114)],
        externals=externals,
        non_reference={111: {release: ["ENSSSCG4"] for release in (113, 114, 115)}},
        places={
            "ENSSSCG5": (50_000, 50_500),
            "ENSSSCG6": (60_000, 60_500),
            "ENSSSCG7": (70_000, 70_500),
            "ENSSSCG8": (70_400, 70_900),
        },
    )
    g = build(world, monkeypatch, tmp_path, 111)
    assert "MI0000002" not in g and "MI0000003" not in g and "ssc-mir-2" not in g
    assert g.connection("MI0000001", "ENSSSCG1.1").as_dict == {"miRBase": {111: {113, 114, 115}}}
    assert "STAT2" in g
    assert g.connection("MI0000004", "ENSSSCG4.1").as_dict == {"miRBase": {111: {113}}}
    assert g.connection("MI0000005", "ENSSSCG6.1").as_dict == {"miRBase": {111: {114}}}
    assert g.connection("MI0000007", "ENSSSCG8.1").as_dict == {"miRBase": {111: {114}}}
    assert g.record.counts["links_of_entries_of_several_genes"] == 6
    assert g.entries_of_several_genes == {"mi0000002", "mi0000003", "ssc-mir-2"}  # what the checks leave out


def test_external_id_keeps_the_spelling_of_its_latest_release(monkeypatch, tmp_path):
    """One node per identifier whatever the case; its name is the spelling Ensembl gives last.

    Fails if each spelling is a node of its own, or the node is named by an earlier spelling.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert "WNT4" in g and "Wnt4" not in g  # `Wnt4` was last seen at 113, `WNT4` at 115
    assert "STAT2" in g and "stat2" not in g  # both at 115: the spelling with more upper-case letters
    assert g.spelling("STAT2", "VGNC Symbol") == "STAT2"
    assert g.spelling("STAT2", "UniProtKB Gene Name") == "stat2"
    assert g.spelling("WNT4", "Old Symbol") == "Wnt4"
    # the merged node carries the links of every spelling
    assert g.connection("STAT2", "ENSSSCG1.1").as_dict == {
        "UniProtKB Gene Name": {111: {113, 114, 115}},
        "VGNC Symbol": {111: {114, 115}},
    }
    # both spellings are written at the last release, each by one database: each is the name exactly
    assert g.resolve_name("stat2") == ("STAT2", "exact")
    assert g.resolve_name("Stat2") == ("STAT2", "case")
    assert g.resolve_name("STAT2") == ("STAT2", "exact")


def test_spelling_of_a_release_is_how_the_database_wrote_the_id_at_that_release(monkeypatch, tmp_path):
    """A database that changed the letter case of a name is answered at each release as it wrote it there."""
    genes = lifetimes({"ENSSSCG1": [(113, 115, 1)], "ENSSSCG2": [(113, 115, 1)], "ENSSSCG3": [(113, 115, 1)]})
    name, symbol = "UniProtKB Gene Name", "VGNC Symbol"
    externals = {
        113: [("ENSSSCG1.1", "ZNF1", name, 111), ("ENSSSCG1.1", "ZNF1", symbol, 111)],
        114: [("ENSSSCG1.1", "Znf1", name, 111), ("ENSSSCG1.1", "ZNF1", symbol, 111)],
        115: [
            ("ENSSSCG1.1", "Znf1", name, 111),
            ("ENSSSCG1.1", "ZNF1", symbol, 111),
            # two spellings in one database at one release: the one with more links there
            ("ENSSSCG2.1", "Abc", name, 111),
            ("ENSSSCG3.1", "Abc", name, 111),
            ("ENSSSCG3.1", "ABC", name, 111),
        ],
    }
    world = World("sus_scrofa", {111: genes}, externals=externals)
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    built = maker.get_graph(forms=["gene"])

    for g in (built, TheGraph.load(maker.create_file_name(forms=["gene"]))):
        assert "ZNF1" in g and "Znf1" not in g  # both at 115, one link each: more upper-case letters
        assert g.spelling("ZNF1", symbol) == "ZNF1" and g.spelling("ZNF1", symbol, 113) == "ZNF1"
        assert g.spelling("ZNF1", name) == "Znf1"  # without a release: as the database writes it last
        assert [g.spelling("ZNF1", name, release) for release in (113, 114, 115)] == ["ZNF1", "Znf1", "Znf1"]
        assert g.spelling("ZNF1", name, 112) == "Znf1"  # a release at which the database does not have it
        assert "Abc" in g and "ABC" not in g  # two links write `Abc`, one `ABC`
        # the spelling belongs to the link; one gene given both spellings at one release has one value,
        # the one with more upper-case letters
        assert g.spelling("Abc", name, 115, via="ENSSSCG2.1") == "Abc"
        assert g.spelling("Abc", name, 115, via="ENSSSCG3.1") == "ABC"
        assert g.spelling("ZNF1", "No Such Database", 115) == "ZNF1"
    track = Track(built)
    assert track.gene_to_database("ENSSSCG1.1", name, 113) == (["ZNF1"], 0)
    assert track.gene_to_database("ENSSSCG1.1", name, 115) == (["Znf1"], 0)
    old = track.convert("ENSSSCG1.1", to_release=113, to_database=name)
    assert list(targets_of(old, "ENSSSCG1.1", best=False)) == ["ZNF1"]
    assert list(targets_of(track.convert("znf1", to_database=name), "ENSSSCG1.1", best=False)) == ["Znf1"]


def test_a_spelling_belongs_to_its_link(monkeypatch, tmp_path):
    """``Tc`` is a synonym of one mouse gene and ``tc`` one of Noto, in one database at one release.

    The graph keeps one node for the two strings and the spelling of every link. ``Tc`` typed exactly is the
    synonym of the first gene only, ``tc`` of Noto only; ``TC`` is neither exactly and is both by letter case. Each
    gene's id in the database is spelt as its own link writes it. Fails if one spelling is kept per database and
    release (``Tc`` would match "exactly" and answer both genes, and both genes' ids would be spelt alike).
    """
    genes = lifetimes({"ENSMUSG1": [(113, 115, 1)], "ENSMUSG2": [(113, 115, 1)]})
    synonym = "synonym_id::MGI Symbol"
    externals = {
        release: [
            ("ENSMUSG1.1", "synonym_id::Tc", synonym, 39),
            ("ENSMUSG2.1", "synonym_id::tc", synonym, 39),
            ("ENSMUSG1.1", "T", "MGI Symbol", 39),
            ("ENSMUSG2.1", "Noto", "MGI Symbol", 39),
        ]
        for release in (113, 114, 115)
    }
    g = build(World("mus_musculus", {39: genes}, externals=externals), monkeypatch, tmp_path, 39)
    node = "synonym_id::Tc" if "synonym_id::Tc" in g else "synonym_id::tc"
    assert ("synonym_id::Tc" in g) != ("synonym_id::tc" in g)  # one node for both strings
    assert g.spelling(node, synonym, 115, via="ENSMUSG1.1") == "synonym_id::Tc"
    assert g.spelling(node, synonym, 115, via="ENSMUSG2.1") == "synonym_id::tc"

    track = Track(g)
    assert g.resolve_name("Tc") == (node, "synonym:exact") and g.resolve_name("tc") == (node, "synonym:exact")
    assert genes_of(track.convert("Tc"), best=False) == ["ENSMUSG1.1"]
    assert genes_of(track.convert("tc"), best=False) == ["ENSMUSG2.1"]
    assert g.resolve_name("TC") == (node, "synonym:case")
    assert genes_of(track.convert("TC"), best=False) == ["ENSMUSG1.1", "ENSMUSG2.1"]
    assert {m.gene for m in g.genes_named("Tc")} == {"ENSMUSG1.1"}
    assert {m.gene for m in g.genes_named("tc")} == {"ENSMUSG2.1"}
    assert {m.gene for m in g.genes_named("TC", fold_case=True)} == {"ENSMUSG1.1", "ENSMUSG2.1"}
    assert {(m.name, m.gene) for m in g.genes_named("TC", fold_case=True)} == {
        ("Tc", "ENSMUSG1.1"),
        ("tc", "ENSMUSG2.1"),
    }  # each name as its link writes it (a synonym without the graph's prefix)
    assert [m.name for m in g.names_of("ENSMUSG2.1") if m.synonym] == ["tc"]
    # synonyms are no target database
    with pytest.raises(UnknownDatabaseError, match="no target"):
        track.gene_to_database("ENSMUSG1.1", synonym)
    path = os.path.join(str(tmp_path), "links.npz")
    g.save(path)
    loaded = TheGraph.load(path)
    assert genes_of(Track(loaded).convert("Tc"), best=False) == ["ENSMUSG1.1"]
    assert loaded.record.content_digest == g.record.content_digest


def test_frozen_parallel_assembly_does_not_supply_the_spelling_of_a_release_it_does_not_serve(monkeypatch, tmp_path):
    """GRCh37 still lists ``FEAT`` at the releases of GRCh38, which writes ``feat`` now.

    Fails if the frozen assembly supplies the spelling of a release it does not serve.
    """
    grch37 = lifetimes({"ENSG1": [(74, 77, 1)], "ENSG5": [(74, 77, 1)]})
    grch38 = lifetimes({"ENSG1": [(76, 77, 1)]})
    name = "UniProtKB Gene Name"
    externals = {
        74: [("ENSG1.1", "FEAT", name, 37)],
        75: [("ENSG1.1", "FEAT", name, 37)],
        76: [("ENSG1.1", "FEAT", name, 37), ("ENSG1.1", "FEAT", name, 38), ("ENSG5.1", "Only", name, 37)],
        # three links of GRCh37 against one of GRCh38
        77: [
            ("ENSG1.1", "FEAT", name, 37),
            ("ENSG5.1", "FEAT", name, 37),
            ("ENSG1.1", "FEAT", "Other Name", 37),
            ("ENSG1.1", "feat", name, 38),
            ("ENSG5.1", "ONLY", name, 37),
        ],
    }
    g = build(World("homo_sapiens", {37: grch37, 38: grch38}, externals=externals), monkeypatch, tmp_path, 38)

    assert g.serving_assembly == {74: 37, 75: 37, 76: 38, 77: 38}
    assert "feat" in g and "FEAT" not in g  # the spelling of the assembly that serves the latest release
    assert [g.spelling("feat", name, release) for release in (74, 75, 76, 77)] == ["FEAT", "FEAT", "FEAT", "feat"]
    assert g.spelling("feat", name) == "feat"
    assert g.spelling("feat", "Other Name") == "FEAT"  # a database that only the frozen assembly has: as it writes it
    # an id that no serving assembly has at any release is spelled as its own assembly spells it last
    assert "ONLY" in g and "Only" not in g and g.spelling("ONLY", name, 76) == "Only"
    track = Track(g)
    assert track.gene_to_database("ENSG1.1", name) == (["feat"], 0)
    assert track.gene_to_database("ENSG1.1", name, 76) == (["FEAT"], 0)
    assert track.gene_to_database("ENSG1.1", name, 75) == (["FEAT"], 0)


def respelled_names_world():
    """Pig genes whose databases changed the letter case of a name, and another gene with that string as a synonym.

    NCBI writes the name of ENSSSCG1 ``PRR2`` at 113 and 114; UniProt writes it ``prr2`` at 115, so the node is
    ``prr2``. ENSSSCG2 has the synonym ``PRR2`` at every release. ``STAT2`` (VGNC) and ``stat2`` (UniProt) are one
    name of ENSSSCG3 written in two ways at 115, and ``stat2`` is also a synonym of ENSSSCG2. ``Gone1`` names
    ENSSSCG3 at 113 only, where it was written ``GONE1`` by a second database.
    """
    genes = lifetimes({f"ENSSSCG{i}": [(113, 115, 1)] for i in (1, 2, 3)})
    synonym, ncbi, uniprot, vgnc = ids.SYNONYM_PREFIX, "EntrezGene", "UniProtKB Gene Name", "VGNC Symbol"
    always = [
        ("ENSSSCG2.1", f"{synonym}PRR2", f"{synonym}{vgnc}", 111),
        ("ENSSSCG2.1", f"{synonym}stat2", f"{synonym}{vgnc}", 111),
    ]
    early = always + [("ENSSSCG1.1", "PRR2", ncbi, 111)]
    externals = {
        113: early + [("ENSSSCG3.1", "Gone1", uniprot, 111), ("ENSSSCG3.1", "GONE1", ncbi, 111)],
        114: early + [("ENSSSCG3.1", "STAT2", vgnc, 111)],
        115: always
        + [
            ("ENSSSCG1.1", "prr2", uniprot, 111),
            ("ENSSSCG3.1", "STAT2", vgnc, 111),
            ("ENSSSCG3.1", "stat2", uniprot, 111),
        ],
    }
    return World("sus_scrofa", {111: genes}, externals=externals)


def test_name_as_a_database_wrote_it_at_the_release_is_an_exact_match(monkeypatch, tmp_path):
    """The step "exact" is judged against the spelling of the release, before any synonym step.

    Fails if a name as a database wrote it at the release is matched by letter case or as a synonym.
    """
    from idtrack import API

    world = respelled_names_world()
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 111, first=organisms.first_release("sus_scrofa"))).get_graph()
    synonym, ncbi, uniprot, vgnc = ids.SYNONYM_PREFIX, "EntrezGene", "UniProtKB Gene Name", "VGNC Symbol"
    assert "prr2" in g and "PRR2" not in g  # one node, named as the identifier is written at its last release
    assert [g.spelling("prr2", ncbi, release) for release in (113, 114)] == ["PRR2", "PRR2"]

    # typed as the database wrote the name at the release asked about: that name, not the other gene's synonym
    assert g.resolve_name("PRR2", 113) == ("prr2", "exact") and g.resolve_name("PRR2", 114) == ("prr2", "exact")
    # at 115 no database writes the name so, and the string is exactly the synonym
    assert g.resolve_name("PRR2", 115) == (f"{synonym}PRR2", "synonym:exact")
    assert g.resolve_name("PRR2") == (f"{synonym}PRR2", "synonym:exact")
    assert g.resolve_name("prr2", 115) == ("prr2", "exact") and g.resolve_name("prr2") == ("prr2", "exact")
    # today's spelling typed for a release that wrote it otherwise: the name by letter case (no synonym is `prr2`)
    assert g.resolve_name("prr2", 113) == ("prr2", "case") and g.resolve_name("Prr2", 113) == ("prr2", "case")
    # without a release the spelling is that of the release a conversion reads the name at: the
    # target release where the name exists there
    assert g.resolve_name("PRR2", None, None, 113) == ("prr2", "exact")
    assert g.resolve_name("PRR2", None, None, 115) == (f"{synonym}PRR2", "synonym:exact")
    assert g.resolve_name("PRR2", 115, None, 113) == (f"{synonym}PRR2", "synonym:exact")  # a release was named

    # one name written in two ways by two databases at one release: each is the name exactly
    assert g.resolve_name("STAT2", 115) == ("STAT2", "exact") and g.resolve_name("stat2", 115) == ("STAT2", "exact")
    assert g.resolve_name("stat2", 114) == (f"{synonym}stat2", "synonym:exact")  # only VGNC's `STAT2` at 114
    assert g.resolve_name("Stat2", 115) == ("STAT2", "case")
    # with the database named, its own spelling of the release decides
    assert g.resolve_name("stat2", 115, uniprot) == ("STAT2", "exact")
    assert g.resolve_name("stat2", 115, vgnc) == ("STAT2", "case")
    assert g.resolve_name("STAT2", 115, uniprot) == ("STAT2", "case")
    assert g.resolve_name("PRR2", 113, ncbi) == ("prr2", "exact")
    assert g.resolve_name("PRR2", 115, ncbi) == ("prr2", "exact")  # no id of NCBI at 115: as NCBI wrote it last
    assert g.resolve_name("prr2", 115, ncbi) == ("prr2", "case")
    # an identifier that does not exist at the release asked about is judged as at its last release
    assert g.resolve_name("Gone1", 115) == ("GONE1", "exact") and g.resolve_name("GONE1", 115) == ("GONE1", "exact")
    assert g.resolve_name("gone1", 115) == ("GONE1", "case") and g.resolve_name("Gone1", 113, ncbi) == ("GONE1", "case")

    track = Track(g)
    assert genes_of(track.convert("PRR2", from_release=113), best=False) == ["ENSSSCG1.1"]
    assert genes_of(track.convert("PRR2", from_release=115), best=False) == ["ENSSSCG2.1"]
    assert genes_of(track.convert("PRR2"), best=False) == ["ENSSSCG2.1"]
    old = track.convert("PRR2", to_release=113)  # read at the target release, where it is the name
    assert genes_of(old, best=False) == ["ENSSSCG1.1"] and old.from_release == 113
    assert genes_of(track.convert("stat2", from_release=115), best=False) == ["ENSSSCG3.1"]
    assert genes_of(track.convert("stat2", from_release=114), best=False) == ["ENSSSCG2.1"]

    api = API.build("sus_scrofa", 115, str(tmp_path))
    then = api.convert("PRR2", from_release=113, to_release=113)
    assert (then.graph_id, then.match, list(then.targets("best"))) == ("prr2", "exact", ["ENSSSCG1.1"])
    now = api.convert("PRR2", from_release=115)
    assert (now.graph_id, now.match, list(now.targets("best"))) == ("PRR2", "synonym:exact", ["ENSSSCG2.1"])
    back = api.convert("PRR2", to_release=113)
    assert (back.graph_id, back.match, list(back.targets("best")), release_read(back)) == (
        "prr2",
        "exact",
        ["ENSSSCG1.1"],
        113,
    )


def frozen_names_world():
    """GRCh37 serves the releases 74 and 75 and is still listed, frozen, at 76 and 77, which GRCh38 serves.

    ``OLDN`` names ENSG1 until 75; on GRCh38 ENSG1 is ``NEWN`` and ``OLDN`` is a synonym of ENSG2. ``GONE`` names
    ENSG3 until 75 and is nothing on GRCh38. The frozen assembly goes on listing both at 76 and 77. ``PARA`` is a
    name that only the frozen assembly has, and only at the releases that GRCh38 serves.
    """
    grch37 = lifetimes({"ENSG1": [(74, 77, 1)], "ENSG3": [(74, 77, 1)]})
    grch38 = lifetimes({"ENSG1": [(76, 77, 1)], "ENSG2": [(76, 77, 1)], "ENSG3": [(76, 77, 1)]})
    synonym, symbol = ids.SYNONYM_PREFIX, "HGNC Symbol"
    frozen = [("ENSG1.1", "OLDN", symbol, 37), ("ENSG3.1", "GONE", symbol, 37)]
    today = frozen + [
        ("ENSG1.1", "PARA", symbol, 37),
        ("ENSG1.1", "NEWN", symbol, 38),
        ("ENSG2.1", f"{synonym}OLDN", f"{synonym}{symbol}", 38),
        ("ENSG3.1", "Third", symbol, 38),
    ]
    return World("homo_sapiens", {37: grch37, 38: grch38}, externals={74: frozen, 75: frozen, 76: today, 77: today})


def test_string_exists_at_a_release_only_on_the_assembly_that_serves_it(monkeypatch, tmp_path, caplog):
    """A name that only the frozen assembly still lists does not exist at a release of GRCh38.

    Fails if a string exists at a release by the lists of an assembly that does not serve it.
    """
    import logging

    from idtrack import API

    world = frozen_names_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 38, first=organisms.first_release("homo_sapiens")))
    g = maker.get_graph()
    # a graph read from its file answers without announcing a computation: what it needs came with the file
    loaded = TheGraph.load(maker.create_file_name())
    with caplog.at_level(logging.INFO, logger="idtrack"):
        caplog.clear()  # what the build logged before
        assert loaded.resolve_name("OLDN", 77)[1] == "synonym:exact" and loaded.serving_line == g.serving_line
        assert genes_of(Track(loaded).convert("OLDN"), best=False) == ["ENSG2.1"]
        assert "being calculated" not in caplog.text
    synonym, symbol = ids.SYNONYM_PREFIX, "HGNC Symbol"
    assert g.serving_assembly == {74: 37, 75: 37, 76: 38, 77: 38}
    assert g.serving_line == {37: {74, 75}, 38: {76, 77}}
    assert g.connection("OLDN", "ENSG1.1").as_dict == {symbol: {37: {74, 75, 76, 77}}}  # listed to the last release

    # the old name is today a synonym of another gene: read as the synonym where GRCh38 serves, as the name before
    for release in (None, 76, 77):
        assert g.resolve_name("OLDN", release) == (f"{synonym}OLDN", "synonym:exact")
        assert g.resolve_name("oldn", release) == (f"{synonym}OLDN", "synonym:case")
    assert g.resolve_name("OLDN", 75) == ("OLDN", "exact") and g.resolve_name("OLDN", 74) == ("OLDN", "exact")
    assert g.resolve_name("OLDN", None, symbol) == ("OLDN", "exact")  # named as a symbol: the symbol it was
    # the database's synonyms come after all its names (a name of it at another release first)
    assert g.resolve_name("OLDN", 77, symbol) == ("OLDN", "exact")
    # a name that GRCh38 gave up and nothing replaced: found where it exists, which is not at release 77
    assert g.resolve_name("GONE") == ("GONE", "exact") and g._exists_at("GONE", 77, None) == (False, True)
    assert g._exists_at("GONE", 75, None) == (True, True) and g._exists_at("GONE", 77, symbol) == (False, True)
    # an identifier that only the frozen assembly ever has exists at no release, and is still read
    assert g._exists_at("PARA", 77, None) == (False, True) and g._exists_at("PARA", 77, symbol) == (False, True)
    assert g.resolve_name("PARA") == ("PARA", "exact") and g.resolve_name("para", 77) == ("PARA", "case")
    assert g.resolve_name("PARA", 77, symbol) == ("PARA", "exact")

    track = Track(g)
    assert genes_of(track.convert("OLDN"), best=False) == ["ENSG2.1"]
    assert genes_of(track.convert("OLDN", from_release=77), best=False) == ["ENSG2.1"]
    assert genes_of(track.convert("OLDN", from_release=75, to_release=75), best=False) == ["ENSG1.1"]
    gone = track.convert("GONE")
    assert genes_of(gone, best=False) == ["ENSG3.1"] and gone.from_release == 75  # read at its last release, followed
    para = track.convert("PARA")
    assert genes_of(para, best=False) == ["ENSG1.1"] and para.from_release == 77

    api = API.build("homo_sapiens", 77, str(tmp_path))
    for from_release in (None, 77):
        today = api.convert("OLDN", from_release=from_release)
        assert (today.graph_id, today.match, list(today.targets("best"))) == (
            "OLDN",
            "synonym:exact",
            ["ENSG2.1"],
        )
        assert (release_read(today), today.read_at_fallback) == (77, False)
    then = api.convert("OLDN", from_release=75, to_release=75)
    assert (then.graph_id, then.match, list(then.targets("best"))) == ("OLDN", "exact", ["ENSG1.1"])
    only = api.convert("PARA", from_release=77)
    assert (only.graph_id, only.match, list(only.targets("best"))) == ("PARA", "exact", ["ENSG1.1"])
    assert (release_read(only), only.read_at_fallback, (only.status in ("not_found", "unknown_version"))) == (
        77,
        False,
        False,
    )


def test_external_ids_are_stripped_of_surrounding_white_space(monkeypatch, tmp_path):
    """An identifier with a trailing space in Ensembl's table is the identifier without it.

    Fails if the white space is kept in a node's name.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert "14-3-3" in g and "14-3-3 " not in g
    assert not any(name != name.strip() for name in g.nodes)


def test_separator_variant_wins_over_a_cut_suffix(monkeypatch, tmp_path):
    """``SLA_1`` is ``SLA-1``, never ``SLA``; the match is reported as a separator variant.

    Fails if a suffix after a separator is cut off before the separator variants are tried.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert g.resolve_name("SLA_1") == ("SLA-1", "separator")
    assert g.resolve_name("sla_1") == ("SLA-1", "separator")
    assert g.resolve_name("SLA-1") == ("SLA-1", "exact")


def test_suffix_of_an_external_id_is_never_cut_off(monkeypatch, tmp_path):
    """An unknown ``X-12`` is not ``X`` and ``NM_713028147`` is not ``NM``.

    Fails if an unknown string is read as the identifier before its last separator.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert g.resolve_name("SLA-12") == (None, None)
    assert g.resolve_name("SLA_12") == (None, None)
    assert g.resolve_name("WNT4_713028147") == (None, None)


def test_ensembl_versions_are_read_after_a_dot_only(monkeypatch, tmp_path):
    """An Ensembl version is read after ``.`` only; a symbol followed by ``.<digits>`` is not the symbol.

    ``ENSG..._2`` and ``ENSG...-2`` are a tool's suffix for a repeated name as often as a version: they stay not found.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert g.resolve_name("ENSSSCG1.1") == ("ENSSSCG1.1", "exact")
    assert g.resolve_name("ensssCG1.1") == ("ENSSSCG1.1", "case")
    assert g.resolve_name("ENSSSCG1_1") == (None, None)
    assert g.resolve_name("ensssCG1-1") == (None, None)
    assert g.resolve_name("SLA.1") == ("SLA-1", "separator")  # as R writes `SLA-1`; not a version of `SLA`
    assert g.resolve_name("SLA.7") == (None, None)  # `SLA` is a VGNC symbol: nothing is cut off a symbol
    assert g.resolve_name("ENSSSCG1") == ("ENSSSCG1", "exact")


def versions_world():
    """Pig genes with several versions, a retired one, and ids of accession, symbol and gene-name databases.

    G1 had version 2 at 110 and 111 and has version 4 since 112 (versions 1 and 3 never existed); G2 was retired
    after 112; G3 is current. Transcripts and translations follow their genes with version 1.
    """
    genes = lifetimes(
        {"ENSSSCG1": [(110, 111, 2), (112, 115, 4)], "ENSSSCG2": [(110, 112, 6)], "ENSSSCG3": [(110, 115, 1)]}
    )
    per_release = [
        ("ENSSSCT3.1", "NM_0001", "RefSeq_mRNA", 111, "transcript", {"version": 9}),
        ("ENSSSCP3.1", "P04637", "Uniprot/SWISSPROT", 111, "translation", {"version": 4}),
        ("ENSSSCG3.1", "SLA", "VGNC Symbol", 111),
        ("ENSSSCG3.1", "ABC1", "UniProtKB Gene Name", 111),
        # one string that is a RefSeq accession and a gene symbol
        ("ENSSSCT3.1", "BOTH", "RefSeq_mRNA", 111, "transcript", {"version": 3}),
        ("ENSSSCG3.1", "BOTH", "VGNC Symbol", 111),
    ]
    return World("sus_scrofa", {111: genes}, externals={115: per_release, 114: per_release})


def test_version_newer_than_the_graph_is_read_as_the_latest_version(monkeypatch, tmp_path):
    """A higher version of an id that is active at the last release may be newer than the graph.

    Fails if such a version is not read as the latest version, flagged, or if a string without a version is.
    """
    world = versions_world()
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 111)).construct_graph()

    assert g.versions_of("ENSSSCG1") == ("ENSSSCG1.2", "ENSSSCG1.4")
    for written in ("ENSSSCG1.5", "ENSSSCG1.99", "ensssCG1.5"):
        assert g.resolve_name(written) == ("ENSSSCG1.4", "version_newer_than_graph"), written
        assert g.known_versions(written) == ("ENSSSCG1.2", "ENSSSCG1.4")
    for written in ("ENSSSCG1_5", "ensssCG1-5"):  # no version: not found, and no version to name
        assert g.resolve_name(written) == (None, None) and g.known_versions(written) == (), written
    # transcripts and translations have no node without version: the same rule through their versions
    assert g.resolve_name("ENSSSCT1.2") == ("ENSSSCT1.1", "version_newer_than_graph")
    assert g.resolve_name("ENSSSCP3.7") == ("ENSSSCP3.1", "version_newer_than_graph")
    # a version that the graph holds is itself, and has no "known versions" to report
    assert g.resolve_name("ENSSSCG1.2") == ("ENSSSCG1.2", "exact") and g.known_versions("ENSSSCG1.2") == ()

    track = Track(g)
    assert genes_of(track.convert("ENSSSCG1.99"), best=False) == ["ENSSSCG1.4"]
    assert track.convert("ENSSSCG1.99").graph_id == "ENSSSCG1.4"


def test_other_unknown_versions_match_nothing_and_the_versions_that_exist_are_named(monkeypatch, tmp_path):
    """A lower version, one in a gap, or any version of a retired id is not another version.

    Fails if such a version is read as a version the graph holds, or its error does not name those versions.
    """
    from idtrack import UnknownVersionError

    world = versions_world()
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 111)).construct_graph()
    track = Track(g)

    cases = {
        "ENSSSCG1.1": ("ENSSSCG1.2", "ENSSSCG1.4"),  # lower than every version
        "ENSSSCG1.3": ("ENSSSCG1.2", "ENSSSCG1.4"),  # in a gap
        "ENSSSCG2.7": ("ENSSSCG2.6",),  # higher, but the id was retired after 112: the graph knows all its versions
        "ENSSSCG2.5": ("ENSSSCG2.6",),
        "ENSSSCT2.9": ("ENSSSCT2.1",),  # a transcript of the retired gene
    }
    for written, held in cases.items():
        assert g.resolve_name(written) == (None, None), written
        assert g.known_versions(written) == held, written
        with pytest.raises(UnknownVersionError) as caught:
            track.convert(written)
        assert caught.value.versions == held and caught.value.identifier == written
        assert ", ".join(held) in str(caught.value)
    # not an Ensembl id of the graph at all: unknown, with nothing to name
    for written in ("ENSSSCG9.1", "NOPE.3", "SLA.7", "ENSSSCG1_3"):
        assert g.resolve_name(written) == (None, None) and g.known_versions(written) == ()
        assert nothing(track.convert(written))


def test_version_suffix_is_cut_only_off_ids_of_accession_databases(monkeypatch, tmp_path):
    """`NM_0001.9` is `NM_0001` with the version its link attached; a symbol is never cut.

    A version above every version the links attached is the latest, flagged (`NM_0001.12`); a symbol, a gene name, or
    a string that is also a symbol is not cut, whatever version a link of it attaches (`BOTH.3`). Fails if a version
    is cut off a symbol, or an accession's version is not read with what its link attached.
    """
    world = versions_world()
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 111)).construct_graph()

    assert g.resolve_name("NM_0001.9") == ("NM_0001", "version")
    assert g.resolve_name("nm_0001.12") == ("NM_0001", "version_newer_than_graph")
    assert g.resolve_name("P04637.4") == ("P04637", "version")
    assert g.resolve_name("P04637.2") == (None, None) and g.known_versions("P04637.2") == ("P04637.4",)
    assert g.resolve_name("NM_0001_9") == (None, None) and g.resolve_name("NM_0001-9") == (None, None)
    assert g.resolve_name("SLA.7") == (None, None)  # a symbol of the organism
    assert g.resolve_name("ABC1.2") == (None, None)  # a gene name of UniProt: not an accession
    assert g.resolve_name("BOTH.3") == (None, None)  # an accession that is also a symbol
    assert g.resolve_name("BOTH") == ("BOTH", "exact")
    track = Track(g)
    assert genes_of(track.convert("NM_0001.9"), best=False) == ["ENSSSCG3.1"] and nothing(track.convert("SLA.7"))


def test_synonym_is_found_and_reported_as_such():
    """A name that is only a synonym resolves to the synonym node, and the way of matching says so."""
    g = TheGraph(assembly=38, confident_for_release=[100])
    g.add_node(f"{ids.SYNONYM_PREFIX}CBF-A", **{ids.NODE_TYPE_KEY: ids.EXTERNAL})
    g.add_node("NFYA", **{ids.NODE_TYPE_KEY: ids.EXTERNAL})
    g.add_node("ENSG1.1", **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["gene"]})
    # the two are identifiers of the graph: each carries a link (a node that carries none is no identifier)
    g.add_edge(
        f"{ids.SYNONYM_PREFIX}CBF-A",
        "ENSG1.1",
        **{ids.CONNECTION_KEY: {f"{ids.SYNONYM_PREFIX}HGNC Symbol": {38: {100}}}},
    )
    g.add_edge("NFYA", "ENSG1.1", **{ids.CONNECTION_KEY: {"HGNC Symbol": {38: {100}}}})

    assert g.resolve_name("CBF-A") == (f"{ids.SYNONYM_PREFIX}CBF-A", "synonym:exact")
    assert g.resolve_name("cbf_a") == (f"{ids.SYNONYM_PREFIX}CBF-A", "synonym:separator")
    assert g.resolve_name("nfya") == ("NFYA", "case")


def test_each_step_is_tried_on_names_and_then_on_synonyms_before_the_next_step(monkeypatch, tmp_path):
    """An exact synonym wins over a separator variant of another gene's name; a name wins in a step.

    Fails if every step is tried on the names before any step on the synonyms (the separator variant would win).
    """
    genes = lifetimes({"ENSMUSG1": [(103, 104, 1)], "ENSMUSG2": [(103, 104, 1)], "ENSMUSG3": [(103, 104, 1)]})
    synonym = f"{ids.SYNONYM_PREFIX}"
    externals = {
        104: [
            ("ENSMUSG1.1", "H3-3b", "MGI Symbol", 39),  # a name of one gene
            ("ENSMUSG2.1", f"{synonym}H3.3B", f"{synonym}MGI Symbol", 39),  # a synonym of another
            ("ENSMUSG3.1", "Abc1", "MGI Symbol", 39),  # a string that is a name and a synonym
            ("ENSMUSG1.1", f"{synonym}Abc1", f"{synonym}MGI Symbol", 39),
            ("ENSMUSG3.1", f"{synonym}NM_77", f"{synonym}RefSeq_mRNA", 39),
        ]
    }
    g = build(World("mus_musculus", {39: genes}, externals=externals), monkeypatch, tmp_path, 39)

    assert g.resolve_name("H3.3B") == (f"{synonym}H3.3B", "synonym:exact")  # not the name `H3-3b`
    assert g.resolve_name("h3.3b") == (f"{synonym}H3.3B", "synonym:case")  # nor here: case comes before separators
    assert g.resolve_name("H3-3b") == ("H3-3b", "exact")
    assert g.resolve_name("h3-3B") == ("H3-3b", "case")
    assert g.resolve_name("H3_3b") == ("H3-3b", "separator")  # no synonym is written so: the name's variant
    assert g.resolve_name("Abc1") == ("Abc1", "exact") and g.resolve_name("ABC1") == ("Abc1", "case")
    assert g.resolve_name(f"{synonym}Abc1") == (f"{synonym}Abc1", "exact")
    track = Track(g)
    assert genes_of(track.convert("H3.3B"), best=False) == ["ENSMUSG2.1"] and genes_of(
        track.convert("H3_3b"), best=False
    ) == ["ENSMUSG1.1"]


def reused_strings_world():
    """Five mouse genes whose databases reuse strings over the releases 103 to 106.

    ``slit2`` is a synonym of ENSMUSG1 until 104, and ``Slit2`` is the name of ENSMUSG2 from 105; ``Apc10`` is the
    name of ENSMUSG3 until 104 and a synonym of ENSMUSG4 from 105; ``Ab-1`` names ENSMUSG1 until 104 and ``Ab_1``
    names ENSMUSG2 from 105; ENSMUSG5 is merged into ENSMUSG3 between 104 and 105, and the symbol database lists
    the retired id as a synonym of ENSMUSG4 afterwards.
    """
    genes = lifetimes({f"ENSMUSG{i}": [(103, 106, 1)] for i in (1, 2, 3, 4)} | {"ENSMUSG5": [(103, 104, 1)]})
    synonym, symbol = ids.SYNONYM_PREFIX, "MGI Symbol"
    early = [
        ("ENSMUSG1.1", f"{synonym}slit2", f"{synonym}{symbol}", 39),
        ("ENSMUSG3.1", "Apc10", symbol, 39),
        ("ENSMUSG1.1", "Ab-1", symbol, 39),
    ]
    late = [
        ("ENSMUSG2.1", "Slit2", symbol, 39),
        ("ENSMUSG4.1", f"{synonym}Apc10", f"{synonym}{symbol}", 39),
        ("ENSMUSG2.1", "Ab_1", symbol, 39),
        ("ENSMUSG4.1", f"{synonym}ENSMUSG5", f"{synonym}{symbol}", 39),
    ]
    return World(
        "mus_musculus",
        {39: genes},
        events=[(1, "ENSMUSG5", 1, "ENSMUSG3", 1, 0.9)],
        sessions=[(1, 104, 105)],
        externals={103: early, 104: early, 105: late, 106: late},
    )


def test_string_means_the_node_that_exists_at_the_release_asked_about(monkeypatch, tmp_path):
    """Existence at the release decides before the spelling does; then the order of the steps.

    Fails if the spelling is judged before existence at the release (``slit2`` at 103 would be ``Slit2``).
    """
    g = build(reused_strings_world(), monkeypatch, tmp_path, 39)
    synonym = ids.SYNONYM_PREFIX

    # an old synonym of one gene and, in another letter case, the name of another gene today
    assert g.resolve_name("slit2") == ("Slit2", "case")  # no release named: the last release of the graph
    assert g.resolve_name("slit2", 106) == ("Slit2", "case") and g.resolve_name("slit2", 105) == ("Slit2", "case")
    assert g.resolve_name("slit2", 103) == (f"{synonym}slit2", "synonym:exact")
    # an old name of one gene and a synonym of another gene today
    assert g.resolve_name("Apc10") == (f"{synonym}Apc10", "synonym:exact")
    assert g.resolve_name("Apc10", 104) == ("Apc10", "exact")
    assert g.resolve_name("apc10") == (f"{synonym}Apc10", "synonym:case")
    assert g.resolve_name("apc10", 103) == ("Apc10", "case")
    # two names that differ in the separator only: the one of the release
    assert g.resolve_name("ab.1") == ("Ab_1", "separator") and g.resolve_name("ab.1", 103) == ("Ab-1", "separator")
    assert g.resolve_name("Ab-1") == ("Ab_1", "separator") and g.resolve_name("Ab-1", 103) == ("Ab-1", "exact")
    # where none of them exists (a release the graph does not have): the readings of the latest release at which one
    # exists (106), by the order of the steps there
    assert g.resolve_name("slit2", 90) == ("Slit2", "case")
    assert g.resolve_name("Apc10", 90) == (f"{synonym}Apc10", "synonym:exact")
    assert g.resolve_name("ab.1", 90) == ("Ab_1", "separator")
    assert not g.readings("slit2", 90).here
    # a string that is spelt as a node says so when asked for it, and is still read by existence
    assert g.resolve_name(f"{synonym}slit2") == (f"{synonym}slit2", "exact")  # nothing else it can mean
    assert g.resolve_name("slit2", np.int64(103)) == (f"{synonym}slit2", "synonym:exact")

    # with the database named, a node exists where it is an id of that database
    symbol = "MGI Symbol"
    assert g.resolve_name("Apc10", None, symbol) == ("Apc10", "exact")  # MGI's names before its synonyms (56)
    assert g.resolve_name("slit2", 103, symbol) == ("Slit2", "case")  # the old synonym is no MGI symbol either
    assert g.resolve_name("ab.1", None, symbol) == ("Ab_1", "separator")
    assert g.resolve_name("ab.1", 103, symbol) == ("Ab-1", "separator")
    assert g.resolve_name("Apc10", None, "RefSeq_mRNA") == ("Apc10", "exact")  # of no node: the order of the steps


def test_ensembl_id_is_never_passed_over_for_a_synonym_spelt_the_same(monkeypatch, tmp_path):
    """A retired Ensembl id is an id of Ensembl's history, whatever a database lists it as today.

    Fails if a synonym spelt as the retired id is taken in its place.
    """
    g = build(reused_strings_world(), monkeypatch, tmp_path, 39)
    synonym = ids.SYNONYM_PREFIX
    assert g.is_active(f"{synonym}ENSMUSG5", 106) and not g.is_active("ENSMUSG5.1", 106)

    for release in (None, 103, 106):
        assert g.resolve_name("ENSMUSG5", release) == ("ENSMUSG5", "exact")
        assert g.resolve_name("ensmusg5", release) == ("ENSMUSG5", "case")
        assert g.resolve_name("ENSMUSG5.1", release) == ("ENSMUSG5.1", "exact")
        assert g.resolve_name("ensmusg5.1", release) == ("ENSMUSG5.1", "case")
    track = Track(g)
    # its successor, not the gene of today's synonym
    assert genes_of(track.convert("ENSMUSG5"), best=False) == ["ENSMUSG3.1"]
    assert genes_of(track.convert(f"{synonym}ENSMUSG5"), best=False) == ["ENSMUSG4.1"]


def test_engine_and_api_read_a_string_by_the_one_rule_of_the_graph(monkeypatch, tmp_path):
    """The engine does not take a string that happens to be a node as that node; the API agrees.

    Fails if the engine and the API read one string differently.
    """
    from idtrack import API

    world = reused_strings_world()
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 39, first=organisms.first_release("mus_musculus"))).get_graph()
    synonym = ids.SYNONYM_PREFIX
    track = Track(g)

    # `Apc10` is a node (an old name): without a release the string is today's synonym of another gene
    assert "Apc10" in g
    assert genes_of(track.convert("Apc10"), best=False) == ["ENSMUSG4.1"]
    assert genes_of(track.convert("Apc10", from_release=103), best=False) == ["ENSMUSG3.1"]
    assert genes_of(track.convert("slit2"), best=False) == ["ENSMUSG2.1"] and genes_of(
        track.convert("slit2", from_release=104), best=False
    ) == ["ENSMUSG1.1"]
    assert genes_of(track.convert("ab.1"), best=False) == ["ENSMUSG2.1"] and genes_of(
        track.convert("ab.1", from_release=103), best=False
    ) == ["ENSMUSG1.1"]
    assert track.convert("Apc10", from_release=103).graph_id == "Apc10"
    # named as a symbol of the database, the string is the symbol it was, read where it last was one
    named = track.convert("Apc10", from_database="MGI Symbol")
    assert genes_of(named, best=False) == ["ENSMUSG3.1"] and named.from_release == 104
    assert genes_of(track.convert("slit2", from_database="MGI Symbol"), best=False) == ["ENSMUSG2.1"]
    # a database's synonyms are read under its name; the graph's name of them is no database
    with pytest.raises(UnknownDatabaseError, match="own name"):
        track.convert("Slit2", from_database=f"{synonym}MGI Symbol")
    with pytest.raises(UnknownDatabaseError, match="not an external database of this graph"):
        track.convert("nothing at all", from_database="No Such Database")

    api = API.build("mus_musculus", 106, str(tmp_path))
    today = api.convert("Apc10")
    assert (today.graph_id, today.match, list(today.targets("best"))) == ("Apc10", "synonym:exact", ["ENSMUSG4.1"])
    then = api.convert("Apc10", from_release=103)
    assert (then.graph_id, then.match, list(then.targets("best"))) == ("Apc10", "exact", ["ENSMUSG3.1"])
    lower = api.convert("slit2")
    assert (lower.graph_id, lower.match, list(lower.targets("best"))) == ("Slit2", "case", ["ENSMUSG2.1"])
    old = api.convert("slit2", from_release=104)
    assert (old.graph_id, old.match, list(old.targets("best"))) == ("slit2", "synonym:exact", ["ENSMUSG1.1"])
    # spelt exactly as today's name, asked from a release that had only the synonym in another letter case
    spelt = api.convert("Slit2", from_release=103)
    assert (spelt.graph_id, spelt.match, list(spelt.targets("best"))) == (
        "slit2",
        "synonym:case",
        ["ENSMUSG1.1"],
    )
    assert spelt.read_at_fallback is False
    # the graph's name of a synonym is no identifier
    with pytest.raises(InvalidArgumentError, match="internal prefix"):
        api.convert(f"{synonym}ENSMUSG5", from_release=103)
    as_symbol = api.convert("Apc10", from_database="MGI Symbol")
    assert (as_symbol.graph_id, as_symbol.match, list(as_symbol.targets("best"))) == ("Apc10", "exact", ["ENSMUSG3.1"])
    batch = api.convert_many(["Apc10", "ENSMUSG5"])
    assert [list(item.targets()) for item in batch] == [["ENSMUSG4.1"], ["ENSMUSG3.1"]]

    # the source of a list is inferred from what each string means at each release: the old name at 103
    # and 104; at 105 and 106 it is only today's synonym, which places no list
    counts = dict(api.date_list(["Apc10"]).by_kind["symbols"].counts)
    assert counts == {103: 1, 104: 1}


def test_unknown_identifier_with_many_separators_is_answered_at_once(monkeypatch, tmp_path):
    """Resolution does not enumerate the 2^n dash/underscore variants.

    Fails if every variant is tried (2^39 for this string).
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)
    unknown = "-".join(["a_b"] * 20)  # 39 separators: 2^39 variants

    started = time.perf_counter()
    assert g.resolve_name(unknown) == (None, None)
    assert g.resolve_name(unknown.upper()) == (None, None)
    assert time.perf_counter() - started < 0.5


@pytest.mark.wrong_argument_type
def test_release_of_a_name_must_be_an_integer():
    """A release that is not an integer is refused, not read as "no release"."""
    g = TheGraph(assembly=38, confident_for_release=[100])
    g.add_node("A", **{ids.NODE_TYPE_KEY: ids.EXTERNAL})
    g.add_node("ENSG1.1", **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["gene"]})
    g.add_edge("A", "ENSG1.1", **{ids.CONNECTION_KEY: {"HGNC Symbol": {38: {100}}}})  # an external id: a link

    for bad in (1.5, "100", True):
        with pytest.raises(ArgumentTypeError, match="`from_release` must be an integer Ensembl release"):
            g.resolve_name("A", bad)
        with pytest.raises(ArgumentTypeError, match="`to_release` must be an integer Ensembl release"):
            g.resolve_name("A", None, None, bad)
    assert g.resolve_name("A", np.int64(100), None, np.int64(100)) == ("A", "exact")


@pytest.mark.wrong_argument_type
def test_identifier_must_be_a_string():
    """Anything but a string is refused with a clear error."""
    g = TheGraph(assembly=38, confident_for_release=[100])
    g.add_node("A", **{ids.NODE_TYPE_KEY: ids.EXTERNAL})

    for bad in (None, 0, 1.5, ["A"]):
        with pytest.raises(ArgumentTypeError, match="must be a string"):
            g.resolve_name(bad)


def test_base_gene_id_listed_as_external_id_stays_a_base_id(monkeypatch, tmp_path):
    """A database that lists an Ensembl gene id as its identifier does not turn the base id into an external id."""
    genes = lifetimes({"ENSMUSG1": [(103, 104, 1)], "ENSMUSG2": [(103, 104, 2)]})
    externals = {104: [("ENSMUSG2.2", "ENSMUSG1", "Some Database", 39), ("ENSMUSG2.2", "Sym", "MGI Symbol", 39)]}
    g = build(World("mus_musculus", {39: genes}, externals=externals), monkeypatch, tmp_path, 39)

    assert g.node_type("ENSMUSG1") == ids.BASE_ENSEMBL_TYPE["gene"]
    assert ids.BASE_ENSEMBL_TYPE["gene"] not in g.available_external_databases
    assert g.available_external_databases == {"MGI Symbol"}
    assert g.misplaced_external_entries == ("ENSMUSG1",)
    assert [n for n, _ in g.xref_edges("ENSMUSG1")] == ["ENSMUSG1.1"]


# ------------------------------------------------------------------------------------------------ assemblies


def handoff_world(externals=None):
    """Sscrofa10.2 serves releases 88 and 89, Sscrofa11.1 releases 90 and 91."""
    old = lifetimes({"ENSSSCG1": [(88, 89, 1)], "ENSSSCG2": [(88, 89, 1)]})
    new = lifetimes({"ENSSSCG2": [(90, 91, 2)], "ENSSSCG3": [(90, 91, 1)]})
    return World("sus_scrofa", {102: old, 111: new}, externals=externals)


def test_assembly_without_external_ids_still_has_base_ids(monkeypatch, tmp_path):
    """Base ids exist for every assembly of the graph, not only for those with external edges.

    Fails if base ids are added only where an assembly has external ids.
    """
    world = handoff_world(externals={91: [("ENSSSCG3.1", "SYM", "VGNC Symbol", 111)]})
    g = build(world, monkeypatch, tmp_path, 111)

    assert g.node_type("ENSSSCG1") == ids.BASE_ENSEMBL_TYPE["gene"]
    assert g.connection("ENSSSCG1", "ENSSSCG1.1").as_dict == {"base_ensembl_gene": {102: {88, 89}}}
    assert g.connection("ENSSSCG2", "ENSSSCG2.2").as_dict == {"base_ensembl_gene": {111: {90, 91}}}
    assert g.active_ranges("ENSSSCG2") == [[88, 91]]
    assert g.available_assemblies == {102, 111}


def test_all_inclusive_ranges_of_a_gene_that_never_lived_on_the_primary_assembly(monkeypatch, tmp_path):
    """No ``KeyError`` for genes of releases that an earlier assembly serves.

    Fails if the ranges of such a gene are read on the primary assembly only.
    """
    g = build(handoff_world(), monkeypatch, tmp_path, 111)

    assert g.get_active_ranges_of_id_ensembl_all_inclusive("ENSSSCG1.1") == [[88, 89]]
    assert g.get_active_ranges_of_base_id_alternative("ENSSSCG1") == [[88, 89]]
    assert g.get_active_ranges_of_base_id_alternative("ENSSSCG2") == [[88, 91]]
    assert g.record.serving_assembly == g.serving_assembly == {88: 102, 89: 102, 90: 111, 91: 111}
    assert g.assembly_releases == {102: (88, 89), 111: (90, 91)}
    assert g.record.releases_per_assembly == {102: (88, 89), 111: (90, 91)}


def test_relation_of_a_transcript_is_named_after_the_assembly_of_the_edge():
    """A transcript of an earlier assembly is reported on that assembly, like its gene.

    Fails if a transcript's relation is named after the primary assembly.
    """
    g = TheGraph(assembly=111, confident_for_release=[73, 74, 90])
    g.add_node("ENSSSCT1.1", **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["transcript"]})
    g.add_node("ENSSSCG1.1", **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["gene"]})
    g.add_node("ENSSSCG1", **{ids.NODE_TYPE_KEY: ids.BASE_ENSEMBL_TYPE["gene"]})
    g.add_edge("ENSSSCT1.1", "ENSSSCG1.1", **{ids.CONNECTION_KEY: {"ensembl_transcript": {102: {73, 74}, 111: {90}}}})
    g.add_edge("ENSSSCG1", "ENSSSCG1.1", **{ids.CONNECTION_KEY: {"base_ensembl_gene": {102: {73, 74}, 111: {90}}}})

    assert g.trios("ENSSSCT1.1") == {
        ("assembly_102_ensembl_transcript", 102, 73),
        ("assembly_102_ensembl_transcript", 102, 74),
        ("assembly_111_ensembl_transcript", 111, 90),
    }
    assert g.get_id_list("ensembl_transcript", 102, 73) == ["ENSSSCT1.1"]
    assert g.get_id_list("ensembl_gene", 102, 73) == ["ENSSSCG1.1"]
    assert g.get_id_list("ensembl_transcript", 111, 73) == []
    assert g.assembly_releases == {102: (73, 74), 111: (90,)}
    assert g.serving_assembly == {73: 102, 74: 102, 90: 111}  # derived from the edges of a graph made by hand


def test_backbone_follows_the_assembly_that_serves_each_release(monkeypatch, tmp_path):
    """The backbone holds the ids of the default primary assembly where it has the release.

    Fails if an id of a parallel assembly enters the backbone at a release the primary assembly has.
    """
    grch37 = lifetimes({"ENSG1": [(100, 101, 1)], "ENSG2": [(100, 101, 1)]})
    grch38 = lifetimes({"ENSG1": [(100, 100, 1), (101, 101, 2)], "ENSG2": [(100, 100, 1)]})
    world = World("homo_sapiens", {37: grch37, 38: grch38})

    g38 = build(world, monkeypatch, tmp_path / "b", 38)
    assert g38.serving_assembly == {100: 38, 101: 38}
    assert g38.active_ranges("ENSG1.1") == [[100, 100]]
    assert g38.active_ranges("ENSG1.2") == [[101, INF]]
    assert g38.active_ranges("ENSG2.1") == [[100, 100]]
    with pytest.raises(InvalidArgumentError, match="default primary assembly"):
        build(world, monkeypatch, tmp_path / "a", 37)  # the frozen GRCh37 is no primary assembly at 101


def test_graph_of_an_earlier_primary_assembly_ends_at_its_last_release(monkeypatch, tmp_path):
    """The releases after the snapshot of the primary assembly are not part of the graph.

    Fails if releases after the snapshot enter the graph.
    """
    g = build(handoff_world(), monkeypatch, tmp_path, 102)

    assert g.releases == (88, 89)
    assert g.active_ranges("ENSSSCG1.1") == [[88, INF]]
    assert "ENSSSCG3.1" not in g


# -------------------------------------------------------------------------------------- what cannot be built


@pytest.mark.parametrize("unversioned", [True, {100}, {101}])
def test_organism_without_id_versions_is_refused_before_any_work(monkeypatch, tmp_path, unversioned):
    """Ids without versions, in all releases or in one, are not supported; the error says so.

    Fails if the build starts before it refuses, or the error does not name the first release without versions.
    """
    genes = lifetimes({"YAL001C": [(100, 101, 1)]})
    world = World("homo_sapiens", {38: genes}, unversioned=unversioned)
    world.install(monkeypatch)
    monkeypatch.setattr(GraphMaker, "history", lambda *a, **k: pytest.fail("the history must not be built"))
    maker = GraphMaker(world.manager(tmp_path, 38))

    with pytest.raises(BuildError, match="Organisms whose Ensembl ids carry no versions are not supported") as refusal:
        maker.get_graph(forms=["gene"])
    release = 100 if unversioned is True else min(unversioned)
    assert f"the gene ids of homo_sapiens have no version at Ensembl release {release}" in str(refusal.value)
    assert not os.path.exists(maker.create_file_name(forms=["gene"]))


def test_split_id_says_how_many_delimiters_it_found():
    """The error of a malformed node name states the number of delimiters found.

    Fails if the error does not say how many it found.
    """
    from idtrack.errors import IntegrityError

    with pytest.raises(IntegrityError, match="'ENSG000001' has 0 delimiters"):
        ids.split("ENSG000001")
    with pytest.raises(IntegrityError, match="has 2 delimiters"):
        ids.split("ENSG000001.1.2")
    assert ids.split("ENSG000001.7") == ("ENSG000001", "7")


# ---------------------------------------------------------------------------------------------- compact and shared


def test_release_sets_are_shared_immutable_and_carry_their_mask(monkeypatch, tmp_path):
    """Release sets are interned frozen sets with a bit mask; no edge owns a set of its own.

    Fails if an edge owns a set of its own, or a set lacks its mask.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    stat2 = g.connection("STAT2", "ENSSSCG1.1")
    base = g.connection("ENSSSCG2", "ENSSSCG2.1")
    assert isinstance(stat2.releases, ReleaseSet) and isinstance(stat2.releases, frozenset)
    assert stat2.releases == {113, 114, 115} and stat2.releases.mask == (1 << 113) | (1 << 114) | (1 << 115)
    assert base.releases is stat2.releases  # one object per distinct set
    assert g.connection("ENSSSCG3", "ENSSSCG3.1") is base  # one object per distinct connection
    for node in g.nodes:
        for _, connection in g.xref_edges(node):
            union = set()
            for _database, _assembly, releases in connection.items:
                assert isinstance(releases, ReleaseSet)
                union |= releases
            assert connection.releases == union
    with pytest.raises(AttributeError):
        stat2.releases.add(116)


def test_a_release_set_gives_its_runs_of_consecutive_releases():
    """The one helper of release ranges (the explained path's places and non-reference ranges read it).

    Fails if a run is cut at a word boundary of the mask (64), if a single release is lost, or if the ends are off by
    one.
    """
    assert ReleaseSet.of([]).ranges() == ()
    assert ReleaseSet.of([7]).ranges() == ((7, 7),)
    assert ReleaseSet.of([1, 2, 3, 5, 60, 61, 62, 63, 64, 65, 115]).ranges() == ((1, 3), (5, 5), (60, 65), (115, 115))
    releases = [r for r in range(48, 116) if r % 7]
    assert [r for a, b in ReleaseSet.of(releases).ranges() for r in range(a, b + 1)] == releases


def test_release_set_and_connection_survive_pickling_as_the_same_objects():
    """Equal release sets and connections are one object, also after pickling."""
    releases = ReleaseSet.of([90, 91, 115])
    connection = Connection.of([("HGNC Symbol", 38, releases), ("EntrezGene", 37, [90])])

    assert ReleaseSet.of({115, 91, 90}) is releases and ReleaseSet.from_mask(releases.mask) is releases
    assert pickle.loads(pickle.dumps(releases)) is releases  # noqa: S301
    assert pickle.loads(pickle.dumps(connection)) is connection  # noqa: S301
    assert connection.as_dict == {"HGNC Symbol": {38: {90, 91, 115}}, "EntrezGene": {37: {90}}}
    assert connection.releases == {90, 91, 115} and connection.databases == {"HGNC Symbol", "EntrezGene"}
    assert sorted(releases) == [90, 91, 115] and 91 in releases and 92 not in releases
    with pytest.raises(IntegrityError, match="non-negative integer"):
        ReleaseSet.of([-1])


def test_no_table_over_all_nodes_is_kept_and_answers_are_the_same(monkeypatch, tmp_path):
    """After ``calculate_caches`` the per-node values are still computed on demand.

    Fails if a table with an entry per node is kept, or the answers change.
    """
    g = build(symbols_world(), monkeypatch, tmp_path, 111)
    before = {n: (g.trios(n), g.active_ranges(n)) for n in g.nodes}
    g.calculate_caches()
    _ = (g.external_database_connection_form, g.available_releases_given_database_assembly)

    for name, value in vars(g).items():
        if isinstance(value, dict) and name != "graph":
            assert len(value) < len(g), f"{name} holds an entry per node"
    assert g.trios("STAT2") == {
        ("UniProtKB Gene Name", 111, 113),
        ("UniProtKB Gene Name", 111, 114),
        ("UniProtKB Gene Name", 111, 115),
        ("VGNC Symbol", 111, 114),
        ("VGNC Symbol", 111, 115),
    }
    assert g.trios("ENSSSCG1.1") == {("assembly_111_ensembl_gene", 111, r) for r in (113, 114, 115)}
    assert before == {n: (g.trios(n), g.active_ranges(n)) for n in before}


def test_built_graph_reads_as_a_networkx_graph(monkeypatch, tmp_path):
    """A built (frozen) graph is read with networkx as it is with the accessors; both show the same shared objects."""
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert g.nodes["ENSSSCG1.1"] == {ids.NODE_TYPE_KEY: "ensembl_gene", "ID": "ENSSSCG1", "Version": "1"}
    assert g.nodes["STAT2"] == {ids.NODE_TYPE_KEY: "external"}
    assert list(g.neighbors("WNT4")) == ["ENSSSCG2.1"]
    data = g.get_edge_data("WNT4", "ENSSSCG2.1")
    connection = {"Old Symbol": {111: {113}}, "VGNC Symbol": {111: {115}}}
    assert data == {0: {"connection": connection, "available_releases": {113, 115}}}
    # the edge data are the objects of the accessors: immutable release sets, one object per distinct value
    assert data[0]["connection"] is g.connection("WNT4", "ENSSSCG2.1").as_dict
    assert data[0]["available_releases"] is g.connection("WNT4", "ENSSSCG2.1").releases
    assert isinstance(data[0]["available_releases"], ReleaseSet) and data[0]["available_releases"].mask == 5 << 113
    assert g.get_edge_data("ENSSSCG1.Void", "ENSSSCG1.1", 0)["new_release"] == 113
    assert g.has_edge("WNT4", "ENSSSCG2.1", 0) and not g.has_edge("ENSSSCG2.1", "WNT4")
    assert "ENSSSCG2.1" in g.rev
    assert set(g.rev.neighbors("ENSSSCG2.1")) == {"ENSSSCG2.Void", "ENSSSCG2.1", "ENSSSCG2", "WNT4", "SLA-1"}
    assert g.rev.get_edge_data("ENSSSCG2.1", "WNT4", 0)["available_releases"] == {113, 115}
    assert g.combined("WNT4") == {"Old Symbol": {111: {113}}, "VGNC Symbol": {111: {115}}}
    assert g.active_ranges("ENSSSCG1.1") == [[113, INF]]
    assert g.active_ranges("WNT4") == [[113, 113], [115, 115]]
    assert g.out_degree["ENSSSCG1"] == 1 and g.number_of_nodes() == len(g) == len(list(g.nodes))
    assert g.get_next_edge_releases("ENSSSCG1.1", reverse=False) == [INF]
    assert g.get_next_edge_releases("ENSSSCG1.1", reverse=True) == [113]
    for removed in ("combined_edges", "combined_edges_genes", "get_active_ranges_of_id", "node_trios",
                    "lower_chars_graph", "node_name_alternatives"):  # fmt: skip
        assert not hasattr(g, removed), removed


def test_compact_ranges_leaves_its_argument_alone():
    """``compact_ranges`` returns new ranges and does not change the list it is given.

    Fails if the list given is changed in place.
    """
    ranges = [[1, 2], [3, 4], [8, 9]]

    assert TheGraph.compact_ranges(ranges) == [[1, 4], [8, 9]]
    assert ranges == [[1, 2], [3, 4], [8, 9]]


# ---------------------------------------------------------------------------------------------------------- the file


def test_graph_file_is_self_describing_and_loads_without_network(monkeypatch, tmp_path):
    """The file carries its record and is read back identically with no manager and no connection."""
    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    built = maker.get_graph(forms=["gene"])
    path = maker.create_file_name(forms=["gene"])
    assert os.path.basename(path) == "graph_sus_scrofa_assembly111_min113_max115_formsgene.npz"

    def no_network(*args, **kwargs):
        raise AssertionError("loading a graph must not open a connection")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(DatabaseManager, "__init__", no_network)
    loaded = TheGraph.load(path)
    by_request = GraphMaker.load_graph(str(tmp_path), "sus_scrofa", 115, first_release=113, forms=["gene"])
    assert by_request.record == loaded.record and by_request.primary_assembly == 111
    os.link(path, files.graph_file_path(str(tmp_path), "sus_scrofa", 111, 56, 115, forms=["gene"]))
    with pytest.raises(GraphMismatchError, match="first_release: file has 113, asked for 56"):
        GraphMaker.load_graph(str(tmp_path), "sus_scrofa", 115, forms=["gene"])
    with pytest.raises(GraphFileError, match="No graph file"):
        GraphMaker.load_graph(str(tmp_path), "sus_scrofa", 114, first_release=113, forms=["gene"])

    record = loaded.record
    assert (record.organism, record.primary_assembly, record.first_release, record.window_end) == (
        "sus_scrofa",
        111,
        113,
        115,
    )
    assert record.snapshot_release == 115 and record.forms == ("gene",) and record.package_version
    assert record.releases_per_assembly == {111: (113, 114, 115)} and record.serving_assembly == {
        113: 111,
        114: 111,
        115: 111,
    }
    assert record.externals_settings == {113: 113, 114: 114, 115: 115}
    assert set(record.identity()) == set(idtrack.graph.record.IDENTITY_FIELDS)
    assert record.content_digest and record.tables and record.history and record.build_date
    assert frozen(loaded) and list(loaded.nodes) == list(built.nodes)
    for node in built.nodes:
        assert loaded.xref_edges(node) == built.xref_edges(node)
        assert repr(loaded.history_edges(node)) == repr(built.history_edges(node))
        assert loaded.nodes[node] == built.nodes[node]
    assert loaded.releases == (113, 114, 115)
    assert loaded.hyperconnective_nodes == built.hyperconnective_nodes == {}
    assert loaded.shared_external_ids == built.shared_external_ids == {}
    assert loaded.available_external_databases == built.available_external_databases
    assert loaded.external_database_connection_form == dict.fromkeys(
        ["Old Symbol", "Synonym", "UniProtKB Gene Name", "VGNC Symbol"], "gene"
    )
    assert loaded.resolve_name("sla_1") == ("SLA-1", "separator")
    assert loaded.spelling("STAT2", "UniProtKB Gene Name") == "stat2"


def test_graph_file_name_carries_the_primary_assembly(monkeypatch, tmp_path):
    """The file name carries the primary assembly, which is the organism's default at the snapshot.

    Fails if the name omits the assembly, or the file is listed under another one.
    """
    grch37 = lifetimes({"ENSG1": [(100, 101, 1)]})
    grch38 = lifetimes({"ENSG1": [(100, 100, 1), (101, 101, 2)]})
    world = World("homo_sapiens", {37: grch37, 38: grch38})
    world.install(monkeypatch)
    maker38 = GraphMaker(world.manager(tmp_path, 38))

    g38 = maker38.get_graph(forms=["gene"])
    assert g38.primary_assembly == 38 and "ENSG1.2" in g38
    assert maker38.get_graph(forms=["gene"]).record == g38.record  # loaded from its file
    found = files.list_graph_files(str(tmp_path), "homo_sapiens")
    assert [(f["assembly"], f["first_release"], f["snapshot_release"], f["forms"]) for f in found] == [
        (38, 100, 101, ["gene"]),
    ]


def test_graph_built_for_another_selection_of_external_databases_is_refused(monkeypatch, tmp_path):
    """A changed externals YAML makes the stored graph another graph.

    Fails if a graph built for another selection of external databases is loaded.
    """
    import yaml

    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    maker.get_graph(forms=["gene"])

    selection = {
        "sus_scrofa": {
            "gene": {
                "VGNC Symbol": {
                    "Assembly": {"111": {"Ensembl release": "113,114,115", "Include": True}},
                }
            }
        }
    }
    with open(os.path.join(str(tmp_path), "sus_scrofa_externals_modified.yml"), "w") as handle:
        yaml.safe_dump(selection, handle)
    with pytest.raises(GraphMismatchError, match="externals_fingerprint"):
        GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"])
    rebuilt = GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"], create_even_if_exist=True)
    assert rebuilt.available_external_databases == {"VGNC Symbol"} or frozen(rebuilt)
    assert frozen(GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"]))  # the file was replaced


def pig_selection(repository, entries):
    """Write an externals YAML for pig genes: ``{database: {assembly: (releases, include)}}``."""
    import yaml

    selection = {
        "sus_scrofa": {
            "gene": {
                database: {
                    "Assembly": {
                        str(assembly): {"Ensembl release": ",".join(map(str, releases)), "Include": include}
                        for assembly, (releases, include) in per_assembly.items()
                    },
                }
                for database, per_assembly in entries.items()
            }
        }
    }
    os.makedirs(repository, exist_ok=True)
    with open(os.path.join(str(repository), "sus_scrofa_externals_modified.yml"), "w") as handle:
        yaml.safe_dump(selection, handle)


def test_selection_entries_that_never_produce_an_edge_are_not_part_of_the_identity(monkeypatch, tmp_path):
    """Two YAML files that differ only in entries without effect select the same graph.

    Fails if an entry without effect changes the graph's identity (the stored graph would be refused).
    """
    tidy = {
        "VGNC Symbol": {111: ([113, 114, 115], True)},
        "UniProtKB Gene Name": {111: ([113, 114, 115], True)},
    }
    untidy = {
        # Sscrofa11.1 at a release it does not have (it begins at 90), and at one outside the window
        "VGNC Symbol": {111: ([80, 113, 114, 115, 116], True), 9: ([113, 114], True)},
        # Sscrofa10.2 at releases of Sscrofa11.1 (the 71 entries that the shipped pig YAML once had)
        "UniProtKB Gene Name": {111: ([113, 114, 115], True), 102: ([113, 114, 115], True)},
        "Old Symbol": {111: ([113, 114, 115], False)},  # not included
    }
    world = symbols_world()
    world.install(monkeypatch)
    first = organisms.first_release("sus_scrofa")  # the window begins before the releases that Sscrofa11.1 has

    def graph(folder):
        return GraphMaker(world.manager(tmp_path / folder, 111, first=first)).get_graph(forms=["gene"])

    pig_selection(tmp_path / "a", tidy)
    pig_selection(tmp_path / "b", untidy)
    one, two = graph("a"), graph("b")
    assert one.record.externals_fingerprint == two.record.externals_fingerprint
    assert one.record.content_digest == two.record.content_digest

    # each file is the graph of the other selection too
    pig_selection(tmp_path / "a", untidy)
    pig_selection(tmp_path / "b", tidy)
    assert list(graph("a").nodes) == list(one.nodes) and list(graph("b").nodes) == list(two.nodes)
    loaded = GraphMaker.load_graph(str(tmp_path / "a"), "sus_scrofa", 115, forms=["gene"])
    assert loaded.record.build_date == one.record.build_date


def test_the_class_of_an_entry_is_part_of_the_selection_fingerprint():
    """Two selections that differ only in the class of one database are two selections; no class is ``identifier``."""
    from idtrack.graph import files

    def selection(**classes):
        entry = {"Assembly": {"111": {"Ensembl release": "113,114,115", "Include": True}}}
        return {
            "sus_scrofa": {
                "gene": {"HGNC": {**entry, **classes}, "VGNC Symbol": dict(entry)},
            }
        }

    def fingerprint(content):
        return files.selection_fingerprint(content, "sus_scrofa", ["gene"], 113, 115)

    plain = fingerprint(selection())
    assert fingerprint(selection(Class="identifier")) == plain
    assert fingerprint(selection(Class="records")) != plain


@pytest.mark.parametrize(
    "changed",
    [
        {"VGNC Symbol": {111: ([114, 115], True)}},  # one release less, of the assembly and of the window
        {"VGNC Symbol": {111: ([113, 114, 115], True), 102: ([88, 89], True)}},  # an assembly at releases it has
        {"VGNC Symbol": {111: ([113, 114, 115], True)}, "Old Symbol": {111: ([113], True)}},  # one more database
    ],
)
def test_selection_difference_that_takes_effect_is_refused(monkeypatch, tmp_path, changed):
    """A release, an assembly or a database that the selection gains or loses is another graph.

    Fails if the stored graph is loaded after such a change.
    """
    world = symbols_world()
    world.install(monkeypatch)
    first = organisms.first_release("sus_scrofa")
    pig_selection(tmp_path, {"VGNC Symbol": {111: ([113, 114, 115], True)}})
    GraphMaker(world.manager(tmp_path, 111, first=first)).get_graph(forms=["gene"])

    pig_selection(tmp_path, changed)
    with pytest.raises(GraphMismatchError, match="externals_fingerprint"):
        GraphMaker(world.manager(tmp_path, 111, first=first)).get_graph(forms=["gene"])
    with pytest.raises(GraphMismatchError, match="externals_fingerprint"):
        GraphMaker.load_graph(str(tmp_path), "sus_scrofa", 115, forms=["gene"])


def test_graph_built_under_another_organism_table_is_refused(monkeypatch, tmp_path):
    """A graph built when an assembly had other releases is not loaded as the current one.

    Fails if the organism table is not part of the graph's identity.
    """
    world = handoff_world()
    world.install(monkeypatch)
    GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"])

    table = {k: dict(v) for k, v in organisms.ORGANISM_TABLE["sus_scrofa"].items()}
    table[102]["ReleaseRange"] = [67, 99]
    monkeypatch.setitem(organisms.ORGANISM_TABLE, "sus_scrofa", table)
    with pytest.raises(GraphMismatchError, match="organism_table_fingerprint"):
        GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"])


def test_rebuilding_replaces_the_file(monkeypatch, tmp_path):
    """``create_even_if_exist`` leaves the new graph on disk, not the old one.

    Fails if the old graph stays on disk after the rebuild.
    """
    world = symbols_world()
    world.install(monkeypatch)
    first = GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"])
    assert "NEW" not in first

    world.externals[115].append(("ENSSSCG3.1", "NEW", "VGNC Symbol", 111))
    assert "NEW" not in GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"])  # the stored graph
    assert "NEW" in GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"], create_even_if_exist=True)
    assert "NEW" in GraphMaker(world.manager(tmp_path, 111)).get_graph(forms=["gene"])


def test_interrupted_write_leaves_the_previous_file(monkeypatch, tmp_path):
    """A graph is written to a temporary file and renamed: no partial file under the final name.

    Fails if the graph is written in place under its final name, or the temporary file is left behind.
    """
    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    graph = maker.get_graph(forms=["gene"])
    path = maker.create_file_name(forms=["gene"])
    with open(path, "rb") as handle:
        before = handle.read()

    def dies(target, arrays):
        with open(target, "wb") as handle:
            handle.write(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(graph_module, "_write_arrays", dies)
    with pytest.raises(KeyboardInterrupt):
        graph.save(path)
    with open(path, "rb") as handle:
        assert handle.read() == before
    assert sorted(os.listdir(tmp_path)) == sorted(n for n in os.listdir(tmp_path) if not n.endswith(".tmp"))

    fresh = os.path.join(str(tmp_path), "fresh.npz")
    with pytest.raises(KeyboardInterrupt):
        graph.save(fresh)
    assert not os.path.exists(fresh)


def test_file_deflates_the_arrays_that_shrink_and_reads_them_in_threads(monkeypatch, tmp_path):
    """Members that deflating makes a tenth smaller are deflated, arrays of hashes are stored.

    np.load reads the file, and the threaded reader gives the same arrays with one thread and with several.
    """
    import zipfile

    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    maker.get_graph(forms=["gene"])
    path = maker.create_file_name(forms=["gene"])
    rng = np.random.default_rng(0)
    arrays = {"hashes": rng.integers(0, 2**63, 4096, dtype=np.int64), "runs": np.repeat(np.arange(64), 64)}
    target = os.path.join(str(tmp_path), "two.npz")
    graph_module._write_arrays(target, arrays)
    with zipfile.ZipFile(target) as archive:
        methods = {info.filename: info.compress_type for info in archive.infolist()}
    assert methods == {"hashes.npy": zipfile.ZIP_STORED, "runs.npy": zipfile.ZIP_DEFLATED}
    with np.load(target) as loaded:
        assert all(np.array_equal(loaded[name], arrays[name]) for name in arrays)
    with np.load(path) as loaded:
        expected = {name: loaded[name] for name in loaded.files}
    for threads in (1, 4):
        monkeypatch.setattr(graph_module, "_READ_THREADS", threads)
        got = graph_module._read_arrays(path)
        assert sorted(got) == sorted(expected)
        for name, array in got.items():
            assert (array.dtype, array.shape, array.tobytes()) == (
                expected[name].dtype,
                expected[name].shape,
                expected[name].tobytes(),
            ), name


def test_file_is_the_same_before_and_after_using_the_graph(monkeypatch, tmp_path):
    """Nothing computed on demand ends up in the file, and two writes of one graph are byte-identical."""
    world = symbols_world()
    world.install(monkeypatch)
    graph = GraphMaker(world.manager(tmp_path, 111)).construct_graph(forms=["gene"])
    first, second = os.path.join(str(tmp_path), "a.npz"), os.path.join(str(tmp_path), "b.npz")

    graph.save(first)
    graph.calculate_caches()
    _ = (graph.external_database_connection_form, graph.available_releases_given_database_assembly)
    for node in graph.nodes:
        _ = (graph.xref_edges(node), graph.history_edges(node), graph.nodes[node], list(graph.neighbors(node)))
    graph.save(second)
    with open(first, "rb") as a, open(second, "rb") as b:
        assert a.read() == b.read()


def test_two_builds_of_the_same_tables_have_the_same_content(monkeypatch, tmp_path):
    """The build is deterministic: same tables, same content digest, nodes in sorted order."""
    world = symbols_world()
    one = build(world, monkeypatch, tmp_path / "a", 111)
    two = build(world, monkeypatch, tmp_path / "b", 111)

    assert one.record.content_digest == two.record.content_digest
    assert list(one.nodes) == sorted(one.nodes) == list(two.nodes)


def test_manifest_records_the_tables_the_graph_was_built_from(monkeypatch, tmp_path):
    """The manifest holds one fingerprint per assembly over the stored tables; other tables, another fingerprint."""
    import hashlib

    one = build(handoff_world(), monkeypatch, tmp_path / "a", 111)
    again = build(handoff_world(), monkeypatch, tmp_path / "b", 111)
    world = handoff_world()
    world.assemblies[102][88]["ENSSSCG9"] = 1  # one more gene on the earlier assembly
    other = build(world, monkeypatch, tmp_path / "c", 111)

    recorded = one.record.source_tables
    assert sorted(recorded) == ["102", "111"]
    for assembly in (102, 111):
        digests = (
            world.manager(tmp_path / "a", 111).change_assembly(assembly, last_possible_release=True).table_digests()
        )
        assert digests, "the build stores its tables"
        folded = hashlib.sha256()
        for name in sorted(digests):
            folded.update(f"{name}\t{digests[name]}\n".encode())
        assert recorded[str(assembly)] == {"tables": len(digests), "fingerprint": folded.hexdigest()}
    assert again.record.source_tables == recorded
    assert other.record.source_tables["102"]["fingerprint"] != recorded["102"]["fingerprint"]
    assert other.record.source_tables["111"] == recorded["111"]


def test_external_table_naming_an_assembly_of_another_organism_stops_the_build(monkeypatch, tmp_path):
    """Assembly keys are checked against the organism of the graph, not against every organism's keys."""
    world = symbols_world()
    world.externals[115].append(("ENSSSCG3.1", "TP53", "HGNC Symbol", 38))  # 38 is a key of human and mouse only
    with pytest.raises(BuildError, match=r"Unknown assembly 38 in the external table of release 115.*\[9, 102, 111\]"):
        build(world, monkeypatch, tmp_path, 111)


def test_unreadable_graph_file_names_the_file_and_the_way_out(tmp_path):
    """A broken or missing file is reported with its path and how to rebuild.

    Fails if the error names neither the file nor the way to build it again.
    """
    path = tmp_path / "graph_broken.npz"
    path.write_bytes(b"not a graph")

    with pytest.raises(GraphFileError, match=r"graph_broken\.npz.*To build the graph again"):
        TheGraph.load(str(path))
    with pytest.raises(GraphFileError, match="absent.npz"):
        TheGraph.load(str(tmp_path / "absent.npz"))


def test_graph_file_with_a_missing_part_is_refused_with_the_way_out(monkeypatch, tmp_path):
    """A file that lacks a part of the format is an explicit error, not a ``KeyError`` from inside the loader."""
    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    maker.get_graph(forms=["gene"])
    path = maker.create_file_name(forms=["gene"])
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files if name != "in_order"}
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)

    with pytest.raises(GraphFileError, match="does not hold what a graph file.*To build the graph again"):
        TheGraph.load(path)


def test_graph_of_another_format_version_is_refused(monkeypatch, tmp_path):
    """A file of another graph format version is never loaded."""
    import idtrack.graph.graph as module

    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111))
    maker.get_graph(forms=["gene"])

    monkeypatch.setattr(module, "GRAPH_FORMAT_VERSION", module.GRAPH_FORMAT_VERSION + 1)
    with pytest.raises(GraphMismatchError, match="format version .*; this version of IDTrack reads version"):
        TheGraph.load(maker.create_file_name(forms=["gene"]))


def test_mismatch_message_names_a_way_out_that_exists(monkeypatch, tmp_path):
    """Every refusal of a graph file says what a user can do, in terms of calls and arguments that exist."""
    import inspect
    import re

    import idtrack
    import idtrack.graph.graph as module
    from idtrack import API

    world = symbols_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 111, first=organisms.first_release("sus_scrofa")))
    maker.get_graph()
    path = str(tmp_path / "graph_sus_scrofa_assembly111_min56_max115.npz")
    assert os.path.isfile(path)

    messages = []
    # the four ways a file can be refused: not a graph file, another graph than asked for, a part missing, another format
    broken = tmp_path / "graph_broken.npz"
    broken.write_bytes(b"not a graph")
    with pytest.raises(GraphFileError) as caught:
        TheGraph.load(str(broken))
    messages.append(str(caught.value))
    with pytest.raises(GraphMismatchError) as caught:
        TheGraph.load(path, expect={"organism": "homo_sapiens"})
    messages.append(str(caught.value))
    partial = str(tmp_path / "graph_partial.npz")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files if name != "in_order"}
    with open(partial, "wb") as handle:
        np.savez(handle, **arrays)
    with pytest.raises(GraphFileError) as caught:
        TheGraph.load(partial)
    messages.append(str(caught.value))
    with monkeypatch.context() as patched:
        patched.setattr(module, "GRAPH_FORMAT_VERSION", module.GRAPH_FORMAT_VERSION + 1)
        with pytest.raises(GraphMismatchError) as caught:
            TheGraph.load(path)
        messages.append(str(caught.value))

    for message in messages:
        # every call the message names exists, with every argument it names
        named = re.findall(r"`(API|GraphMaker)\.(\w+)\((?:\.\.\., )?(\w+)=[^)]*\)`", message)
        assert {(owner, method) for owner, method, _ in named} == {("API", "build"), ("GraphMaker", "get_graph")}
        for owner, method, argument in named:
            call = getattr(getattr(idtrack, owner), method)
            assert argument in inspect.signature(call).parameters, (owner, method, argument)
        # and no argument is offered that the API's call does not have
        assert "create_even_if_exist" not in inspect.signature(API.build).parameters

    # the way out through the API works as the message says: with the file moved away the graph is built again
    os.replace(path, path + ".aside")
    os.link(path + ".aside", str(tmp_path / "graph_sus_scrofa_assembly111_min56_max114.npz"))
    with pytest.raises(GraphMismatchError, match="window_end.*rebuild=True"):
        API.build("sus_scrofa", 114, str(tmp_path))  # the file of another graph under this graph's name
    api = API.build("sus_scrofa", 114, str(tmp_path), rebuild=True)
    assert api.graph.snapshot_release == 114 and api.releases() == [113, 114]
    assert API.load(str(tmp_path / "graph_sus_scrofa_assembly111_min56_max114.npz")).releases() == [113, 114]
    # and through the builder: `create_even_if_exist=True` replaces a file that is not the graph asked for
    os.link(path + ".aside", path)
    os.remove(tmp_path / "graph_sus_scrofa_assembly111_min56_max114.npz")
    os.link(path, str(tmp_path / "graph_sus_scrofa_assembly111_min56_max114.npz"))
    older = GraphMaker(world.manager(tmp_path, 111, first=organisms.first_release("sus_scrofa"), last=114))
    with pytest.raises(GraphMismatchError):
        older.get_graph()
    assert older.get_graph(create_even_if_exist=True).snapshot_release == 114


def test_session_details_record_the_sessions_and_build_with_two_sessions_of_one_release(monkeypatch, tmp_path):
    """Two sessions that name the same new release (human 113 to 114 and 114 to "114") do not stop the build."""
    genes = lifetimes({"G1": [(100, 100, 1)], "G2": [(101, 102, 1)], "G3": [(100, 101, 1)], "G4": [(102, 102, 1)]})
    world = World(
        "homo_sapiens",
        {38: genes},
        events=[(424, "G1", 1, "G2", 1, 0.9), (425, "G3", 1, "G4", 1, 0.9)],
        sessions=[(424, 100, 101), (425, 101, 101)],
    )
    g = build(world, monkeypatch, tmp_path, 38, session_details=True)

    sessions = {s["mapping_session_id"]: s for s in g.record.history["sessions"]}
    assert sessions[424]["used"] == [100, 101] and sessions[425]["used"] == [101, 102]
    assert sessions[425]["recorded"] == [101, 101] and sessions[425]["old_db_name"] == "homo_sapiens_core_101"
    assert g.active_ranges("G4.1") == [[102, INF]]
    assert (g.organism, g.snapshot_release, g.record.forms) == ("homo_sapiens", 102, ("gene",))


def test_frozen_graph_is_a_networkx_graph_that_cannot_be_changed(monkeypatch, tmp_path):
    """A built graph reads like a networkx graph, refuses every change, and survives pickling."""
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert isinstance(g, nx.MultiDiGraph) and frozen(g)
    for change in (
        lambda: g.add_node("X"),
        lambda: g.add_edge("STAT2", "ENSSSCG2.1"),
        lambda: g.remove_node("STAT2"),
        lambda: g.remove_edge("STAT2", "ENSSSCG1.1"),
        lambda: g.clear(),
    ):
        with pytest.raises(nx.NetworkXError, match="frozen"):
            change()
    copy = pickle.loads(pickle.dumps(g))  # noqa: S301
    assert frozen(copy) and copy.xref_edges("STAT2") == g.xref_edges("STAT2")


def test_versions_of_a_stable_id_are_found_without_a_base_node(monkeypatch, tmp_path):
    """Transcripts and translations have no base node; their versions are found by name."""
    g = build(symbols_world(), monkeypatch, tmp_path, 111)

    assert g.versions_of("ENSSSCG1") == ("ENSSSCG1.1",)
    assert g.versions_of("ENSSSCG") == ()
    assert g.versions_of("NOPE") == ()

    by_hand = TheGraph(assembly=38, confident_for_release=[100])
    for name in ("ENST2.10", "ENST2.9", "ENST20.1", "ENST2.Void"):
        by_hand.add_node(name, **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["transcript"]})
    assert by_hand.versions_of("ENST2") == ("ENST2.9", "ENST2.10")


def _three_forms_world(with_grch37_only_names: bool) -> World:
    """GRCh37 and GRCh38 beside each other at releases 100 and 101; GRCh37 has a gene (ENSG7) that GRCh38 never had."""
    grch37 = lifetimes({"ENSG1": [(100, 101, 1)], "ENSG7": [(100, 101, 1)]})
    grch38 = lifetimes({"ENSG1": [(100, 100, 1), (101, 101, 2)]})
    externals: dict[int, list[tuple]] = {
        100: [
            ("ENSG1.1", "SYM", "HGNC Symbol", 38),
            ("ENSG1.1", "SYM", "HGNC Symbol", 37),
            ("ENST1.1", "NM_1", "RefSeq_mRNA", 38, "transcript"),
            ("ENSP1.1", "P1", "Uniprot/SWISSPROT", 38, "translation"),
        ],
        101: [
            ("ENSG1.2", "SYM", "HGNC Symbol", 38),
            ("ENSG1.1", "SYM", "HGNC Symbol", 37),
            ("ENST1.1", "NM_1", "RefSeq_mRNA", 38, "transcript"),
        ],
    }
    if with_grch37_only_names:
        for release in (100, 101):
            externals[release].append(("ENSG7.1", "OLD", "HGNC Symbol", 37))
    return World("homo_sapiens", {37: grch37, 38: grch38}, externals=externals)


def test_three_forms_beside_a_parallel_assembly(monkeypatch, tmp_path):
    """The whole build with transcripts and translations; a gene that only GRCh37 has is not a node."""
    world = _three_forms_world(with_grch37_only_names=False)
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 38)).construct_graph()

    assert g.available_forms == ["gene", "transcript", "translation"]
    assert g.node_type("ENST1.1") == "ensembl_transcript" and g.node_type("ENSP1.1") == "ensembl_translation"
    assert g.history_edges("ENST1.1") == () and "ENST1.Void" not in g  # only genes carry a history
    assert g.connection("ENST1.1", "ENSG1.1").as_dict == {"ensembl_transcript": {38: {100}}}
    assert g.connection("ENST1.1", "ENSG1.2").as_dict == {"ensembl_transcript": {38: {101}}}
    assert g.connection("ENSP1.1", "ENST1.1").as_dict == {"ensembl_translation": {38: {100, 101}}}
    assert g.trios("ENST1.1") == {
        ("assembly_38_ensembl_transcript", 38, 100),
        ("assembly_38_ensembl_transcript", 38, 101),
    }
    assert g.versions_of("ENST1") == ("ENST1.1",)
    assert "ENSG7.1" not in g and "ENSG7" not in g
    assert set(g.record.counts) >= {"nodes", "history_edges", "cross_reference_edges"}
    assert {g.node_type(node) for node in g.nodes} == {
        "base_ensembl_gene",
        "ensembl_gene",
        "ensembl_transcript",
        "ensembl_translation",
        "external",
    }

    # the gene of both assemblies: one backbone node, referred to on both
    assert g.connection("ENSG1", "ENSG1.1").as_dict == {"base_ensembl_gene": {37: {100, 101}, 38: {100}}}
    assert g.active_ranges("ENSG1.1") == [[100, 100]]
    assert g.get_active_ranges_of_id_ensembl_all_inclusive("ENSG1.1") == [[100, 101]]
    assert g.serving_assembly == {100: 38, 101: 38} and g.assembly_releases == {37: (100, 101), 38: (100, 101)}
    assert g.available_external_databases == {"HGNC Symbol", "RefSeq_mRNA", "Uniprot/SWISSPROT"}
    assert g.external_database_connection_form == {
        "HGNC Symbol": "gene",
        "RefSeq_mRNA": "transcript",
        "Uniprot/SWISSPROT": "translation",
    }
    assert g.genes_linked_at_once("NM_1") == 1 and g.genes_linked_at_once("SYM") == 1
    g.calculate_caches()
    _ = (g.external_database_connection_form, g.available_releases_given_database_assembly)
    table = g.available_releases_given_database_assembly
    assert table[("HGNC Symbol", 37)] == {100, 101} and table[("assembly_37_ensembl_gene", 37)] == {100, 101}
    assert table[("ensembl_gene", 38)] == table[("assembly_38_ensembl_gene", 38)] == {100, 101}


def test_the_form_of_a_database_is_that_of_its_own_links(monkeypatch, tmp_path):
    """An identifier two databases hold, one on genes and one on transcripts: each database keeps its own form."""
    world = _three_forms_world(with_grch37_only_names=False)
    for release in (100, 101):
        world.externals[release].append(("ENST1.1", "SYM", "Clone_based_ensembl_transcript", 38, "transcript"))
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 38)).construct_graph()

    # SYM is linked to two genes by HGNC Symbol and to one transcript by the other database
    assert g.external_database_connection_form["HGNC Symbol"] == "gene"
    assert g.external_database_connection_form["Clone_based_ensembl_transcript"] == "transcript"


def test_build_refuses_an_external_id_of_a_gene_that_only_another_assembly_has(monkeypatch, tmp_path):
    """No node of one assembly only; a cross reference to such a gene stops the build and names it.

    A graph on the primary assembly holds the ids of the assembly that serves each release. Fails if the build adds
    ``ENSG7.1`` as a node of type ``assembly_37_ensembl_gene`` (and its transcripts) and goes on.
    """
    world = _three_forms_world(with_grch37_only_names=True)
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    with pytest.raises(BuildError, match="'ENSG7.1' on assembly 37"):
        GraphMaker(world.manager(tmp_path, 38)).construct_graph()


def test_graph_maker_refuses_a_manager_of_another_assembly(monkeypatch, tmp_path):
    """Graphs are built on the organism's default primary assembly of the snapshot only.

    Fails if a manager of another assembly is accepted.
    """
    world = _three_forms_world(with_grch37_only_names=False)
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    with pytest.raises(InvalidArgumentError, match="default primary assembly"):
        GraphMaker(world.manager(tmp_path, 37))


# ------------------------------------------------------------------------------ genes outside the reference sequence


def patches_world(externals=None):
    """A human-like organism: GRCh37 serves releases 74 and 75 and stays beside GRCh38, which serves 76 and 77.

    ``ENSG1`` is a gene of the reference sequence of both assemblies. ``ENSG2`` is a gene on a patch of GRCh38 and
    ``LRG_1`` an LRG record there. ``ENSG3`` lay on a haplotype of GRCh37 and lies on a chromosome of GRCh38.
    ``ENSG5`` is a gene on a patch of GRCh37 that GRCh38 does not have.
    """
    grch37 = lifetimes({"ENSG1": [(74, 77, 1)], "ENSG3": [(74, 77, 1)], "ENSG5": [(74, 77, 1)]})
    grch38 = lifetimes({"ENSG1": [(76, 77, 1)], "ENSG2": [(76, 77, 1)], "ENSG3": [(76, 77, 1)], "LRG_1": [(76, 77, 1)]})
    beside = {
        37: {release: ["ENSG3", "ENSG5"] for release in (74, 75, 76, 77)},
        38: {release: ["ENSG2", "LRG_1"] for release in (76, 77)},
    }
    return World("homo_sapiens", {37: grch37, 38: grch38}, externals=externals, non_reference=beside)


def test_every_gene_version_has_its_place_on_the_assembly_that_serves_each_release(monkeypatch, tmp_path):
    """The graph keeps the place of every gene version (assembly, region, start, end, strand, kind).

    ``ENSG3.1`` lay on a GRCh37 haplotype at 74 and 75 and lies on chromosome 1 of GRCh38 at 76 and 77: two places.
    The places survive the file, are part of the content digest, and a node that is not a gene has none. Fails if a
    gene version keeps one place only, or the places are lost in the file or left out of the digest.
    """
    from idtrack.graph import Place

    g = build(patches_world(), monkeypatch, tmp_path, 38)
    on37 = Place(37, "CHR_PATCH_1", 2001, 2500, 1, ReleaseSet.of([74, 75]), "chromosome")
    on38 = Place(38, "1", 3001, 3500, 1, ReleaseSet.of([76, 77]), "chromosome")
    assert g.places("ENSG3.1") == (on37, on38)
    assert g.places("ENSG5.1") == (Place(37, "CHR_PATCH_1", 3001, 3500, 1, ReleaseSet.of([74, 75]), "chromosome"),)
    assert g.places("ENSG3") == () and g.places("ENSG3.Void") == ()
    with pytest.raises(UnknownIdentifierError):
        g.places("ENSG9.1")
    assert g.record.counts["places"] == sum(len(g.places(node)) for node in g.nodes)

    path = os.path.join(str(tmp_path), "places.npz")
    g.save(path)
    loaded = TheGraph.load(path)
    assert all(loaded.places(node) == g.places(node) for node in g.nodes)

    moved = patches_world()
    moved.assemblies[38][77]["ENSG3"] = 1  # the same version; its table row stays, the place is computed from it
    other = build(moved, monkeypatch, tmp_path / "moved", 38)
    assert other.record.content_digest == g.record.content_digest
    real_table = World.table

    def shifted(self, manager, table_key):
        table = real_table(self, manager, table_key)
        if table_key == "gene" and int(manager.release) == 77:
            table["seq_region_end"] = table["seq_region_end"] + 1
        return table

    monkeypatch.setattr(World, "table", shifted)
    shifted_graph = build(patches_world(), monkeypatch, tmp_path / "shifted", 38)
    assert shifted_graph.places("ENSG3.1")[-1] == Place(38, "1", 3001, 3501, 1, ReleaseSet.of([77]), "chromosome")
    assert shifted_graph.record.content_digest != g.record.content_digest


def test_genes_outside_the_reference_sequence_are_marked_for_the_assembly_that_serves_the_release(
    monkeypatch, tmp_path
):
    """A gene on a patch, a haplotype or an LRG record carries the releases at which it lies there."""
    world = patches_world(externals={77: [("ENSG2.1", "SYM", "HGNC Symbol", 38)]})
    g = build(world, monkeypatch, tmp_path, 38)

    assert g.serving_assembly == {74: 37, 75: 37, 76: 38, 77: 38}
    assert g.non_reference_releases("ENSG2.1") == {76, 77} and g.non_reference_releases("LRG_1.1") == {76, 77}
    assert isinstance(g.non_reference_releases("ENSG2.1"), ReleaseSet)
    assert g.non_reference_releases("ENSG3.1") == {74, 75}  # a haplotype of GRCh37, a chromosome of GRCh38
    # GRCh37 keeps ENSG5 on its patch at 76 and 77, but GRCh38 serves those releases
    assert g.active_ranges("ENSG5.1") == [[74, 75]] and g.non_reference_releases("ENSG5.1") == {74, 75}
    assert g.non_reference_releases("ENSG1.1") == set()
    assert g.is_non_reference("ENSG3.1", 75) and not g.is_non_reference("ENSG3.1", 76)
    assert not g.is_non_reference("ENSG1.1", 77) and not g.is_non_reference("ENSG2.1", 200)
    for other in ("ENSG2", "ENSG2.Void", "ENSG5.Retired", "SYM"):  # only genes with a version are marked
        assert g.non_reference_releases(other) == set(), other
    with pytest.raises(UnknownIdentifierError):  # a node the graph does not hold is the caller's error
        g.non_reference_releases("ENSG9.1")
    assert g.record.counts["non_reference_genes"] == 4
    assert g.record.tables["generegion"] == {"tables": 4, "rows": 3 + 3 + 4 + 4}

    # the mark is part of what a graph holds: the same world without it is another graph
    plain = patches_world(externals=world.externals)
    plain.non_reference = {}
    unmarked = build(plain, monkeypatch, tmp_path / "plain", 38)
    assert unmarked.record.counts["non_reference_genes"] == 0
    assert unmarked.non_reference_releases("ENSG2.1") == set()
    assert unmarked.record.content_digest != g.record.content_digest
    assert list(unmarked.nodes) == list(g.nodes)


def test_marks_of_genes_outside_the_reference_sequence_are_stored_with_the_graph(monkeypatch, tmp_path):
    """The graph file holds the marks; a file without them is not a graph file of this format."""
    world = patches_world()
    world.install(monkeypatch)
    maker = GraphMaker(world.manager(tmp_path, 38))
    built = maker.get_graph(forms=["gene"])
    path = maker.create_file_name(forms=["gene"])

    loaded = TheGraph.load(path)
    marks = {node: loaded.non_reference_releases(node) for node in loaded.nodes if loaded.non_reference_releases(node)}
    assert marks == {"ENSG2.1": {76, 77}, "ENSG3.1": {74, 75}, "ENSG5.1": {74, 75}, "LRG_1.1": {76, 77}}
    assert all(loaded.non_reference_releases(node) is built.non_reference_releases(node) for node in built.nodes)
    copy = pickle.loads(pickle.dumps(loaded))  # noqa: S301
    assert copy.non_reference_releases("ENSG3.1") == {74, 75}

    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files if name != "nonref_mask"}
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)
    with pytest.raises(GraphFileError, match="does not hold what a graph file.*To build the graph again"):
        TheGraph.load(path)


def test_graph_made_in_memory_has_no_gene_outside_the_reference_sequence():
    """The mark comes from Ensembl's tables through the builder; a graph made by hand has none."""
    g = TheGraph(assembly=38, organism="homo_sapiens", confident_for_release=[100, 101])
    g.add_node("ENSG1.1", **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["gene"]})
    g.add_node("ENSG1.Void", **{ids.NODE_TYPE_KEY: ids.ENSEMBL_TYPE["gene"]})
    g.add_edge("ENSG1.Void", "ENSG1.1", 0, weight=float("nan"), old_release=100, new_release=100)
    g.add_edge("ENSG1.1", "ENSG1.1", 0, weight=1.0, old_release=100, new_release=INF)

    assert g.non_reference_releases("ENSG1.1") == set() and not g.is_non_reference("ENSG1.1", 100)


# ---------------------------------------------------------------- the engine on a graph of the real builder


def test_final_conversion_returns_the_spelling_of_the_asked_database(monkeypatch, tmp_path):
    """One node per identifier; a conversion returns it as the database asked for writes it.

    Fails if a conversion returns the node's name instead of the spelling of the database asked for.
    """
    track = Track(build(symbols_world(), monkeypatch, tmp_path, 111))

    def targets(result):
        return [c.target for c in result.candidates]

    assert targets(track.convert("ENSSSCG1.1", to_database="VGNC Symbol")) == ["STAT2"]
    assert targets(track.convert("ENSSSCG1.1", to_database="UniProtKB Gene Name")) == ["stat2"]
    assert track.gene_to_database("ENSSSCG1.1", "UniProtKB Gene Name") == (["stat2"], 0)
    assert track.gene_to_database("ENSSSCG1.1", "VGNC Symbol", 114) == (["STAT2"], 0)
    # either spelling is the same query, and it is preferred as the target whichever way it was written
    assert (
        genes_of(track.convert("stat2"), best=False) == genes_of(track.convert("STAT2"), best=False) == ["ENSSSCG1.1"]
    )
    assert track.convert("stat2").graph_id == "STAT2"


def test_engine_reads_ids_without_version_of_every_form_from_a_built_graph(monkeypatch, tmp_path):
    """Gene ids without version have a base node, transcript and translation ids are found by their versions."""
    grch38 = lifetimes({"ENSG1": [(100, 100, 1), (101, 101, 2)], "ENSG2": [(100, 101, 1)]})
    world = World("homo_sapiens", {38: grch38}, externals={101: [("ENSG1.2", "SYM", "HGNC Symbol", 38)]})
    os.makedirs(tmp_path, exist_ok=True)
    world.install(monkeypatch)
    g = GraphMaker(world.manager(tmp_path, 38)).construct_graph()
    track = Track(g)

    assert g.node_type("ENSG1") == "base_ensembl_gene" and "ENST1" not in g and "ENSP1" not in g
    for query in ("ENSG1", "ENST1", "ENSP1", "ENST1.1", "ENSP1.1"):
        assert genes_of(track.convert(query), best=False) == ["ENSG1.2"], query
        assert genes_of(track.convert(query, to_release=100), best=False) == ["ENSG1.1"], query
    assert track.convert("ENST1").graph_id == "ENST1.1"
    # what an Ensembl id is read through is its own relation to the gene; a gene id with version is the gene
    read_through = {query: list(track.convert(query).from_databases) for query in ("ENSG1", "ENST1", "ENSP1")}
    assert read_through == {
        "ENSG1": ["base_ensembl_gene"],
        "ENST1": ["ensembl_transcript"],
        "ENSP1": ["ensembl_translation"],
    }
    assert list(track.convert("ENSG1.2").from_databases) == []
    assert {len(cand_of(track.convert(query), "ENSG1.2").entry_databases) for query in ("ENSG1", "ENST1", "ENSP1")} == {
        1
    }
    assert track.convert("ENST2", to_database="HGNC Symbol").no_target is True
    assert nothing(track.convert("ENST3"))


def copies_world():
    """The organism of ``patches_world`` with names: what a gene of the reference sequence shares with its copies.

    ``SYM`` is the symbol of ENSG1, of its copy on a patch (ENSG2) and of its LRG record; ``ONLYPATCH`` is a symbol
    of the patch gene alone; the NCBI id ``TWO`` is on ENSG1, on ENSG3 and on the patch gene, in every release.
    """
    externals = {}
    for release in (74, 75):
        externals[release] = [("ENSG1.1", "TWO", "EntrezGene", 37), ("ENSG3.1", "TWO", "EntrezGene", 37)]
    for release in (76, 77):
        externals[release] = [
            ("ENSG1.1", "SYM", "HGNC Symbol", 38),
            ("ENSG2.1", "SYM", "HGNC Symbol", 38),
            ("LRG_1.1", "SYM", "HGNC Symbol", 38),
            ("ENSG2.1", "ONLYPATCH", "HGNC Symbol", 38),
            ("ENSG2.1", "COPIES", "HGNC Symbol", 38),
            ("LRG_1.1", "COPIES", "HGNC Symbol", 38),
            ("ENSG1.1", "TWO", "EntrezGene", 38),
            ("ENSG2.1", "TWO", "EntrezGene", 38),
            ("ENSG3.1", "TWO", "EntrezGene", 38),
        ]
    return patches_world(externals=externals)


def test_copies_on_patches_leave_an_answer_that_holds_a_gene_of_the_reference_sequence(monkeypatch, tmp_path):
    """A name of a gene and of its copy on a patch is the gene; the copy is reported apart.

    Fails if the copy is part of the answer or ties with the gene.
    """
    track = Track(build(copies_world(), monkeypatch, tmp_path, 38))

    for best in (False, True):
        result = track.convert("SYM")
        assert genes_of(result, best=best) == ["ENSG1.1"]
        # the LRG record is a copy like the gene on the patch, by the graph's mark
        assert list(result.alternative_locus_genes) == ["ENSG2.1", "LRG_1.1"]
        assert result.tie is False
    with pytest.raises(TypeError, match="deprioritize_lrg_genes"):  # no rule of its own, so no switch for it
        track.convert("SYM", deprioritize_lrg_genes=False)

    # copies are the answer when nothing of the reference sequence is reached
    for query in ("ONLYPATCH", "ENSG2", "ENSG2.1"):
        result = track.convert(query)
        assert genes_of(result, best=True) == ["ENSG2.1"] and list(result.alternative_locus_genes) == [], query
    for query in ("LRG_1.1", "LRG_1", "lrg_1"):
        assert genes_of(track.convert(query), best=False) == ["LRG_1.1"], query
    both = track.convert("COPIES")  # a name of the gene on the patch and of the LRG record only
    assert genes_of(both, best=False) == ["ENSG2.1", "LRG_1.1"] and list(both.alternative_locus_genes) == []
    # the mark decides, not the id: an id that looks like an LRG record and is not marked would stay in the answer
    assert not track.graph.is_non_reference("ENSG1.1", 77) and track.graph.is_non_reference("LRG_1.1", 77)


def own_copy_world():
    """A gene that lay on a patch of GRCh37 and is a gene of the reference sequence of GRCh38 under the same id.

    Releases 74 and 75 are served by GRCh37, 76 and 77 by GRCh38. ``ENSG9`` lies on a patch at 74 and 75; so does
    ``ENSG6``. ``ENSG7`` is a gene of the reference sequence there. At release 76 Ensembl merges ``ENSG6`` and
    ``ENSG7`` into ``ENSG9``, which is a gene of the reference sequence from then on (version 2). ``SYM9`` is the
    symbol of ``ENSG9`` at release 77.
    """
    grch37 = lifetimes({"ENSG1": [(74, 77, 1)], "ENSG6": [(74, 75, 1)], "ENSG7": [(74, 75, 1)], "ENSG9": [(74, 75, 1)]})
    grch38 = lifetimes({"ENSG1": [(76, 77, 1)], "ENSG9": [(76, 77, 2)]})
    events = [
        (1, "ENSG9", 1, "ENSG9", 2, 0.8),
        (1, "ENSG7", 1, "ENSG9", 2, 0.9),
        (1, "ENSG6", 1, "ENSG9", 2, 0.7),
    ]
    return World(
        "homo_sapiens",
        {37: grch37, 38: grch38},
        events=events,
        sessions=[(1, 75, 76)],
        externals={77: [("ENSG9.2", "SYM9", "HGNC Symbol", 38)]},
        non_reference={37: {release: ["ENSG6", "ENSG9"] for release in (74, 75)}},
    )


def test_gene_id_that_exists_at_the_target_release_is_its_own_answer(monkeypatch, tmp_path):
    """The rule for copies never removes the queried id's own version at the target release.

    Fails if a queried id that lies outside the reference sequence is set aside for a gene of the reference sequence.
    """
    g = build(own_copy_world(), monkeypatch, tmp_path, 38)
    track = Track(g)
    assert g.is_non_reference("ENSG9.1", 75) and g.is_non_reference("ENSG6.1", 75)
    assert not g.is_non_reference("ENSG7.1", 75) and not g.is_non_reference("ENSG9.2", 77)

    for query in ("ENSG9", "ENSG9.2"):
        # every answer: the id's own version first, beside the gene of the reference sequence that its history
        # reaches; the other copy is reported apart
        every = track.convert(query, from_release=77, to_release=75)
        assert genes_of(every, best=False) == ["ENSG9.1", "ENSG7.1"], query
        assert list(every.alternative_locus_genes) == ["ENSG6.1"]
        # the best answer: the id itself, although another gene has the higher mapping score
        best = track.convert(query, from_release=77, to_release=75)
        assert genes_of(best, best=True) == ["ENSG9.1"] and best.tie is False, query
        assert list(best.alternative_locus_genes) == ["ENSG6.1"]
        scores = {row.gene: [e[4] for e in row.events] for row in every.evidence if row.statement == "record"}
        assert max(scores["ENSG7.1"]) > max(scores["ENSG9.1"])  # the score chooses nothing
    # forward the id is itself as well (two other genes merge into it)
    assert genes_of(track.convert("ENSG9", from_release=75, to_release=77), best=True) == ["ENSG9.2"]
    assert genes_of(track.convert("ENSG9.1", to_release=77), best=False) == ["ENSG9.2"]
    # the rule is about the queried gene id: another copy that leads here is still reported apart, and a name is
    # answered by the gene of the reference sequence, with the copies apart
    other = track.convert("ENSG6", from_release=75, to_release=75)
    assert genes_of(other, best=False) == ["ENSG6.1"]
    named = track.convert("SYM9", to_release=75)
    assert genes_of(named, best=False) == ["ENSG7.1"] and list(named.alternative_locus_genes) == ["ENSG6.1", "ENSG9.1"]


def test_api_answers_an_id_that_exists_at_the_target_release_with_itself(monkeypatch, tmp_path):
    """Through the API too, for both strategies, an id that exists at the target release answers itself.

    Fails if the API sets the queried id's own version aside because it lies outside the reference sequence.
    """
    from idtrack import API

    world = own_copy_world()
    world.install(monkeypatch)
    GraphMaker(world.manager(tmp_path, 38, first=organisms.first_release("homo_sapiens"))).get_graph()
    api = API.build("homo_sapiens", 77, str(tmp_path))

    best = api.convert("ENSG9", from_release=77, to_release=75)
    assert list(best.targets("best")) == ["ENSG9.1"] and best.tie is False and (len(best.targets("best")) > 1) is False
    assert list(best.alternative_locus_genes) == ["ENSG6.1"]
    every = api.convert("ENSG9", from_release=77, to_release=75)
    assert list(every.targets("all")) == ["ENSG9.1", "ENSG7.1"] and list(every.alternative_locus_genes) == ["ENSG6.1"]


def test_genes_of_the_reference_sequence_that_carry_an_id_equally_are_a_tie(monkeypatch, tmp_path):
    """The tie is among the genes of the reference sequence, at the target release.

    Fails if a copy joins the tie.
    """
    track = Track(build(copies_world(), monkeypatch, tmp_path, 38))

    best = track.convert("TWO")
    assert genes_of(best, best=True) == ["ENSG1.1", "ENSG3.1"] and best.tie is True
    assert list(best.alternative_locus_genes) == ["ENSG2.1"]  # the LRG record does not carry `TWO`
    # every answer: the same genes, the copy apart
    assert genes_of(track.convert("TWO"), best=False) == ["ENSG1.1", "ENSG3.1"]

    # at release 75 GRCh37 serves, on which ENSG3 lies on a haplotype: there it is the copy
    earlier = track.convert("TWO", to_release=75)
    assert genes_of(earlier, best=True) == ["ENSG1.1"] and earlier.tie is False
    assert list(earlier.alternative_locus_genes) == ["ENSG3.1"]

    # the copy leaves before the final conversion: its own symbols are not an answer for the gene
    named = track.convert("TWO", to_database="HGNC Symbol")
    assert genes_of(named, best=False) == ["ENSG1.1"] and list(targets_of(named, "ENSG1.1", best=False)) == ["SYM"]
    assert list(named.no_target_genes) == ["ENSG3.1"]
    assert list(named.alternative_locus_genes) == ["ENSG2.1"]


def test_api_reports_the_copies_on_alternative_loci_apart(monkeypatch, tmp_path):
    """The API hands the engine's list on: the copies are named, and they are not targets."""
    import json

    from idtrack import API

    world = copies_world()
    world.install(monkeypatch)
    GraphMaker(world.manager(tmp_path, 38, first=organisms.first_release("homo_sapiens"))).get_graph()
    api = API.build("homo_sapiens", 77, str(tmp_path))

    for strategy in ("best", "all"):
        result = api.convert("sym")
        assert list(result.targets(strategy)) == ["ENSG1.1"] and list(result.alternative_locus_genes) == [
            "ENSG2.1",
            "LRG_1.1",
        ]
        assert (len(result.targets(strategy)) > 1) is False and result.tie is False
        assert type(result).from_dict(json.loads(json.dumps(result.to_dict(), allow_nan=False))) == result
    tied = api.convert("TWO")
    assert list(tied.targets("best")) == ["ENSG1.1", "ENSG3.1"] and tied.tie is True
    assert list(tied.alternative_locus_genes) == ["ENSG2.1"]
    assert list(api.convert("ONLYPATCH").targets("best")) == ["ENSG2.1"]
    assert list(api.convert("ONLYPATCH").alternative_locus_genes) == []
    assert list(api.convert("ENST2").targets("best")) == ["ENSG2.1"]  # a transcript of the patch gene
    assert list(api.convert("nope").alternative_locus_genes) == []
    batch = api.convert_many(["SYM", "ENSG2"])
    assert [list(item.alternative_locus_genes) for item in batch] == [["ENSG2.1", "LRG_1.1"], []]
    assert list(api.convert("COPIES").targets("all")) == ["ENSG2.1", "LRG_1.1"]
    # an LRG id answers the gene its record describes (here the gene whose symbol it carries), the
    # record listed apart
    record = api.convert("LRG_1")
    assert (list(record.targets("best")), record.match) == (["ENSG1.1"], "lrg:exact")
    assert "LRG_1.1" in record.alternative_locus_genes


def test_symbol_that_two_databases_give_to_two_genes_is_one_gene_when_the_database_is_named(monkeypatch, tmp_path):
    """The harmonizer flags the tie unless it is told which database a dataset's names are from.

    Fails if the tie is settled without a named database, or kept where the named database settles it.
    """
    ad = pytest.importorskip("anndata")
    pytest.importorskip("scipy")

    from idtrack import API, HarmonizeFeatures

    # `Rik1` is the MGI symbol of ENSMUSG1 and NCBI's name of ENSMUSG2, which MGI calls `Gm2`. `Arh1` is the MGI
    # symbol of ENSMUSG3 and ENSMUSG4 and NCBI's name of ENSMUSG3 only. `Both1` is the MGI symbol of ENSMUSG5 and
    # ENSMUSG6 and nothing else.
    genes = lifetimes({f"ENSMUSG{i}": [(103, 104, 1)] for i in range(1, 7)})
    rows = [
        ("ENSMUSG1.1", "Rik1", "MGI Symbol", 39),
        ("ENSMUSG2.1", "Rik1", "EntrezGene", 39),
        ("ENSMUSG2.1", "Gm2", "MGI Symbol", 39),
        ("ENSMUSG3.1", "Arh1", "MGI Symbol", 39),
        ("ENSMUSG3.1", "Arh1", "EntrezGene", 39),
        ("ENSMUSG4.1", "Arh1", "MGI Symbol", 39),
        ("ENSMUSG5.1", "Both1", "MGI Symbol", 39),
        ("ENSMUSG6.1", "Both1", "MGI Symbol", 39),
    ]
    world = World("mus_musculus", {39: genes}, externals={103: rows, 104: rows})
    world.install(monkeypatch)
    os.makedirs(tmp_path / "repo")
    GraphMaker(world.manager(tmp_path / "repo", 39, first=organisms.first_release("mus_musculus"))).get_graph()
    api = API.build("mus_musculus", 104, str(tmp_path / "repo"))

    unnamed = api.convert("Rik1", to_database="MGI Symbol")
    assert list(unnamed.targets("best")) == ["Rik1", "Gm2"] and unnamed.tie is True
    named = api.convert("Rik1", to_database="MGI Symbol", from_database="MGI Symbol")
    assert (
        list(named.targets("best")) == ["Rik1"] and named.tie is False and list(named.from_databases) == ["MGI Symbol"]
    )

    # the named database says which genes are entered, not which evidence counts. Both genes carry
    # `Arh1` in the named database; the one that a second database also calls so is the better supported, named
    # or not. Where nothing tells the genes apart the tie stays.
    for kwargs in ({}, {"from_database": "MGI Symbol"}):
        supported = api.engine.convert("Arh1", **kwargs)
        assert genes_of(supported, best=True) == ["ENSMUSG3.1"] and supported.tie is False, kwargs
        assert len(cand_of(supported, "ENSMUSG3.1").entry_databases) == 2
        every = api.engine.convert("Arh1", **kwargs)
        assert (
            genes_of(every, best=False) == ["ENSMUSG3.1", "ENSMUSG4.1"]
            and len(cand_of(every, "ENSMUSG4.1").entry_databases) == 1
        )
        equal = api.engine.convert("Both1", **kwargs)
        assert genes_of(equal, best=True) == ["ENSMUSG5.1", "ENSMUSG6.1"] and equal.tie is True, kwargs
    assert list(api.engine.convert("Arh1", from_database="MGI Symbol").from_databases) == ["MGI Symbol"]
    assert list(api.engine.convert("Arh1").from_databases) == ["EntrezGene", "MGI Symbol"]
    # as NCBI's name `Arh1` is the first gene alone: the second is not entered
    assert genes_of(api.engine.convert("Arh1", from_database="EntrezGene"), best=False) == ["ENSMUSG3.1"]

    path = tmp_path / "study.h5ad"
    names = ["Rik1", "Gm2", "Arh1", "Both1"]
    ad.AnnData(X=np.ones((2, 4), dtype=np.float32), var=pd.DataFrame(index=names)).write_h5ad(path)

    def statuses(folder, **kwargs):
        harmonizer = HarmonizeFeatures(
            "unit",
            {"study": str(path)},
            str(tmp_path / folder),
            str(tmp_path / "repo"),
            104,
            api=api,
            verbosity=0,
            **kwargs,
        )
        return harmonizer.feature_table("study")["status"].to_dict()

    assert statuses("unnamed", to_database="MGI Symbol") == {
        "Rik1": "tie",
        "Gm2": "converted",
        "Arh1": "converted",
        "Both1": "tie",
    }
    # with the database named only the true tie is left
    assert statuses("named", to_database="MGI Symbol", from_database_by_dataset={"study": "MGI Symbol"}) == {
        "Rik1": "converted",
        "Gm2": "converted",
        "Arh1": "converted",
        "Both1": "tie",
    }
    # named as NCBI's names, `Rik1` is the other gene, and `Gm2` and `Both1` are no names of NCBI
    assert statuses("ncbi", to_database="MGI Symbol", from_database_by_dataset={"study": "EntrezGene"}) == {
        "Rik1": "converted",
        "Gm2": "unresolved",
        "Arh1": "converted",
        "Both1": "unresolved",
    }


# ---------------------------------------------------------------- the API on a graph file of the real builder


def test_databases_that_attach_an_id_to_the_products_of_a_gene_count_for_the_gene(monkeypatch, tmp_path):
    """The databases an id is read through, and the support of its gene, count every attachment.

    Fails if only what is attached to the gene itself counts (``P100``'s gene would have fewer databases).
    """
    from idtrack import API

    # `P100` is UniProt's gene name of ENSSSCG1, the UniProt accession of its translation and a RefSeq id of its
    # transcript: three databases behind one gene. NCBI and UniProt's gene names give it to ENSSSCG2 as well:
    # two databases. `Q200` is attached to ENSSSCG3 on its translation only, and to ENSSSCG2 on the gene.
    genes = lifetimes({f"ENSSSCG{i}": [(113, 114, 1)] for i in (1, 2, 3)})
    name, accession, refseq, ncbi = "UniProtKB Gene Name", "Uniprot/SWISSPROT", "RefSeq_peptide", "EntrezGene"
    rows = [
        ("ENSSSCG1.1", "P100", name, 111),
        ("ENSSSCP1.1", "P100", accession, 111, "translation"),
        ("ENSSSCT1.1", "P100", refseq, 111, "transcript"),
        ("ENSSSCG2.1", "P100", name, 111),
        ("ENSSSCG2.1", "P100", ncbi, 111),
        ("ENSSSCP3.1", "Q200", accession, 111, "translation"),
        ("ENSSSCG2.1", "Q200", ncbi, 111),
    ]
    world = World("sus_scrofa", {111: genes}, externals={113: rows, 114: rows})
    world.install(monkeypatch)
    os.makedirs(tmp_path / "repo")
    GraphMaker(world.manager(tmp_path / "repo", 111, first=organisms.first_release("sus_scrofa"))).get_graph()
    api = API.build("sus_scrofa", 114, str(tmp_path / "repo"))
    track = api.engine

    every = track.convert("P100")
    assert genes_of(every, best=False) == ["ENSSSCG1.1", "ENSSSCG2.1"]  # the better supported gene first
    assert len(cand_of(every, "ENSSSCG1.1").entry_databases) == 3
    assert len(cand_of(every, "ENSSSCG2.1").entry_databases) == 2
    assert list(every.from_databases) == sorted([name, accession, refseq, ncbi])
    best = api.convert("P100")
    assert (list(best.targets("best")), best.tie) == (["ENSSSCG1.1"], False)
    assert list(best.from_databases) == sorted([name, accession, refseq, ncbi])
    # the chain reported for a gene is still the shortest one: the gene's own link
    path = path_of(track.convert("P100", explain=True), "ENSSSCG1.1")
    assert path[0][:2] == ("P100", "ENSSSCG1.1")

    # a named database says which genes are entered; every attachment still counts as support
    for database, entered in ((accession, ["ENSSSCG1.1"]), (refseq, ["ENSSSCG1.1"]), (ncbi, ["ENSSSCG2.1"])):
        named = track.convert("P100", from_database=database)
        assert genes_of(named, best=False) == entered, database
        assert list(named.from_databases) == [database]
        assert len(cand_of(named, entered[0]).entry_databases) == (3 if entered == ["ENSSSCG1.1"] else 2)
    both = track.convert("P100", from_database=name)
    assert genes_of(both, best=False) == ["ENSSSCG1.1", "ENSSSCG2.1"]
    assert len(cand_of(both, "ENSSSCG1.1").entry_databases) == 3
    assert genes_of(track.convert("P100", from_database=name), best=True) == ["ENSSSCG1.1"]

    # an identifier attached to one gene through its translation only and to another on the gene: equal support
    tied = api.convert("Q200")
    assert (list(tied.targets("best")), tied.tie) == (["ENSSSCG2.1", "ENSSSCG3.1"], True)
    assert list(tied.from_databases) == sorted([accession, ncbi])
    assert len(cand_of(track.convert("Q200", from_database=accession), "ENSSSCG3.1").entry_databases) == 1


def test_api_loads_a_graph_file_without_manager_or_network_and_converts(monkeypatch, tmp_path):
    """`API.build` and `API.load` on an existing file need nothing but the file; the answers are the engine's."""
    import json

    from idtrack import API
    from idtrack import GraphMismatchError as ExportedMismatch
    from idtrack import InactiveAtReleaseError

    world = symbols_world()
    world.install(monkeypatch)
    built = GraphMaker(world.manager(tmp_path, 111, first=organisms.first_release("sus_scrofa"))).get_graph()
    assert os.path.exists(tmp_path / "graph_sus_scrofa_assembly111_min56_max115.npz")

    def refuse(*args, **kwargs):
        raise AssertionError("loading a stored graph must not open a connection or make a manager")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(DatabaseManager, "__init__", refuse)
    api = API.build("sus_scrofa", 115, str(tmp_path))
    assert list(api.graph.nodes) == list(built.nodes)
    loaded = API.load(str(tmp_path / "graph_sus_scrofa_assembly111_min56_max115.npz"))
    assert list(loaded.graph.nodes) == list(built.nodes)
    assert api.releases() == [113, 114, 115] and sorted(a.assembly for a in api.describe().assemblies) == [111]
    assert "VGNC Symbol" in api.final_databases() and "ensembl_gene" in api.final_databases(113)

    result = api.convert("stat2", to_database="UniProtKB Gene Name", explain=True)
    assert type(result).from_dict(json.loads(json.dumps(result.to_dict(), allow_nan=False))) == result
    assert loaded.convert("stat2", to_database="UniProtKB Gene Name", explain=True) == result
    assert (result.graph_id, result.match) == ("STAT2", "exact")  # as UniProt writes the name at 115
    assert api.convert("Stat2").match == "case"
    assert list(result.targets("best")) == ["stat2"] and [[c.gene, c.target] for c in result.view("best")] == [
        ["ENSSSCG1.1", "stat2"]
    ]
    assert release_read(result) == 115 and release_inferred(result) is True
    assert list(result.from_databases) == ["UniProtKB Gene Name", "VGNC Symbol"]
    assert result.tie is False and result.no_target is False and list(result.no_target_genes) == []
    assert api.convert("sla_1").match == "separator"
    assert list(api.convert("ENSSSCT1").targets("best")) == ["ENSSSCG1.1"]  # a transcript id without version
    assert api.convert("ENSSSCT1").graph_id == "ENSSSCT1.1"
    unnamed = api.convert("ENSSSCG3", to_database="UniProtKB Gene Name")
    assert unnamed.no_target is True and unnamed.final_database == "ensembl_gene"
    assert list(unnamed.targets("best")) == ["ENSSSCG3.1"]
    # WNT4 exists at 113 and 115, STAT2 at 113 to 115: two releases hold both; 114, which holds one, is not told
    # apart by two names (the band, best first)
    dated = api.date_list(["WNT4", "STAT2"])
    inference = dated.by_kind["symbols"]
    assert inference.band == (113, 115, 114) and dated.range == ReleaseRange(113, 115)
    assert inference.counts[:2] == ((113, 2), (115, 2)) and inference.margin is None

    # the engine is strict about a release at which the graph does not hold the id; the API reads the id
    # where the graph holds it and says so
    with pytest.raises(InactiveAtReleaseError, match="it is active at the releases: 115"):
        api.engine.convert("SLA", from_release=113)
    lenient = api.convert("SLA", from_release=113)
    assert list(lenient.targets("best")) == ["ENSSSCG3.1"] and lenient.error is None
    assert (release_given(lenient), release_read(lenient)) == (113, 115)
    assert lenient.read_at_fallback is True and release_inferred(lenient) is True
    assert list(lenient.targets("best")) == list(api.convert("SLA").targets("best"))
    held = api.convert("WNT4", from_release=113)
    assert (release_given(held), release_read(held), held.read_at_fallback) == (113, 113, False)
    batch = api.convert_many(["SLA", "WNT4", "nope"], from_release=113)
    assert [item.read_at_fallback for item in batch] == [True, False, False]
    assert [item.error for item in batch] == [None, None, None]
    assert list(batch[1].targets()) == ["ENSSSCG2.1"] and batch[2].status == "not_found"

    # a version the graph cannot know is flagged; one that never existed is not another version's gene
    newer = api.convert("ENSSSCG1.9")
    assert (newer.graph_id, newer.match) == ("ENSSSCG1.1", "version_newer_than_graph")
    assert list(newer.targets("best")) == ["ENSSSCG1.1"] and list(newer.known_versions) == []
    never = api.convert("ENSSSCG1.0")
    assert (
        list(never.targets("best")) == []
        and (never.status in ("not_found", "unknown_version")) is True
        and never.match is None
    )
    assert list(never.known_versions) == ["ENSSSCG1.1"]
    assert type(never).from_dict(json.loads(json.dumps(never.to_dict(), allow_nan=False))) == never

    # a file that holds another graph than the one asked for is an error that names the difference
    os.link(
        tmp_path / "graph_sus_scrofa_assembly111_min56_max115.npz",
        tmp_path / "graph_sus_scrofa_assembly111_min56_max114.npz",
    )
    with pytest.raises(ExportedMismatch, match="window_end"):
        API.build("sus_scrofa", 114, str(tmp_path))
    # a graph is built on the organism's assembly order; the API takes no primary assembly
    with pytest.raises(TypeError, match="assembly"):
        API.build("sus_scrofa", 115, str(tmp_path), assembly=102)
    # nothing is computed in advance for a graph, so there is no parameter that asks for it
    with pytest.raises(TypeError, match="calculate_caches"):
        API.build("sus_scrofa", 115, str(tmp_path), calculate_caches=True)
    # nor a method that would compute it afterwards; the table that only the self-tests read is
    # computed when it is first read
    assert not hasattr(api, "calculate_graph_caches")
    assert "available_releases_given_database_assembly" not in api.graph._frozen().globals
    assert api.graph.available_releases_given_database_assembly[("VGNC Symbol", 111)] == {114, 115}
    assert ExportedMismatch is GraphMismatchError and api.graph.snapshot_release == 115
