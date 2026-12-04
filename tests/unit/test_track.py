#!/usr/bin/env python3
"""Behaviour tests of the conversion engine (``idtrack.engine.track.Track``) on small hand-written graphs.

Every test builds a graph in the layout of a real one (history edges with ``old_release``, ``new_release`` and
``weight``; cross-reference edges with ``connection`` and ``available_releases``) and asserts the ids that a
conversion returns. No network, no files.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from idtrack import API, ids
from idtrack.engine.track import Conversion, Track
from idtrack.errors import (
    ArgumentTypeError,
    InactiveAtReleaseError,
    InvalidArgumentError,
    SearchBudgetExceededError,
    UnknownDatabaseError,
    UnknownIdentifierError,
    UnknownReleaseError,
)
from idtrack.graph import TheGraph
from idtrack.graph.store import _Places
from idtrack.graph.types import ReleaseSet
from idtrack.results import PLACE_RELATIONS, SHARED_IDENTIFIER_RULES, Candidate
from idtrack.settings import GraphSettings, SearchSettings
from tests.unit._paths import raw_steps

THRESHOLD = GraphSettings().hyperconnective_threshold

NAN = float("nan")
INF = float("inf")


class GraphBuilder:
    """Write a small graph by hand: genes with their lives, history events and cross-references.

    The organism is human, whose table knows the assemblies 37 (older, priority 2) and 38 (primary, priority 1).
    ``assembly_of`` maps a release to the assembly that is primary at it; by default every release is on 38.
    """

    def __init__(self, releases: range | list[int], assembly_of: dict[int, int] | None = None):
        """Start an empty graph over the given releases."""
        self.releases = list(releases)
        self.first, self.last = self.releases[0], self.releases[-1]
        self.assembly_of = assembly_of or {r: 38 for r in self.releases}
        self.graph = TheGraph()
        self.graph.graph.update(
            {
                "organism": "homo_sapiens",
                "genome_assembly": 38,
                "ensembl_release": self.last,
                "confident_for_release": list(self.releases),
                "misplaced_external_entry": set(),
            }
        )
        self.graph.available_forms = ["gene", "transcript", "translation"]
        self.places: dict[tuple, int] = {}
        self.beside: dict[str, int] = {}

    def _connection(self, database: str, releases: list[int], assembly: int | None) -> dict:
        per_assembly: dict[int, set] = {}
        for r in releases:
            per_assembly.setdefault(assembly if assembly is not None else self.assembly_of[r], set()).add(r)
        return {database: per_assembly}

    def _xref_edge(self, source: str, target: str, database: str, releases: list[int], assembly: int | None):
        connection = self._connection(database, releases, assembly)
        if self.graph.has_edge(source, target, 0):
            data = self.graph[source][target][0]
            for assembly_key, release_set in connection[database].items():
                data["connection"].setdefault(database, {}).setdefault(assembly_key, set()).update(release_set)
            data["available_releases"] = set(data["available_releases"]) | set(releases)
        else:
            self.graph.add_edge(source, target, 0, connection=connection, available_releases=set(releases))

    def _ensembl_node(self, name: str, node_type: str) -> None:
        stable_id, version = ids.split(name)
        self.graph.add_node(name, node_type=node_type, ID=stable_id, Version=version, is_latest=False)

    def gene(self, stable_id: str, lives: list[tuple], scores: dict | None = None) -> GraphBuilder:
        """Add a gene id with its versions.

        Args:
            stable_id: The id without version.
            lives: ``(version, first_release, last_release)`` in the order of time. Consecutive lives are joined
                by a version change, a gap between two lives by a retirement and a re-birth.
            scores: Mapping score of the version change that ends the life of a version, by version.

        Returns:
            The builder.
        """
        scores = scores or {}
        void, retired = f"{stable_id}.Void", f"{stable_id}.Retired"
        self._ensembl_node(void, "ensembl_gene")
        self.graph.add_node(stable_id, node_type="base_ensembl_gene")
        previous: tuple | None = None
        for version, first, last in lives:
            node = f"{stable_id}.{version}"
            if node not in self.graph:
                self._ensembl_node(node, "ensembl_gene")
            self._xref_edge(stable_id, node, "base_ensembl_gene", list(range(first, last + 1)), None)
            if previous is None:
                born = first if first == self.first else first - 1
                self.graph.add_edge(void, node, weight=NAN, old_release=born, new_release=first)
            elif previous[2] + 1 == first:
                weight = scores.get(previous[0], NAN)
                self.graph.add_edge(
                    f"{stable_id}.{previous[0]}", node, weight=weight, old_release=previous[2], new_release=first
                )
            else:
                if retired not in self.graph:
                    self._ensembl_node(retired, "ensembl_gene")
                self.graph.add_edge(
                    f"{stable_id}.{previous[0]}",
                    retired,
                    weight=NAN,
                    old_release=previous[2],
                    new_release=previous[2] + 1,
                )
                self.graph.add_edge(retired, node, weight=NAN, old_release=first - 1, new_release=first)
            previous = (version, first, last)
        assert previous is not None
        node = f"{stable_id}.{previous[0]}"
        if previous[2] == self.last:
            self.graph.add_edge(node, node, weight=1.0, old_release=previous[1], new_release=INF)
        else:
            if retired not in self.graph:
                self._ensembl_node(retired, "ensembl_gene")
            self.graph.add_edge(node, retired, weight=NAN, old_release=previous[2], new_release=previous[2] + 1)
        return self

    def event(self, source: str, target: str, old_release: int, weight: float) -> GraphBuilder:
        """Add a history event between two gene nodes (a merge, split or change of id; a scored self loop)."""
        self.graph.add_edge(source, target, weight=weight, old_release=old_release, new_release=old_release + 1)
        return self

    def xref(
        self, external: str, target: str, database: str, releases: range | list[int], assembly: int | None = None
    ) -> GraphBuilder:
        """Attach an external id to a gene, transcript or translation at the given releases."""
        if external not in self.graph:
            self.graph.add_node(external, node_type="external")
        self._xref_edge(external, target, database, list(releases), assembly)
        return self

    def transcript(self, name: str, gene: str, releases: range | list[int]) -> GraphBuilder:
        """Add a transcript of a gene."""
        if name not in self.graph:
            self._ensembl_node(name, "ensembl_transcript")
        self._xref_edge(name, gene, "ensembl_transcript", list(releases), None)
        return self

    def translation(self, name: str, transcript: str, releases: range | list[int]) -> GraphBuilder:
        """Add a translation of a transcript."""
        if name not in self.graph:
            self._ensembl_node(name, "ensembl_translation")
        self._xref_edge(name, transcript, "ensembl_translation", list(releases), None)
        return self

    def place(
        self, gene: str, region: str, start: int, end: int, strand: int, releases: range | list[int]
    ) -> GraphBuilder:
        """Put a gene version at a place at the given releases, each on the assembly that serves it.

        A graph written by hand holds no places of its own; :py:meth:`track` gives it these, as the builder gives a
        built graph the places of Ensembl's gene tables.
        """
        for r in releases:
            key = (gene, self.assembly_of[r], region, start, end, strand)
            self.places[key] = self.places.get(key, 0) | (1 << r)
        return self

    def outside(self, gene: str, releases: range | list[int]) -> GraphBuilder:
        """Mark a gene version as lying outside the reference sequence (a patch, an alternative locus) at releases."""
        for r in releases:
            self.beside[gene] = self.beside.get(gene, 0) | (1 << r)
        return self

    def track(self, settings: SearchSettings | None = None) -> Track:
        """Return a ``Track`` on the graph (with the places and marks given by :py:meth:`place` and :py:meth:`outside`)."""
        if self.places or self.beside:
            store = self.graph._frozen()
            store.places = _Places.of({(store.index[node], *rest): mask for (node, *rest), mask in self.places.items()})
            store.non_reference = {store.index[node]: ReleaseSet.from_mask(mask) for node, mask in self.beside.items()}
        return Track(self.graph, settings)


def view(result: Conversion, best: bool = False) -> list[Candidate]:
    """Return the candidates of a conversion (the best answer only with *best*), in rank order."""
    return [c for c in result.candidates if c.best or not best]


def targets(result: Conversion, best: bool = False) -> list[str]:
    """Return the target ids of a conversion in the order of the result."""
    return [c.target for c in view(result, best)]


def genes(result: Conversion, best: bool = False) -> list[str]:
    """Return the genes of a conversion in the order of the result, each once."""
    return list(dict.fromkeys(c.gene for c in view(result, best)))


def cand(result: Conversion, gene: str) -> Candidate:
    """Return the first candidate of a gene."""
    return next(c for c in result.candidates if c.gene == gene)


def path(result: Conversion, gene: str) -> tuple:
    """Return the steps from the identifier to a gene as the engine records them (tuples)."""
    assert result.path is not None, "the conversion was not explained"
    return tuple(tuple(step) for step in raw_steps(result.path, cand(result, gene).path))


def shared(result: Conversion, gene: str) -> bool:
    """Tell whether a gene of a conversion is reached through an identifier two genes carried (the last kind)."""
    return any(row.kind == "shared_identifier" and row.gene == gene for row in result.evidence)


def scores(result: Conversion, gene: str) -> list[float | None]:
    """Return Ensembl's scores of the events of the record's row of a gene, in the order of the walk."""
    return [
        event[4] for row in result.evidence if row.gene == gene and row.statement == "record" for event in row.events
    ]


def nothing(result: Conversion) -> bool:
    """Tell whether a conversion has no candidate (it says why)."""
    return not result.candidates and result.reason is not None


@pytest.fixture
def moved_symbol() -> Track:
    """Symbol S on gene A in releases 1-3 and on gene B in releases 5-9; both genes alive throughout."""
    builder = GraphBuilder(range(1, 10))
    builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 1, 9)])
    builder.xref("S", "A.1", "HGNC Symbol", range(1, 4)).xref("S", "B.1", "HGNC Symbol", range(5, 10))
    return builder.track()


class TestStartingRelease:
    """The release a query is read at."""

    def test_external_id_active_at_target_is_read_there(self, moved_symbol):
        """External id active at target is read there."""
        assert genes(moved_symbol.convert("S", to_release=9)) == ["B.1"]
        assert genes(moved_symbol.convert("S", to_release=7)) == ["B.1"]
        assert genes(moved_symbol.convert("S", to_release=2)) == ["A.1"]

    def test_external_id_not_active_at_target_is_read_at_its_latest_release(self, moved_symbol):
        """External id not active at target is read at its latest release."""
        result = moved_symbol.convert("S", to_release=4)
        assert genes(result) == ["B.1"]
        assert result.from_release == 9
        assert result.from_release_inferred is True

    def test_default_equals_from_release_at_target(self, moved_symbol):
        """Default equals from release at target."""
        for release in (1, 2, 3, 5, 6, 7, 8, 9):
            default = moved_symbol.convert("S", to_release=release)
            explicit = moved_symbol.convert("S", from_release=release, to_release=release)
            assert genes(default) == genes(explicit)

    def test_given_release_is_used(self, moved_symbol):
        """Given release is used."""
        result = moved_symbol.convert("S", from_release=2, to_release=9)
        assert genes(result) == ["A.1"]
        assert result.from_release == 2
        assert result.from_release_inferred is False

    def test_inactive_from_release_is_an_error_for_external_ids(self, moved_symbol):
        """Inactive from release is an error for external ids."""
        with pytest.raises(InactiveAtReleaseError) as error:
            moved_symbol.convert("S", from_release=4, to_release=9)
        assert error.value.active_ranges == [[1, 3], [5, 9]]
        assert "1-3" in str(error.value) and "5-9" in str(error.value)

    def test_inactive_from_release_is_an_error_for_gene_ids_in_both_directions(self):
        """Inactive from release is an error for gene ids in both directions."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 3, 5)]).gene("B", [(1, 1, 9)])
        track = builder.track()
        for from_release, to_release in ((8, 7), (8, 9), (1, 9), (7, 2)):
            with pytest.raises(InactiveAtReleaseError):
                track.convert("A.1", from_release=from_release, to_release=to_release)
            with pytest.raises(InactiveAtReleaseError):
                track.convert("A", from_release=from_release, to_release=to_release)
        assert genes(track.convert("A.1", from_release=4, to_release=5)) == ["A.1"]

    def test_gene_not_at_target_is_read_at_its_latest_release(self):
        """Gene not at target is read at its latest release."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 3), (2, 4, 9)], scores={1: 0.9})
        track = builder.track()
        result = track.convert("A.1", to_release=9)
        assert genes(result) == ["A.2"]
        assert result.from_release == 3
        assert scores(result, "A.2") == [pytest.approx(0.9)]
        back = track.convert("A.2", to_release=2)
        assert genes(back) == ["A.1"]
        assert back.from_release == 9


class TestUnversionedGeneId:
    """A gene id without version stands for its own versions only."""

    @pytest.fixture
    def track(self) -> Track:
        """Return the graph of this class as a ``Track``."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4), (2, 5, 9)], scores={1: 0.8})
        builder.gene("B", [(1, 1, 9)])
        # A and B share an alias at every release, and B is the better annotated gene.
        builder.xref("ALIAS", "A.1", "HGNC Symbol", range(1, 5)).xref("ALIAS", "A.2", "HGNC Symbol", range(5, 10))
        builder.xref("ALIAS", "B.1", "HGNC Symbol", range(1, 10))
        for name in ("X1", "X2", "X3"):
            builder.xref(name, "B.1", "EntrezGene", range(1, 10))
        return builder.track()

    def test_current_id_converts_to_its_own_version(self, track):
        """Current id converts to its own version."""
        for strategy in (True, False):
            assert genes(
                track.convert(
                    "A",
                    to_release=9,
                ),
                best=strategy,
            ) == ["A.2"]
            assert genes(
                track.convert(
                    "A",
                    to_release=3,
                ),
                best=strategy,
            ) == ["A.1"]

    def test_with_release_equals_versioned_id(self, track):
        """With release equals versioned id."""
        assert genes(track.convert("A", from_release=3, to_release=9)) == ["A.2"]
        assert genes(track.convert("A.1", from_release=3, to_release=9)) == ["A.2"]
        assert genes(track.convert("A", from_release=9, to_release=2)) == ["A.1"]

    @pytest.fixture
    def transcripts(self) -> Track:
        """Gene A with versions 1 (releases 1-4) and 2 (5-9); transcript AT likewise; one translation AP.1."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4), (2, 5, 9)], scores={1: 0.8})
        builder.transcript("AT.1", "A.1", range(1, 5)).transcript("AT.2", "A.2", range(5, 10))
        builder.translation("AP.1", "AT.1", range(1, 5)).translation("AP.1", "AT.2", range(5, 10))
        builder.gene("B", [(1, 1, 9)]).transcript("BT.7", "B.1", range(1, 4))
        return builder.track()

    def test_transcript_and_translation_ids_without_version_stand_for_their_version(self, transcripts):
        """A transcript or translation id without version has no node; it is read as its version (finding 11)."""
        assert "AT" not in transcripts.graph and "AP" not in transcripts.graph
        result = transcripts.convert("AT")
        assert genes(result) == ["A.2"]
        assert result.graph_id == "AT.2" and result.from_release == 9
        assert result.from_release_inferred is True
        result = transcripts.convert("AT", to_release=3)
        assert genes(result) == ["A.1"]
        assert result.graph_id == "AT.1" and result.from_release == 3
        result = transcripts.convert("AP", from_release=2, to_release=9)
        assert genes(result) == ["A.2"]
        assert result.graph_id == "AP.1" and result.from_release_inferred is False

    def test_id_without_version_equals_its_version_of_the_starting_release(self, transcripts):
        """The answer is the one of the versioned id read at the same release."""
        for start, target in ((2, 9), (7, 2), (9, 9), (1, 1)):
            versioned = "AT.1" if start <= 4 else "AT.2"
            assert transcripts.convert("AT", from_release=start, to_release=target) == transcripts.convert(
                versioned, from_release=start, to_release=target
            )

    def test_id_without_version_not_at_the_target_is_read_at_its_latest_release(self, transcripts):
        """An id without version not at the target is read at the latest release at which a version of it is active.

        Fails if the id is not read at all, or is read at another release than the last one of its versions.
        """
        result = transcripts.convert("BT", to_release=9)
        assert genes(result) == ["B.1"]
        assert result.graph_id == "BT.7" and result.from_release == 3

    def test_inactive_from_release_of_an_id_without_version_names_the_releases_of_all_versions(self, transcripts):
        """The error names the id as given and the releases of every version."""
        with pytest.raises(InactiveAtReleaseError) as caught:
            transcripts.convert("BT", from_release=6, to_release=9)
        assert caught.value.identifier == "BT" and caught.value.active_ranges == [[1, 3]]

    def test_unknown_id_without_version_and_external_reading_of_an_ensembl_id(self, transcripts):
        """A prefix of an id is not an id; an Ensembl id is not an id of an external database."""
        assert nothing(transcripts.convert("A."))
        assert nothing(transcripts.convert("ATX"))
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)]).transcript("AT.1", "A.1", range(1, 10))
        builder.xref("S", "A.1", "HGNC Symbol", range(1, 10))
        assert nothing(builder.track().convert("AT", from_database="HGNC Symbol"))

    def test_archive_assembly_does_not_keep_a_retired_id_active(self):
        """The id's gene is retired on the primary line, an archive assembly still lists it: the id stays retired.

        Fails if the archive's releases keep the id active (it would be read at 9 and bridge through ``OTHER``).
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        builder.event("A.1", "B.1", 4, 0.95)
        builder.graph["A"]["A.1"][0]["connection"]["base_ensembl_gene"][37] = set(range(5, 10))
        builder.graph["A"]["A.1"][0]["available_releases"] = set(range(1, 10))
        builder.xref("OTHER", "A.1", "HGNC Symbol", range(5, 10), assembly=37)
        builder.gene("C", [(1, 1, 9)]).xref("OTHER", "C.1", "HGNC Symbol", range(5, 10))
        track = builder.track()
        result = track.convert("A", to_release=9)
        assert genes(result) == ["B.1"]
        assert result.from_release == 4
        assert not shared(result, "B.1")


class TestHistory:
    """The walk along Ensembl's history."""

    def test_reborn_id_is_not_reported_in_its_gap(self):
        """A reborn id is not reported in its gap; fails if ``X.1`` (1-3 and 7-9) is read as active at 4 to 6."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("X", [(1, 1, 3), (1, 7, 9)])
        track = builder.track()
        assert nothing(track.convert("X.1", from_release=2, to_release=5))
        assert nothing(track.convert("X.1", to_release=5))
        assert nothing(track.convert("X.1", from_release=8, to_release=5))
        assert genes(track.convert("X.1", from_release=2, to_release=8)) == ["X.1"]
        assert genes(track.convert("X.1", from_release=8, to_release=2)) == ["X.1"]

    def test_split_returns_both_and_the_score_chooses_neither(self):
        """Rule E: Ensembl's score of a fork's branch orders the listing of the tie and chooses nothing.

        Nor does the richness of annotation.
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
        builder.event("A.1", "B.1", 4, 0.9).event("A.1", "C.1", 4, 0.1)
        for name in ("X1", "X2", "X3", "X4"):
            builder.xref(name, "C.1", "EntrezGene", range(5, 10))
        track = builder.track()
        assert genes(track.convert("A.1", to_release=9)) == ["B.1", "C.1"]
        best = track.convert("A.1", to_release=9)
        assert genes(best, best=True) == ["B.1", "C.1"]
        assert scores(best, "B.1") == [pytest.approx(0.9)] and scores(best, "C.1") == [pytest.approx(0.1)]
        assert best.tie is True and best.decided_by == "tie"

    def test_merge_backwards_returns_all_ancestors(self):
        """Merge backwards returns all ancestors."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 1, 4)]).gene("C", [(1, 5, 9)])
        builder.event("A.1", "C.1", 4, 0.6).event("B.1", "C.1", 4, 0.4)
        track = builder.track()
        assert genes(track.convert("C.1", to_release=2)) == ["A.1", "B.1"]
        assert genes(track.convert("C.1", to_release=2), best=True) == ["A.1", "B.1"]  # a merge read back is a fork

    def test_the_record_walk_is_its_events(self):
        """The record's row of a gene holds the events of its walk, each with Ensembl's score; nothing multiplies them."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 2), (2, 3, 5), (3, 6, 9)], scores={1: 0.5, 2: 0.8})
        track = builder.track()
        result = track.convert("A.1", to_release=9, explain=True)
        assert genes(result) == ["A.3"]
        assert scores(result, "A.3") == [pytest.approx(0.5), pytest.approx(0.8)]
        assert path(result, "A.3") == (("A.1", "A.2", 0), ("A.2", "A.3", 0))

    def test_gene_alive_at_target_is_its_own_counterpart(self):
        """Gene alive at target is its own counterpart."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)])
        result = builder.track().convert("A.1", from_release=2, to_release=8, explain=True)
        assert genes(result) == ["A.1"]
        assert path(result, "A.1") == ((None, "A.1", None),)
        assert result.decided_by == "record" and [row.kind for row in result.evidence] == ["same_id"]

    def test_retired_gene_without_successor_gives_nothing(self):
        """Retired gene without successor gives nothing."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)])
        assert nothing(builder.track().convert("A.1", to_release=9))


class TestBridges:
    """Passing from a gene to another through a shared external id."""

    def test_bridge_is_used_only_without_history_and_is_reported(self):
        """Bridge is used only without history and is reported."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        builder.xref("123", "A.1", "EntrezGene", range(1, 5)).xref("123", "B.1", "EntrezGene", range(5, 10))
        track = builder.track()
        result = track.convert("A.1", to_release=9, explain=True)
        assert genes(result) == ["B.1"]
        assert shared(result, "B.1") and result.decided_by == "shared_identifier"
        assert path(result, "B.1") == (("A.1", "123", 0, 4), ("123", "B.1", 0, 5))
        assert nothing(track.convert("A.1", to_release=9, inference=False))

    def test_external_id_bridges_from_the_gene_it_stands_for_as_that_gene_does(self):
        """One rule for ids and genes: a symbol of a gene without successor bridges as the gene does.

        Fails if the bridge starts at the symbol itself instead of at A, or if a symbol does not bridge where its gene
        does.
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 1, 9)])
        builder.xref("OLDSYM", "A.1", "HGNC Symbol", range(1, 5))
        builder.xref("123", "A.1", "EntrezGene", range(1, 5)).xref("123", "B.1", "EntrezGene", range(5, 10))
        track = builder.track()
        for query in ("A.1", "A", "OLDSYM"):
            for start in (None, 3):
                result = track.convert(query, from_release=start, to_release=9, explain=True)
                assert genes(result) == ["B.1"], (query, start)
                assert shared(result, "B.1") and cand(result, "B.1").entry_gene == "A.1"
                assert path(result, "B.1")[-2:] == (("A.1", "123", 0, 4), ("123", "B.1", 0, 5))
            assert nothing(track.convert(query, to_release=9, inference=False))
        # the bridge starts at the gene the id stands for, never at the id itself: OLDSYM is not on C
        assert genes(track.convert("OLDSYM", to_release=9, to_database="HGNC Symbol")) == ["B.1"]

    def test_history_precedes_any_bridge(self):
        """History precedes any bridge."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
        builder.event("A.1", "C.1", 4, 0.3)
        builder.xref("123", "A.1", "EntrezGene", range(1, 5)).xref("123", "B.1", "EntrezGene", range(5, 10))
        result = builder.track().convert("A.1", to_release=9)
        assert genes(result) == ["C.1"]
        assert not shared(result, "C.1")

    def test_bridge_backwards_in_time_is_not_followed(self):
        """Gene A (releases 5-8) and gene B share an id that was on B in release 1 and on A in release 8."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 5, 8)]).gene("B", [(1, 1, 9)])
        builder.xref("123", "B.1", "EntrezGene", [1]).xref("123", "A.1", "EntrezGene", [8])
        assert nothing(builder.track().convert("A.1", from_release=8, to_release=9))

    def test_clone_based_name_is_not_a_bridge(self):
        """Clone based name is not a bridge."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        builder.xref("AC023055.1", "A.1", "Clone_based_ensembl_gene", range(1, 5))
        builder.xref("AC023055.1", "B.1", "Clone_based_ensembl_gene", range(5, 10))
        assert nothing(builder.track().convert("A.1", to_release=9))

    def test_the_release_distance_of_a_shared_identifier_chooses_nothing(self):
        """Two genes reached through one link each: how many releases lie between the two carriers is no evidence."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 1, 9)])
        builder.xref("123", "A.1", "EntrezGene", range(1, 5)).xref("123", "B.1", "EntrezGene", range(5, 10))
        builder.xref("SYM", "A.1", "HGNC Symbol", range(1, 5)).xref("SYM", "C.1", "HGNC Symbol", range(8, 10))
        track = builder.track()
        assert genes(track.convert("A.1", to_release=9)) == ["B.1", "C.1"]
        assert genes(track.convert("A.1", to_release=9), best=True) == ["B.1", "C.1"]

    def test_bridge_through_a_transcript_level_id(self):
        """Bridge through a transcript level id."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        builder.transcript("AT.1", "A.1", range(1, 5)).xref("NM_1", "AT.1", "RefSeq_mRNA", range(1, 5))
        builder.xref("NM_1", "B.1", "RefSeq_mRNA", range(5, 10))
        result = builder.track().convert("A.1", to_release=9)
        assert genes(result) == ["B.1"]
        assert [row.objects for row in result.evidence if row.kind == "shared_identifier"] == [("NM_1",)]

    def test_a_path_of_two_links_names_the_identifier_of_each(self):
        """A reaches C through 123 (carried by A, then B.1) and the transcript BT (held by B.2, then C): both named.

        Fails where the row of a shared identifier names only the first link's identifier, which the gene answered
        never carried, so that the check of the result cannot find the row again.
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 3)]).gene("B", [(1, 4, 5), (2, 6, 6)]).gene("C", [(1, 7, 9)])
        builder.event("B.1", "B.2", 5, 0.9)
        builder.xref("123", "A.1", "EntrezGene", range(1, 4)).xref("123", "B.1", "EntrezGene", range(4, 6))
        builder.transcript("BT.1", "B.2", [6]).transcript("BT.1", "C.1", range(7, 10))
        builder.track()
        api = API(builder.graph)
        result = api.convert("A.1", from_release=2, to_release=9)
        assert result.genes == ("C.1",)
        assert [row.objects for row in result.evidence if row.kind == "shared_identifier"] == [("123", "BT.1")]
        assert api.verify_evidence(result) == ()

    def test_hyperconnective_id_is_not_a_bridge(self):
        """Hyperconnective id is not a bridge."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        builder.xref("U6", "A.1", "RFAM", range(1, 5)).xref("U6", "B.1", "RFAM", range(5, 10))
        for index in range(THRESHOLD + 1):
            builder.gene(f"F{index}", [(1, 1, 9)]).xref("U6", f"F{index}.1", "RFAM", range(1, 10))
        assert nothing(builder.track().convert("A.1", to_release=9))

    def test_hyperconnective_id_is_still_a_final_target_and_a_query(self):
        """An id attached to many genes is no evidence for a bridge, but it is a gene's id and can be asked for."""
        builder = GraphBuilder(range(1, 10))
        for index in range(THRESHOLD + 2):
            builder.gene(f"F{index:02d}", [(1, 1, 9)]).xref("U6", f"F{index:02d}.1", "RFAM", range(1, 10))
        track = builder.track()
        assert targets(track.convert("F00.1", to_database="RFAM")) == ["U6"]
        assert len(genes(track.convert("U6"))) == THRESHOLD + 2


def checks(result: Conversion) -> dict[tuple[str, str], tuple]:
    """Return the bridges a conversion considered: ``{(gene left, gene entered): (places, taken, through)}``."""
    assert result.path is not None, "the conversion was not explained"
    return {(c.source, c.target): (c.places, c.taken, c.through) for c in result.path.shared_identifiers}


class TestBridgeRules:
    """When a bridge is evidence of a lineage: three rules, and an external id bridges from the gene it stands for.

    (a) A synonym is no bridge. (b) Without places to compare, an id bridges only where the two stable ids never held
    it at one release. (c) On one assembly the places decide: an id bridges to a gene at the same place, never to one
    that lies apart; across assemblies, where places cannot be compared, (b) decides. Each test names the plausible
    wrong rule it tells apart from the one built.
    """

    def test_a_synonym_is_no_bridge(self):
        """(a) ``OLD`` is a synonym of A (1-4) and of B (5-9): no bridge. Fails if synonyms bridge.

        The same id as a symbol bridges (the id was never on both genes at once), so it is the synonym that is refused.
        """
        for name, database, expected in (
            ("synonym_id::OLD", "synonym_id::HGNC Symbol", []),
            ("OLD", "HGNC Symbol", ["B.1"]),
        ):
            builder = GraphBuilder(range(1, 10))
            builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
            builder.xref(name, "A.1", database, range(1, 5)).xref(name, "B.1", database, range(5, 10))
            result = builder.track().convert("A.1", to_release=9, explain=True)
            assert genes(result) == expected, name
            rule = "synonym" if name.startswith(ids.SYNONYM_PREFIX) else "never_shared"
            # the explanation names the synonym as results name it, under its database: no bookkeeping prefix anywhere
            assert checks(result) == {("A.1", "B.1"): ("no_place", bool(expected), ((ids.public_name(name), rule),))}
            assert ids.SYNONYM_PREFIX not in str(result.path.to_dict())
            if not expected:
                assert result.reason == "no_path_to_target"

    def test_an_id_both_genes_hold_at_one_release_is_no_bridge(self):
        """(b) Without places: ``X`` is on A (1-4) and on B (3-9) at once; ``Y`` left A (1-4) for C (6-9).

        Only C is a successor. Fails if any shared id bridges (B, at no gap, would be the best answer). Rule (b)
        decides only in a graph without places: with places the same chains are decided by them
        (:py:meth:`test_on_one_assembly_the_places_decide`).
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 1, 9)]).gene("C", [(1, 6, 9)])
        builder.xref("X", "A.1", "EntrezGene", range(1, 5)).xref("X", "B.1", "EntrezGene", range(3, 10))
        builder.xref("Y", "A.1", "HGNC Symbol", range(1, 5)).xref("Y", "C.1", "HGNC Symbol", range(6, 10))
        result = builder.track().convert("A.1", to_release=9, explain=True)
        assert genes(result) == ["C.1"]
        assert checks(result) == {
            ("A.1", "B.1"): ("no_place", False, (("X", "shared_at_one_release"),)),
            ("A.1", "C.1"): ("no_place", True, (("Y", "never_shared"),)),
        }

    def test_the_holders_of_an_id_are_stable_ids_not_versions(self):
        """(b) ``X`` is on A.1 (1-2), on A.2 at 4 and on B (4-9): the stable ids A and B hold it at 4.

        No bridge, from either version. Fails if the holders are read per version (from A.1, at 1-2, B never held
        ``X`` with it: B would be reached through A.1).
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 2), (2, 3, 4)]).gene("B", [(1, 4, 9)])
        builder.xref("X", "A.1", "EntrezGene", [1, 2]).xref("X", "A.2", "EntrezGene", [4])
        builder.xref("X", "B.1", "EntrezGene", range(4, 10))
        result = builder.track().convert("A.1", from_release=1, to_release=9, explain=True)
        assert nothing(result)
        assert {key: value[1:] for key, value in checks(result).items() if key[1] == "B.1"} == {
            ("A.1", "B.1"): (False, (("X", "shared_at_one_release"),)),
            ("A.2", "B.1"): (False, (("X", "shared_at_one_release"),)),
        }

    def test_on_one_assembly_the_places_decide(self):
        """(c) A (1-4, chromosome 1, 100-200, +) ends. B overlaps it and holds ``X`` with it at 3-4: a bridge.

        C (another chromosome) and D (the same bases, the other strand) took ids that left A: no bridges. Fails if
        (b) is applied before the places (B dropped), if places are not compared (C and D kept), or if the strand
        does not count (D kept).
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 1, 9)]).gene("C", [(1, 5, 9)]).gene("D", [(1, 5, 9)])
        builder.place("A.1", "1", 100, 200, 1, range(1, 5)).place("B.1", "1", 150, 300, 1, range(1, 10))
        builder.place("C.1", "2", 100, 200, 1, range(5, 10)).place("D.1", "1", 100, 200, -1, range(5, 10))
        builder.xref("X", "A.1", "EntrezGene", range(1, 5)).xref("X", "B.1", "EntrezGene", range(3, 10))
        builder.xref("Y", "A.1", "HGNC Symbol", range(1, 5)).xref("Y", "C.1", "HGNC Symbol", range(5, 10))
        builder.xref("Z", "A.1", "UniProtKB Gene Name", range(1, 5))
        builder.xref("Z", "D.1", "UniProtKB Gene Name", range(5, 10))
        result = builder.track().convert("A.1", to_release=9, explain=True)
        assert genes(result) == ["B.1"]
        assert checks(result) == {
            ("A.1", "B.1"): ("places_overlap", True, (("X", "places_overlap"),)),
            ("A.1", "C.1"): ("places_apart", False, (("Y", "places_apart"),)),
            ("A.1", "D.1"): ("places_apart", False, (("Z", "places_apart"),)),
        }

    def test_places_are_compared_over_every_version_of_both_genes(self):
        """(c) A.1 (37) and A.2 (38) end at 6; B (38, from 8) lies elsewhere on 38 and took ``X`` from A.1 at 4.

        No bridge from either version. Fails if places are compared per version (A.1 never lay on 38, so the bridge
        from A.1 would fall back to (b) and be taken around the place test).
        """
        builder = GraphBuilder(range(1, 10), assembly_of={r: (37 if r <= 4 else 38) for r in range(1, 10)})
        builder.gene("A", [(1, 1, 4), (2, 5, 6)]).gene("B", [(1, 8, 9)])
        builder.place("A.1", "1", 100, 200, 1, range(1, 5)).place("A.2", "1", 1100, 1200, 1, [5, 6])
        builder.place("B.1", "5", 100, 200, 1, [8, 9])
        builder.xref("X", "A.1", "EntrezGene", range(1, 5)).xref("X", "B.1", "EntrezGene", [8, 9])
        result = builder.track().convert("A.1", from_release=1, to_release=9, explain=True)
        assert nothing(result)
        assert checks(result) == {("A.1", "B.1"): ("places_apart", False, (("X", "places_apart"),))}

    def test_across_an_assembly_change_an_id_that_left_one_gene_for_the_other_bridges(self):
        """(c), then (b): A lies on assembly 37 only (1-4), B on 38 only (5-9); their places cannot be compared.

        ``X`` left A for B: a bridge. Fails if a bridge needs comparable places (nothing would cross an assembly).
        """
        builder = GraphBuilder(range(1, 10), assembly_of={r: (37 if r <= 4 else 38) for r in range(1, 10)})
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        builder.place("A.1", "1", 100, 200, 1, range(1, 5)).place("B.1", "7", 100, 200, 1, range(5, 10))
        builder.xref("X", "A.1", "EntrezGene", range(1, 5)).xref("X", "B.1", "EntrezGene", range(5, 10))
        result = builder.track().convert("A.1", to_release=9, explain=True)
        assert genes(result) == ["B.1"]
        assert checks(result) == {("A.1", "B.1"): ("other_assemblies", True, (("X", "never_shared"),))}

    def test_a_copy_outside_the_reference_sequence_keeps_the_bridge_to_its_reference_gene(self):
        """A copy on a patch (1-4) carries its reference gene's symbol ``S`` at the same releases: a bridge.

        ``N`` was the copy's other name; Ensembl gave it to M only after the copy's end (5-9): no bridge, as the copy
        stands for the gene that carries its names while it exists. A synonym is still no bridge. Places on a patch
        are not compared with the reference sequence (they would have to be carried onto it first). Fails if the copy's
        place is compared by region name or (b) is applied to it (either cuts it from R), or if a copy bridges
        through any id (M kept).
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("P", [(1, 1, 4)]).gene("R", [(1, 1, 9)]).gene("Q", [(1, 1, 9)]).gene("M", [(1, 1, 9)])
        builder.place("P.1", "CHR_PATCH_1", 100, 200, 1, range(1, 5)).outside("P.1", range(1, 5))
        builder.place("R.1", "1", 100, 200, 1, range(1, 10)).place("Q.1", "2", 500, 900, 1, range(1, 10))
        builder.place("M.1", "3", 100, 900, -1, range(1, 10))
        builder.xref("S", "P.1", "HGNC Symbol", range(1, 5)).xref("S", "R.1", "HGNC Symbol", range(1, 10))
        builder.xref("N", "P.1", "EntrezGene", range(1, 5)).xref("N", "M.1", "EntrezGene", range(5, 10))
        builder.xref("synonym_id::T", "P.1", "synonym_id::HGNC Symbol", range(1, 5))
        builder.xref("synonym_id::T", "Q.1", "synonym_id::HGNC Symbol", range(1, 10))
        result = builder.track().convert("P.1", to_release=9, explain=True)
        assert genes(result) == ["R.1"]
        assert checks(result) == {
            ("P.1", "M.1"): ("outside_reference", False, (("N", "copy_id_elsewhere"),)),
            ("P.1", "Q.1"): ("outside_reference", False, (("T", "synonym"),)),
            ("P.1", "R.1"): ("outside_reference", True, (("S", "outside_reference"),)),
        }

    def test_a_shared_transcript_is_judged_as_an_id(self):
        """A transcript of A (1-4) belongs to B (5-6) later, which Ensembl replaces by C (7-9).

        A bridge where the places of A and B overlap, none where they do not. The transcript is listed at no release
        of C, so the content is silent and the link through the shared transcript is the last kind asked. Fails if a
        shared transcript escapes the place test.
        """
        for b_region, expected in (("1", ["C.1"]), ("3", [])):
            builder = GraphBuilder(range(1, 10))
            builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 6)]).gene("C", [(1, 7, 9)]).event("B.1", "C.1", 6, 0.9)
            builder.place("A.1", "1", 100, 200, 1, range(1, 5)).place("B.1", b_region, 120, 220, 1, range(5, 7))
            builder.transcript("AT.1", "A.1", range(1, 5)).transcript("AT.1", "B.1", range(5, 7))
            result = builder.track().convert("A.1", to_release=9, explain=True)
            assert genes(result) == expected, b_region
            rule = "places_overlap" if expected else "places_apart"
            assert checks(result) == {("A.1", "B.1"): (rule, bool(expected), (("AT.1", rule),))}

    def test_a_transcript_listed_at_the_target_answers_by_content_unless_its_holder_lies_apart(self):
        """A transcript of A (1-4) that B (5-9) holds at the target release answers B where B overlaps A's place.

        The content is Ensembl's record of the transcript, read where the gene record is silent. Where B lies apart
        from A (on another chromosome of one assembly), the transcript's id was reused or moved: B's row does not vote
        and nothing answers. Fails where the link through the shared transcript, with its test of place, is asked
        first, or where a holder elsewhere in the genome answers.
        """
        for b_region, expected in (("1", ["B.1"]), ("3", [])):
            builder = GraphBuilder(range(1, 10))
            builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
            builder.place("A.1", "1", 100, 200, 1, range(1, 5)).place("B.1", b_region, 120, 220, 1, range(5, 10))
            builder.transcript("AT.1", "A.1", range(1, 5)).transcript("AT.1", "B.1", range(5, 10))
            result = builder.track().convert("A.1", to_release=9, explain=True)
            assert genes(result, best=True) == expected, b_region
            if expected:
                assert result.decided_by == "content" and checks(result) == {}
            else:
                assert [(r.kind, r.gene, r.votes) for r in result.evidence] == [("kept_transcript", "B.1", False)]

    def test_the_rules_and_relations_have_texts(self):
        """Every rule and every relation of places has a text for the explained path (the web app's path view)."""
        assert set(SHARED_IDENTIFIER_RULES) == {
            "places_overlap",
            "never_shared",
            "outside_reference",
            "synonym",
            "places_apart",
            "shared_at_one_release",
            "copy_id_elsewhere",
            "copy_id_of_several_genes",
            "mitochondrial_genome",
        }
        assert set(PLACE_RELATIONS) == {
            "places_overlap",
            "places_apart",
            "other_assemblies",
            "outside_reference",
            "no_place",
        }
        assert all(
            isinstance(text, str) and text for text in (*SHARED_IDENTIFIER_RULES.values(), *PLACE_RELATIONS.values())
        )

    def test_a_history_step_says_where_it_moves_the_gene(self):
        """Ensembl's history moves A from chromosome 1 to 2 at 3/4 (the walk follows it and says so).

        A.2 -> A.3 keeps the place; A.3 -> A.4 turns to the other strand over the same bases (another place); at the
        assembly change 7/8 the places cannot be compared. Fails if a step's place is compared by region and bases
        alone (A.3 -> A.4 would read as the same place) or across assemblies (A.4 -> A.5 would read as moved).
        """
        builder = GraphBuilder(range(1, 10), assembly_of={r: (37 if r <= 7 else 38) for r in range(1, 10)})
        builder.gene("A", [(1, 1, 3), (2, 4, 4), (3, 5, 5), (4, 6, 7), (5, 8, 9)])
        builder.place("A.1", "1", 100, 200, 1, [1, 2, 3]).place("A.2", "2", 100, 200, 1, [4])
        builder.place("A.3", "2", 150, 250, 1, [5]).place("A.4", "2", 150, 250, -1, [6, 7])
        builder.place("A.5", "2", 150, 250, -1, [8, 9])
        result = builder.track().convert("A.1", from_release=1, to_release=9, explain=True)
        steps = [s for s in result.path.steps if s.kind == "history"]
        assert [(s.source, s.target, s.places) for s in steps] == [
            ("A.1", "A.2", "places_apart"),
            ("A.2", "A.3", "places_overlap"),
            ("A.3", "A.4", "places_apart"),
            ("A.4", "A.5", "other_assemblies"),
        ]
        places = {node.id: node.places for node in result.path.nodes}
        assert [(p.assembly, p.region, p.start, p.end, p.strand, p.releases, p.reference) for p in places["A.4"]] == [
            (37, "2", 150, 250, -1, ((6, 7),), True)
        ]


class TestFinalConversion:
    """Converting the genes found into another database."""

    @pytest.fixture
    def two_assemblies(self) -> Track:
        """Assembly 37 serves releases 1-5 and assembly 38 releases 6-9; gene G has symbol S throughout."""
        assembly_of = {r: (37 if r <= 5 else 38) for r in range(1, 10)}
        builder = GraphBuilder(range(1, 10), assembly_of)
        builder.gene("G", [(1, 1, 9)])
        builder.xref("S", "G.1", "HGNC Symbol", range(1, 10))
        # An archive copy of assembly 37 keeps another symbol on the gene at release 7.
        builder.xref("OLDNAME", "G.1", "HGNC Symbol", [3, 7], assembly=37)
        builder.xref("OLDNAME", "G.1", "HGNC Symbol", [3])
        return builder.track()

    def test_symbol_at_a_release_of_the_earlier_assembly(self, two_assemblies):
        """Symbol at a release of the earlier assembly."""
        result = two_assemblies.convert("G.1", from_release=3, to_release=3, to_database="HGNC Symbol")
        assert targets(result) == ["OLDNAME", "S"]
        assert result.final_database == "HGNC Symbol"
        assert result.no_target is False

    def test_parallel_assembly_is_not_used_at_a_release_of_the_primary_one(self, two_assemblies):
        """Parallel assembly is not used at a release of the primary one."""
        result = two_assemblies.convert("G.1", to_release=7, to_database="HGNC Symbol")
        assert targets(result) == ["S"]

    def test_base_id_as_final_database(self, two_assemblies):
        """Base id as final database."""
        assert targets(two_assemblies.convert("G.1", to_release=3, to_database="base_ensembl_gene")) == ["G"]

    @pytest.fixture
    def split_one_named(self) -> Track:
        """A splits into B (which has a symbol) and C (which has none); D becomes E, which has no symbol."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
        builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
        builder.xref("SYM", "B.1", "HGNC Symbol", range(5, 10))
        builder.gene("D", [(1, 1, 4)]).gene("E", [(1, 5, 9)]).event("D.1", "E.1", 4, 1.0)
        return builder.track()

    def test_one_result_has_one_final_database(self, split_one_named):
        """One result has one final database."""
        result = split_one_named.convert("A.1", to_release=9, to_database="HGNC Symbol")
        assert genes(result) == ["B.1"]
        assert targets(result) == ["SYM"]
        assert list(result.no_target_genes) == ["C.1"]  # reached, but it has no symbol
        assert cand(result, "B.1").final_confidence == 0
        assert list(split_one_named.convert("A.1", to_release=9).no_target_genes) == []
        same = split_one_named.convert("A.1", to_release=9, to_database="HGNC Symbol", return_ensembl_alternative=False)
        assert targets(same) == ["SYM"]

    def test_no_gene_has_a_target(self, split_one_named):
        """No gene has a target."""
        result = split_one_named.convert("D.1", to_release=9, to_database="HGNC Symbol")
        assert targets(result) == ["E.1"]
        assert result.final_database == "ensembl_gene"
        assert result.no_target is True
        assert cand(result, "E.1").final_confidence is None
        assert list(result.no_target_genes) == []
        json.dumps(
            cand(result, "E.1").to_dict(), allow_nan=False
        )  # strict JSON: no infinity stands for "no confidence"
        none = split_one_named.convert("D.1", to_release=9, to_database="HGNC Symbol", return_ensembl_alternative=False)
        assert nothing(none) and none.reason == "no_id_in_final_database"

    def test_ids_on_transcripts_and_translations_are_found(self):
        """Ids on transcripts and translations are found."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)])
        builder.transcript("AT.1", "A.1", range(1, 10)).translation("AP.1", "AT.1", range(1, 10))
        builder.xref("NM_1", "AT.1", "RefSeq_mRNA", range(1, 10)).xref("P1", "AP.1", "Uniprot/SWISSPROT", range(1, 10))
        builder.xref("P2", "AP.1", "Uniprot/SWISSPROT", range(1, 10))
        track = builder.track()
        assert targets(track.convert("A.1", to_database="RefSeq_mRNA")) == ["NM_1"]
        assert targets(track.convert("A.1", to_database="Uniprot/SWISSPROT")) == ["P1", "P2"]
        best = track.convert("A.1", to_database="Uniprot/SWISSPROT")
        assert targets(best, best=True) == ["P1", "P2"]

    def test_name_of_a_gene_without_a_conversion(self):
        """The ids of a gene in a database are the same whatever query led to the gene, and need no search."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4), (2, 5, 9)], scores={1: 0.9})
        builder.xref("S2", "A.2", "HGNC Symbol", range(5, 10)).xref("S1", "A.2", "HGNC Symbol", range(5, 10))
        builder.xref("OLD", "A.1", "HGNC Symbol", range(1, 5))
        track = builder.track()
        assert track.gene_to_database("A.2", "HGNC Symbol") == (["S1", "S2"], 0)
        assert track.gene_to_database("A.1", "HGNC Symbol", 3) == (["OLD"], 0)
        assert track.gene_to_database("A.2", "base_ensembl_gene", 9) == (["A"], 0)
        assert track.gene_to_database("A.2", "ensembl_gene") == (["A.2"], 0)
        for query in ("A.1", "A", "OLD", "S1"):
            assert targets(track.convert(query, to_release=9, to_database="HGNC Symbol")) == ["S1", "S2"]
        with pytest.raises(UnknownIdentifierError, match="not a gene id with version that is active"):
            track.gene_to_database("A.1", "HGNC Symbol", 9)
        with pytest.raises(UnknownDatabaseError, match="to_database"):
            track.gene_to_database("A.2", "NOT_A_DB")

    def test_id_of_a_foreign_gene_is_not_returned(self):
        """Two genes share an external id; the other gene's protein id is not a target of the first."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 1, 9)])
        builder.xref("SHARED", "A.1", "HGNC Symbol", range(1, 10)).xref("SHARED", "B.1", "HGNC Symbol", range(1, 10))
        builder.transcript("BT.1", "B.1", range(1, 10)).translation("BP.1", "BT.1", range(1, 10))
        builder.xref("P9", "BP.1", "Uniprot/SWISSPROT", range(1, 10))
        result = builder.track().convert("A.1", to_database="Uniprot/SWISSPROT")
        assert targets(result) == ["A.1"]
        assert result.no_target is True


class TestBest:
    """The best answer."""

    def test_external_id_listed_as_versionless_gene_id_does_not_break_the_tie_break(self):
        """An external database lists a string that is also a gene id without version; the tie of the split stands.

        Fails if the string is read as the gene id and breaks the tie.
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
        builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
        builder.graph.nodes["B"]["node_type"] = "external"
        builder.xref("B", "B.1", "MGI Symbol", [5])
        result = builder.track().convert("A.1", to_release=9)
        assert genes(result, best=True) == ["B.1", "C.1"]

    def test_a_tie_is_not_broken_by_annotation(self):
        """The richness of a gene's annotation is no evidence of which gene a split's branch became."""

        def split_in_two(extra_id_on_c: bool) -> Track:
            builder = GraphBuilder(range(1, 10))
            builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
            builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
            for stable_id in ("B", "C"):
                builder.transcript(f"{stable_id}T.1", f"{stable_id}.1", range(5, 10))
                builder.translation(f"{stable_id}P.1", f"{stable_id}T.1", range(5, 10))
                builder.xref("SHARED", f"{stable_id}P.1", "Uniprot/SPTREMBL", range(5, 10))
            if extra_id_on_c:
                builder.xref("EXTRA", "C.1", "EntrezGene", range(5, 10))
            return builder.track()

        for extra in (False, True):
            assert genes(split_in_two(extra_id_on_c=extra).convert("A.1", to_release=9), best=True) == ["B.1", "C.1"]

    @pytest.mark.parametrize("forms", [["gene"], ["gene", "transcript"]])
    def test_graph_with_fewer_forms(self, forms):
        """A graph with fewer forms keeps the tie of a split; fails if a missing form breaks the tie or raises."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
        builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
        builder.graph.available_forms = forms
        assert genes(builder.track().convert("A.1", to_release=9), best=True) == ["B.1", "C.1"]

    def test_several_ids_of_the_answer_are_a_tie_of_targets(self):
        """The ids of the answer's gene in the database asked are its targets alike, the one typed among them."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)])
        builder.xref("S", "A.1", "HGNC Symbol", range(1, 10)).xref("T", "A.1", "HGNC Symbol", range(1, 10))
        track = builder.track()
        assert targets(track.convert("S", to_database="HGNC Symbol")) == ["S", "T"]
        assert targets(track.convert("T", to_database="HGNC Symbol"), best=True) == ["S", "T"]

    def test_result_order_does_not_depend_on_insertion_order(self):
        """Result order does not depend on insertion order."""

        def build(order: list[str]) -> Track:
            builder = GraphBuilder(range(1, 10))
            builder.gene("A", [(1, 1, 4)])
            for stable_id in order:
                builder.gene(stable_id, [(1, 5, 9)]).event("A.1", f"{stable_id}.1", 4, 0.5)
            return builder.track()

        first = build(["B", "C", "D"]).convert("A.1", to_release=9)
        second = build(["D", "C", "B"]).convert("A.1", to_release=9)
        assert genes(first, best=True) == genes(second, best=True) == ["B.1", "C.1", "D.1"]
        assert first.tie is True and first.decided_by == "tie"
        every = build(["C", "D", "B"]).convert("A.1", to_release=9)
        assert genes(every) == ["B.1", "C.1", "D.1"]
        assert every.tie is True


class TestArguments:
    """Arguments are checked before any search, the same for every identifier."""

    @pytest.fixture
    def track(self, moved_symbol) -> Track:
        """Return the graph of this class as a ``Track``."""
        return moved_symbol

    def test_numpy_integers_are_accepted(self, track):
        """Numpy integers are accepted."""
        plain = track.convert("S", from_release=2, to_release=9, to_database="HGNC Symbol")
        numpy = track.convert("S", from_release=np.int64(2), to_release=np.int32(9), to_database="HGNC Symbol")
        assert plain == numpy
        assert type(numpy.from_release) is int

    @pytest.mark.parametrize("identifier", ["S", "A.1", "not_in_the_graph"])
    @pytest.mark.parametrize("release", [0, 10, 5000, -1])
    def test_release_outside_the_graph(self, track, identifier, release):
        """Release outside the graph."""
        with pytest.raises(UnknownReleaseError, match="not a release of this graph"):
            track.convert(identifier, to_release=release)
        with pytest.raises(UnknownReleaseError, match="not a release of this graph"):
            track.convert(identifier, from_release=release, to_release=9)

    @pytest.mark.parametrize("identifier", ["S", "A.1", "not_in_the_graph"])
    @pytest.mark.parametrize(
        "release",
        [
            pytest.param(5.5, marks=pytest.mark.wrong_argument_type),
            pytest.param(5.0, marks=pytest.mark.wrong_argument_type),
            pytest.param("5", marks=pytest.mark.wrong_argument_type),
            True,
            None,
        ],
    )
    def test_release_of_wrong_type(self, track, identifier, release):
        """Release of wrong type."""
        if release is None:
            assert track.convert(identifier, to_release=None) == track.convert(identifier, to_release=9)
            return
        with pytest.raises(ArgumentTypeError, match="to_release"):
            track.convert(identifier, to_release=release)

    @pytest.mark.parametrize("identifier", ["S", "A.1", "not_in_the_graph"])
    def test_unknown_final_database(self, track, identifier):
        """Unknown final database."""
        with pytest.raises(UnknownDatabaseError, match="to_database"):
            track.convert(identifier, to_database="NOT_A_DB")

    def test_unknown_identifier(self, track):
        """Unknown identifier."""
        assert nothing(track.convert("not_in_the_graph"))

    @pytest.mark.wrong_argument_type
    def test_identifier_that_is_not_a_string(self, track):
        """Identifier that is not a string."""
        with pytest.raises(ArgumentTypeError, match="identifier"):
            track.convert(12345)  # type: ignore[arg-type]

    def test_gene_alive_at_both_releases_is_its_own_path(self, track):
        """A gene alive at both releases is reached by the identity step alone, forward and backward."""
        for start, target in ((2, 9), (9, 2)):
            result = track.convert("A.1", from_release=start, to_release=target, explain=True)
            assert path(result, "A.1") == ((None, "A.1", None),)
            assert [s.kind for s in result.path.steps] == ["identity"]


class TestBudget:
    """The search is bounded and has a budget."""

    @staticmethod
    def chain(n_genes: int, n_shared: int) -> GraphBuilder:
        """A chain of retired genes that pairwise share external ids: the worst case of the old enumeration."""
        builder = GraphBuilder(range(1, 10))
        for index in range(n_genes):
            builder.gene(f"G{index:02d}", [(1, 1, 4), (2, 5, 8)], scores={1: 0.9})
        for index in range(n_genes):
            for other in range(n_genes):
                if index < other:
                    for k in range(n_shared):
                        name = f"X{index:02d}_{other:02d}_{k}"
                        builder.xref(name, f"G{index:02d}.1", "EntrezGene", range(1, 5))
                        builder.xref(name, f"G{other:02d}.2", "EntrezGene", range(5, 9))
        return builder

    def test_work_grows_with_the_graph_not_with_the_number_of_paths(self):
        """Work grows with the graph not with the number of paths."""
        track = self.chain(12, 3).track()
        calls = {"history": 0}
        reader = track._reader
        original = reader.history_edges

        def counting(node, reverse):
            calls["history"] += 1
            return original(node, reverse)

        reader.history_edges = counting
        assert nothing(track.convert("G00.1", to_release=9))
        # Each gene node is read at most once per direction, however many paths lead to it.
        assert calls["history"] <= 2 * 4 * 12

    def test_over_budget_raises_a_named_error(self):
        """Over budget raises a named error."""
        track = self.chain(12, 3).track(SearchSettings(budget_states=5))
        with pytest.raises(SearchBudgetExceededError) as error:
            track.convert("G00.1", to_release=9)
        assert error.value.identifier == "G00.1"
        assert error.value.states > 5

    def test_budget_of_one_call(self):
        """The budget can be given per call (the call's own settings) and must be positive."""
        track = self.chain(12, 3).track()
        with pytest.raises(SearchBudgetExceededError):
            track.convert("G00.1", to_release=9, search=track.search.replace(budget_states=5))
        assert nothing(
            track.convert("G00.1", to_release=9, search=SearchSettings(budget_states=100000, budget_seconds=60))
        )
        with pytest.raises(InvalidArgumentError, match="budget_seconds"):
            track.convert("G00.1", to_release=9, search=track.search.replace(budget_seconds=0))

    @pytest.mark.wrong_argument_type
    def test_settings_of_a_call_must_be_search_settings(self):
        """A call's settings of another type are refused by name."""
        track = self.chain(12, 3).track()
        with pytest.raises(ArgumentTypeError, match="`search` must be a SearchSettings"):
            track.convert("G00.1", to_release=9, search={"budget_states": 5})  # type: ignore[arg-type]

    def test_equal_bridges_lead_to_one_result(self):
        """Three ids shared by the same two genes are three ways to one destination; fails if each is a result."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
        for name in ("X1", "X2", "X3"):
            builder.xref(name, "A.1", "EntrezGene", range(1, 5)).xref(name, "B.1", "EntrezGene", range(5, 10))
        result = builder.track().convert("A.1", to_release=9, explain=True)
        assert genes(result) == ["B.1"]
        assert path(result, "B.1") == (("A.1", "X1", 0, 4), ("X1", "B.1", 0, 5))


class TestIdentifySource:
    """Where a list of ids comes from."""

    def test_ties_are_ordered_latest_release_first_and_no_graph_wide_table_is_built(self):
        """Ties are ordered latest release first and no graph wide table is built."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 3, 7)])
        builder.xref("S", "A.1", "HGNC Symbol", range(1, 10))
        track = builder.track()
        counted = track.identify_source(["A.1", "B.1"], mode="release")
        assert counted[:5] == [(7, 2), (6, 2), (5, 2), (4, 2), (3, 2)]
        assert counted[5:] == [(9, 1), (8, 1), (2, 1), (1, 1)]
        assert track.identify_source(["A.1"], mode="assembly") == [(38, 1)]
        assert track.identify_source(["S"], mode="complete")[0] == (("HGNC Symbol", 38, 9), 1)
        assert track.identify_source(["A.1"], mode="assembly_release")[0] == ((38, 9), 1)
        assert not [k for k, v in track.graph.__dict__.items() if isinstance(v, dict) and k != "graph" and len(v) >= 3]
        with pytest.raises(InvalidArgumentError, match="is not a mode"):
            track.identify_source(["A.1"], mode="bogus")


class TestPlainResult:
    """Results are plain data."""

    def test_result_is_json_serialisable(self, moved_symbol):
        """Result is json serialisable."""
        result = moved_symbol.convert("S", to_release=4, to_database="HGNC Symbol", explain=True)
        for candidate in result.candidates:
            assert type(candidate).from_dict(json.loads(json.dumps(candidate.to_dict(), allow_nan=False))) == candidate
        assert (
            type(result.path).from_dict(json.loads(json.dumps(result.path.to_dict(), allow_nan=False))) == result.path
        )
        alternative = moved_symbol.convert("S", to_release=4, to_database="base_ensembl_gene", explain=True)
        assert targets(alternative) == ["B"]


class TestQueryDatabase:
    """An id that belongs to two databases at one release."""

    @pytest.fixture
    def track(self) -> Track:
        """Return the graph of this class as a ``Track``."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 1, 9)])
        builder.xref("10123", "A.1", "EntrezGene", range(1, 10))
        builder.xref("10123", "B.1", "Havana gene", range(1, 10))
        return builder.track()

    def test_ambiguity_is_reported(self, track):
        """Ambiguity is reported."""
        result = track.convert("10123")
        assert genes(result) == ["A.1", "B.1"]
        assert list(result.from_databases) == ["EntrezGene", "Havana gene"]

    def test_named_database_selects_its_gene(self, track):
        """Named database selects its gene."""
        assert genes(track.convert("10123", from_database="EntrezGene")) == ["A.1"]
        result = track.convert("10123", from_database="Havana gene")
        assert genes(result) == ["B.1"]
        assert list(result.from_databases) == ["Havana gene"]

    def test_invalid_from_database(self, track):
        """Invalid from database."""
        with pytest.raises(UnknownDatabaseError, match="from_database"):
            track.convert("10123", from_database="NOT_A_DB")
        assert nothing(track.convert("A.1", from_database="EntrezGene"))
        assert nothing(track.convert("A", from_database="EntrezGene"))


class TestSeveralEntryGenes:
    """An external id that several genes carry at the starting release."""

    def test_better_supported_gene_is_the_best_answer(self):
        """Better supported gene is the best answer."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 1, 9)])
        for database in ("HGNC Symbol", "EntrezGene", "UniProtKB Gene Name"):
            builder.xref("CKB", "A.1", database, range(1, 10))
        builder.xref("CKB", "B.1", "UniProtKB Gene Name", range(1, 10))
        for name in ("X1", "X2", "X3", "X4", "X5"):
            builder.xref(name, "B.1", "RefSeq_mRNA", range(1, 10))
        track = builder.track()
        every = track.convert("CKB")
        assert genes(every) == ["A.1", "B.1"]
        best = track.convert("CKB")
        assert genes(best, best=True) == ["A.1"]
        assert best.tie is False

    def test_score_is_compared_within_a_lineage_and_nothing_between_equal_lineages(self):
        """U8 is on A and on B with equal support; B split into C (0.9) and D (0.2)."""

        def two_lineages(ids_on_c: tuple = ()) -> Track:
            builder = GraphBuilder(range(1, 10))
            builder.gene("A", [(1, 1, 9)])
            builder.gene("B", [(1, 1, 4)]).gene("C", [(1, 5, 9)]).gene("D", [(1, 5, 9)])
            builder.event("B.1", "C.1", 4, 0.9).event("B.1", "D.1", 4, 0.2)
            builder.xref("U8", "A.1", "RFAM", range(1, 5)).xref("U8", "B.1", "RFAM", range(1, 5))
            for name in ids_on_c:
                builder.xref(name, "C.1", "EntrezGene", range(5, 10))
            return builder.track()

        track = two_lineages()
        assert genes(track.convert("U8", from_release=3, to_release=9)) == ["A.1", "C.1", "D.1"]
        # A and B are read alike; B's record forks into C (0.9) and D (0.2), which the score does not separate.
        best = track.convert("U8", from_release=3, to_release=9)
        assert genes(best, best=True) == ["A.1", "C.1", "D.1"]
        assert best.tie is True
        assert cand(best, "C.1").entry_gene == "B.1"
        # Nor does a richer annotation: which of two genes a name stands for is not a matter of counting ids.
        track = two_lineages(ids_on_c=("X1", "X2", "X3"))
        best = track.convert("U8", from_release=3, to_release=9)
        assert genes(best, best=True) == ["A.1", "C.1", "D.1"]
        assert best.tie is True

    def test_every_answer_leads_with_the_best_answer(self):
        """S is on A and on B; A split into C (0.9) and D (0.8), B became E (0.7): C, D and E are the best answer.

        The score of a fork's branch chooses nothing (rule E), and the two genes read are read alike: the tie leads.
        """
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("C", [(1, 5, 9)]).gene("D", [(1, 5, 9)])
        builder.gene("B", [(1, 1, 4)]).gene("E", [(1, 5, 9)])
        builder.event("A.1", "C.1", 4, 0.9).event("A.1", "D.1", 4, 0.8).event("B.1", "E.1", 4, 0.7)
        builder.xref("S", "A.1", "HGNC Symbol", range(1, 5)).xref("S", "B.1", "HGNC Symbol", range(1, 5))
        track = builder.track()
        best = track.convert("S", from_release=3, to_release=9)
        # the tie is listed by the record's preference inside each fork (rule E), then by id
        assert genes(best, best=True) == ["C.1", "E.1", "D.1"] and best.tie is True
        assert [scores(best, gene) for gene in genes(best)] == [[0.9], [0.7], [0.8]]

    def test_annotation_decides_nothing_between_the_successors_of_a_gene_read(self):
        """S is on A and on B; A split into C and D equally, D is better annotated: B, C and D are the answer."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("A", [(1, 1, 4)]).gene("C", [(1, 5, 9)]).gene("D", [(1, 5, 9)])
        builder.gene("B", [(1, 1, 9)])
        builder.event("A.1", "C.1", 4, 0.5).event("A.1", "D.1", 4, 0.5)
        builder.xref("S", "A.1", "HGNC Symbol", range(1, 5)).xref("S", "B.1", "HGNC Symbol", range(1, 5))
        for name in ("X1", "X2"):
            builder.xref(name, "D.1", "EntrezGene", range(5, 10))
        for name in ("Y1", "Y2", "Y3", "Y4"):
            builder.xref(name, "C.1", "RefSeq_mRNA", range(1, 4))  # not at the target release: it does not count
        track = builder.track()
        best = track.convert("S", from_release=3, to_release=9)
        assert genes(best, best=True) == ["B.1", "C.1", "D.1"]
        assert best.tie is True and best.decided_by == "tie"

    def test_graph_without_marks_returns_the_genes_that_carry_an_id_equally_as_a_tie(self):
        """A graph made by hand marks no gene as a copy beside the reference sequence: every carrier is an answer."""
        builder = GraphBuilder(range(1, 10))
        builder.gene("PRIMARY", [(1, 1, 9)]).gene("PATCH", [(1, 1, 9)])
        builder.xref("10000", "PRIMARY.1", "EntrezGene", range(1, 10)).xref(
            "10000", "PATCH.1", "EntrezGene", range(1, 10)
        )
        builder.xref("10000", "PRIMARY.1", "EntrezGene", range(1, 10), assembly=37)
        for name in ("X1", "X2", "X3"):
            builder.xref(name, "PATCH.1", "RefSeq_mRNA", range(1, 10))
        track = builder.track()
        result = track.convert("10000")
        assert genes(result, best=True) == ["PATCH.1", "PRIMARY.1"]
        assert result.tie is True and list(result.alternative_locus_genes) == []
        assert genes(track.convert("10000")) == ["PATCH.1", "PRIMARY.1"]
