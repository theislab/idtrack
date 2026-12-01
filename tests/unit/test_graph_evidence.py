"""The tables of the graph's evidence and their look-ups, the facts of the genes and the census.

The look-ups: events with their forks, parts and their holders, records of other databases with the own bit, meanings,
places, the authorities' statements. Two kinds of graph: one written by hand (releases 1 to 9; assembly 37 serves 1 to
4, 38 serves 5 to 9), in which each case of the look-ups stands at a known place, and the graphs of pig and human built
from the cut real tables of ``tests/data/real``, whose tables are compared with what Ensembl's own tables say and with
a second reading of the graph. Each test names the plausible wrong version it fails under.
"""

from __future__ import annotations

import glob
import os

import numpy as np
import pytest

from idtrack import ids
from idtrack.errors import GraphFileError, IntegrityError, InvalidArgumentError, UnknownIdentifierError
from idtrack.graph import AuthorityLink, Event, Holder, Meaning, RecordKey, ReleaseSet, TheGraph, census, derive
from idtrack.graph import genes as genes_rule
from idtrack.graph.graph import _EVIDENCE_MEMBERS, _assembly_relations
from idtrack.graph.store import (
    _AuthorityLinks,
    _EventGroups,
    _GeneFacts,
    _KeyHolders,
    _KeyLabels,
    _Meanings,
    _PartEvents,
    _PartHolders,
    _Places,
)
from idtrack.results import AUTHORITY_RELATIONS
from tests.unit.test_explained_path import _Writer

EARLY, LATE = range(1, 5), range(5, 10)
HGNC1, HGNC2 = RecordKey("HGNC", "HGNC:1"), RecordKey("HGNC", "HGNC:2")


def mask(releases) -> int:
    """The bit mask of releases."""
    return sum(1 << r for r in releases)


def translation(w: _Writer, name: str, transcript: str, releases) -> None:
    """Add a translation of a transcript at releases."""
    w._node(name, "ensembl_translation")
    w._xref(name, transcript, "ensembl_translation", releases)


def ranks(graph: TheGraph, names: list[str]) -> dict[int, int]:
    """The rank of the stable id of each named node, by node number."""
    store = graph._frozen()
    numbers = [store.index[n] for n in names]
    found = derive.stable_ranks(store.names, np.asarray(numbers, dtype=np.int64))
    return {number: int(rank) for number, rank in zip(numbers, found)}


@pytest.fixture(scope="module")
def graph() -> TheGraph:
    """The graph written by hand, frozen, with every table of the evidence.

    - ``A.1`` (1 to 4) splits at 4 into ``B.1`` (score 0.9) and ``C.1`` (0.1); ``D.1`` (1 to 4) merges into ``B.1``
      (0.5); ``X`` changes version at 3 (0.7); ``G.1`` lives throughout with a scored self event at 6 (0.95).
    - Transcripts: ``T1.1`` of ``A.1`` (1 to 4), whose recorded events lead at 4 to ``T2.1`` of ``B.1`` (0.8) and
      ``T3.1`` of ``C.1`` (0.2); ``T9.1`` of ``D.1`` at 1 to 4 and of ``B.1`` at 5 to 9 (a part whose gene changes,
      its id kept). Translations: ``P1.1`` of ``T1.1``, ``P2.1`` of ``T2.1``.
    - Records: ``HGNC:1`` attached to ``A.1`` (its own, 1 to 4) and to ``T9.1`` of ``D.1`` (not its own); ``HGNC:2``
      ``B.1``'s own (5 to 9). The label ``FOO`` shares a row with ``HGNC:1`` at 1 to 4 and with ``HGNC:2`` at 5 to 9 (a
      label with two meanings); ``BAR``, a name only Ensembl displays, on ``C.1``.
    - Places: ``A.1`` on 37 at 1000-2000 (+), carried onto 38 at 5000-6000; ``B.1`` on 38 at 5000-6000 (identical to
      ``A.1``'s carried place), ``C.1`` at 5500-6500 (half of it), ``G.1`` at 5000-6000 on the other strand; ``D.1`` on
      37 at 1900-3000 (an overlap of ``A.1``).
    """
    w = _Writer()
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).gene("D", [(1, 1, 4)])
    w.event("A.1", "B.1", 4, 0.9).event("A.1", "C.1", 4, 0.1).event("D.1", "B.1", 4, 0.5)
    w.gene("X", [(1, 1, 3), (2, 4, 9)], scores={1: 0.7})
    w.gene("G", [(1, 1, 9)]).event("G.1", "G.1", 6, 0.95)
    w.transcript("T1.1", "A.1", EARLY).transcript("T2.1", "B.1", LATE).transcript("T3.1", "C.1", LATE)
    w.transcript("T9.1", "D.1", EARLY).transcript("T9.1", "B.1", LATE)
    translation(w, "P1.1", "T1.1", EARLY)
    translation(w, "P2.1", "T2.1", LATE)
    w.xref("HGNC:1", "A.1", "HGNC", EARLY).xref("HGNC:1", "T9.1", "HGNC", EARLY).xref("HGNC:2", "B.1", "HGNC", LATE)
    w.xref("FOO", "A.1", "HGNC Symbol", EARLY).xref("FOO", "B.1", "HGNC Symbol", LATE)
    w.xref("BAR", "C.1", "Clone_based_ensembl_gene", LATE)
    graph = w.graph.freeze()
    store = graph._frozen()
    n = store.index
    store.part_events = _PartEvents.of(
        [(n["T1.1"], n["T2.1"], 4, 5, 0, 0.8), (n["T1.1"], n["T3.1"], 4, 5, 0, 0.2)],
        ranks(graph, ["T1.1", "T2.1", "T3.1"]),
    )
    databases = ["Clone_based_ensembl_gene", "HGNC", "HGNC Symbol"]
    store.key_holders = _KeyHolders.of(
        {
            (n["HGNC:1"], "HGNC", n["A.1"], n["A.1"]): (mask(EARLY), mask(EARLY)),
            (n["HGNC:1"], "HGNC", n["T9.1"], n["D.1"]): (mask(EARLY), 0),
            (n["HGNC:2"], "HGNC", n["B.1"], n["B.1"]): (mask(LATE), mask(LATE)),
        },
        databases,
    )
    store.key_labels = _KeyLabels.of(
        {
            (n["FOO"], "HGNC Symbol", n["HGNC:1"], "HGNC"): mask(EARLY),
            (n["FOO"], "HGNC Symbol", n["HGNC:2"], "HGNC"): mask(LATE),
        },
        databases,
    )
    store.meanings = _Meanings.of(
        [
            (n["FOO"], "HGNC Symbol", n["HGNC:2"], "HGNC", -1, mask(LATE)),
            (n["FOO"], "HGNC Symbol", n["HGNC:1"], "HGNC", -1, mask(EARLY)),
            (n["BAR"], "Clone_based_ensembl_gene", -1, None, n["C"], mask(LATE)),
        ],
        databases,
    )
    relation = list(AUTHORITY_RELATIONS).index
    store.authority = _AuthorityLinks.of(
        [
            (n["FOO"], n["HGNC:1"], "HGNC", relation("approved_symbol"), 20260101),
            (n["HGNC:1"], -1, "HGNC", relation("withdrawn"), 20260201),
            (n["HGNC:2"], n["B"], "HGNC", relation("pairs_with_ensembl"), 20260101),
        ],
        ["HGNC"],
        len(AUTHORITY_RELATIONS),
    )
    store.places = _Places.of(
        {
            (n["A.1"], 37, "1", 1000, 2000, 1, genes_rule.CHROMOSOME): mask(EARLY),
            (n["D.1"], 37, "1", 1900, 3000, 1, genes_rule.CHROMOSOME): mask(EARLY),
            (n["B.1"], 38, "1", 5000, 6000, 1, genes_rule.CHROMOSOME): mask(LATE),
            (n["C.1"], 38, "1", 5500, 6500, 1, genes_rule.CHROMOSOME): mask(LATE),
            (n["G.1"], 38, "1", 5000, 6000, -1, genes_rule.CHROMOSOME): mask(range(1, 10)),
        }
    )
    store.carried = _Places.of({(n["A.1"], 38, "1", 5000, 6000, 1, genes_rule.CHROMOSOME): mask(EARLY)})
    store.check_tables()
    return graph


# ----------------------------------------------------------------------------- events of genes, with their forks


def test_a_split_is_one_fork_and_a_merge_one_merge_group(graph):
    """``A.1`` splits into ``B.1`` and ``C.1``: one fork of two new ids; ``A.1`` and ``D.1`` merge into ``B.1``.

    Fails if a fork counts events instead of distinct new stable ids, if births and retirements are events, or if the
    groups are not shared by the events of one id at one step.
    """
    events = sorted(graph.gene_events("A.1"))
    assert [(e.old, e.new, e.old_release, e.new_release, e.score) for e in events] == [
        ("A.1", "B.1", 4, 5, 0.9),
        ("A.1", "C.1", 4, 5, 0.1),
    ]
    assert events[0].fork == events[1].fork and {e.fork_size for e in events} == {2}
    to_b = {(e.old, e.merge_size) for e in graph.gene_events("B.1", reverse=True)}
    assert to_b == {("A.1", 2), ("D.1", 2)}
    assert {e.merge for e in graph.gene_events("B.1", reverse=True)} == {events[0].merge}
    assert events[1].merge_size == 1  # C.1 is entered by A.1 alone
    assert all(isinstance(e, Event) for e in events)


def test_a_change_of_version_and_a_scored_self_event_are_events_the_last_self_loop_is_not(graph):
    """``X.1`` to ``X.2`` (score 0.7) and ``G.1`` to itself at 6 are events; ``G.1``'s self-loop of the last release is not.

    Fails if a change of version or a self event is left out of the groups (they name the id itself among the new
    ids), or if the self-loop of the last release, which records no event, is read as one.
    """
    (version,) = graph.gene_events("X.1")
    assert (version.new, version.old_release, version.score, version.fork_size) == ("X.2", 3, 0.7, 1)
    assert [(e.new, e.old_release, e.new_release, e.score) for e in graph.gene_events("G.1")] == [("G.1", 6, 7, 0.95)]
    assert graph.gene_events("B.1") == ()  # alive at the last release: its self-loop is no event
    assert graph.gene_events("A.Void") == () and graph.gene_events("FOO") == ()
    with pytest.raises(UnknownIdentifierError):
        graph.gene_events("NOSUCH.1")


def test_groups_are_numbered_by_stable_id_and_release_step(graph):
    """Group numbers ascend with (the old stable id, the release step), as the file's order says.

    Fails if groups are numbered in the order of the edges or of the node numbers of an unsorted graph.
    """
    store = graph._frozen()
    groups = graph._gene_groups()
    keyed = {}
    for edge in np.flatnonzero(store.e_kind == 0).tolist():
        ref = int(store.e_ref[edge])
        if groups.fork[ref] >= 0:
            old = ids.split(store.names[int(store.e_src[edge])])[0]
            keyed[(old, int(store.h_old[ref]))] = int(groups.fork[ref])
    assert [keyed[k] for k in sorted(keyed)] == list(range(len(keyed)))
    assert sorted(keyed) == [("A", 4), ("D", 4), ("G", 6), ("X", 3)]


# ----------------------------------------------------------------------------- parts and their holders


def test_a_part_whose_id_changes_has_its_events_and_its_new_holder(graph):
    """``T1.1`` leads at 4 to ``T2.1`` (0.8) and ``T3.1`` (0.2): one fork of two; ``T2`` is held by ``B.1`` at 5.

    Fails if part events are folded onto genes, if a fork of parts is not shared, or if the walk backwards misses them.
    """
    forward = graph.part_events("T1.1")
    assert [(e.new, e.old_release, e.new_release, e.score, e.fork_size) for e in forward] == [
        ("T2.1", 4, 5, 0.8, 2),
        ("T3.1", 4, 5, 0.2, 2),
    ]
    assert forward[0].fork == forward[1].fork
    (back,) = graph.part_events("T2.1", reverse=True)
    assert (back.old, back.new, back.merge_size) == ("T1.1", "T2.1", 1)
    assert graph.part_events("T9.1") == ()
    assert (
        graph.part_events("T1.1", form="transcript") == forward and graph.part_events("T1.1", form="translation") == ()
    )
    assert graph.holders_of_part("T2", 6) == (Holder("B.1", "T2.1", None, None, False),)
    assert graph.holders_of_part("T1", 6) == () and graph.versions_at("T1", 4) == ("T1.1",)
    assert graph.versions_at("T1", 5) == () and graph.versions_at("NOSUCH", 5) == ()


def test_a_transcript_kept_under_another_gene_is_held_by_the_gene_of_each_release(graph):
    """``T9.1`` belongs to ``D.1`` at 1 to 4 and to ``B.1`` at 5 to 9: its holder is read at the release asked.

    Fails if the holder is the first gene met (``D.1`` at every release) or the last.
    """
    assert graph.holders_of_part("T9", 3) == (Holder("D.1", "T9.1", None, None, False),)
    assert graph.holders_of_part("T9", 7) == (Holder("B.1", "T9.1", None, None, False),)
    assert graph.parts_of("B.1", 7) == ("T2.1", "T9.1") and graph.parts_of("D.1", 7) == ()


def test_a_translation_stands_for_its_transcript(graph):
    """``P1.1`` is held by ``A.1`` through ``T1.1``, at the releases at which both memberships count.

    Fails if a translation's holder names no transcript, or counts releases of one membership alone.
    """
    assert graph.holders_of_part("P1", 2) == (Holder("A.1", "P1.1", "T1.1", None, False),)
    assert graph.holders_of_part("P1", 5) == ()
    assert graph.parts_of("A.1", 2, "translation") == ("P1.1",) and graph.parts_of("A.1", 2) == ("T1.1",)
    with pytest.raises(InvalidArgumentError):
        graph.parts_of("A.1", 2, "gene")


def test_genes_are_listed_by_their_history(graph):
    """A gene version is listed at the releases its history gives; births and retirements are no versions."""
    assert graph.versions_at("X", 3) == ("X.1",) and graph.versions_at("X", 4) == ("X.2",)
    assert graph.versions_at("A", 5) == ()


# ----------------------------------------------------------------------------- records of other databases


def test_a_record_that_is_one_genes_own_and_anothers_not(graph):
    """``HGNC:1`` is ``A.1``'s own and attached to a transcript of ``D.1``: own for one, held by both.

    Fails if the own bit is the attachment's, or if the level of the attachment is lost (``D.1`` holds it through
    ``T9.1``).
    """
    assert graph.keys_of("A.1", 2) == (HGNC1,) and graph.keys_of("D.1", 2) == ()
    assert graph.keys_of("D.1", 2, own=False) == (HGNC1,)
    assert graph.holders_of_key(HGNC1, 2) == (
        Holder("A.1", "HGNC:1", "A.1", "HGNC", True),
        Holder("D.1", "HGNC:1", "T9.1", "HGNC", False),
    )
    assert graph.holders_of_key(HGNC1, 2, own=True) == (Holder("A.1", "HGNC:1", "A.1", "HGNC", True),)
    assert graph.holders_of_key(HGNC1, 6) == () and graph.holders_of_key(RecordKey("MGI", "HGNC:1"), 2) == ()
    assert graph.key_releases(HGNC1) == ReleaseSet.of(EARLY) == graph.key_releases(HGNC1, own=True)
    assert graph.key_releases(RecordKey("HGNC", "NOSUCH")) == ReleaseSet.of(())


def test_a_label_with_two_meanings(graph):
    """``FOO`` shares its row with ``HGNC:1`` at 1 to 4 and with ``HGNC:2`` at 5 to 9: two meanings, numbered by time.

    Fails if a label's record is read at another release than asked, or if the meanings are numbered in the order they
    were given.
    """
    assert graph.record_of_label("FOO", 3) == (HGNC1,) and graph.record_of_label("FOO", 6) == (HGNC2,)
    assert graph.record_of_label("FOO", 3, "HGNC Symbol") == (HGNC1,)
    assert graph.record_of_label("FOO", 3, "MGI Symbol") == () and graph.record_of_label("NOSUCH", 3) == ()
    assert graph.labels_of_record(HGNC2, 6) == (("FOO", "HGNC Symbol"),) and graph.labels_of_record(HGNC2, 3) == ()
    assert graph.meanings("FOO") == (
        Meaning(0, "HGNC Symbol", HGNC1, None, ReleaseSet.of(EARLY)),
        Meaning(1, "HGNC Symbol", HGNC2, None, ReleaseSet.of(LATE)),
    )
    assert graph.meanings("BAR") == (Meaning(0, "Clone_based_ensembl_gene", None, "C", ReleaseSet.of(LATE)),)
    assert graph.meanings("FOO", "MGI Symbol") == () and graph.meanings("NOSUCH") == ()


def test_the_authorities_statements_both_ways(graph):
    """A statement is read from the node it is about, or (``reverse``) from the node it names."""
    assert graph.authority_links("FOO") == (AuthorityLink("HGNC", "approved_symbol", "HGNC:1", 20260101),)
    assert graph.authority_links("HGNC:1") == (AuthorityLink("HGNC", "withdrawn", None, 20260201),)
    assert graph.authority_links("B", reverse=True) == (
        AuthorityLink("HGNC", "pairs_with_ensembl", "HGNC:2", 20260101),
    )
    assert graph.authority_links("FOO", relation="alias") == ()
    with pytest.raises(InvalidArgumentError):
        graph.authority_links("FOO", relation="no_such_relation")


# ----------------------------------------------------------------------------- places


def test_identical_and_carried_places(graph):
    """``A.1``'s place carried onto 38 is identical to ``B.1``'s; each is found at the release of its own place.

    Fails if a carried place is read at the releases of the later assembly, if strands are not told apart, or if
    overlap is taken for identity.
    """
    assert graph.genes_at_place(38, "1", 1, 5000, 6000, 3) == ("A.1",)
    assert graph.genes_at_place(38, "1", 1, 5000, 6000, 6) == ("B.1",)
    assert graph.genes_at_place(38, "1", -1, 5000, 6000, 6) == ("G.1",)
    assert (
        graph.genes_at_place(38, "1", 1, 5000, 6001, 6) == () and graph.genes_at_place(38, "2", 1, 5000, 6000, 6) == ()
    )
    assert graph.genes_overlapping(38, "1", 1, 5900, 5950, 6) == ("B.1", "C.1")
    assert graph.genes_overlapping(38, "1", 1, 6400, 9000, 6) == ("C.1",)
    assert graph.genes_overlapping(37, "1", 1, 1950, 1960, 2) == ("A.1", "D.1")
    assert graph.genes_overlapping(37, "1", 1, 1950, 1960, 6) == ()


def test_the_class_of_place_between_two_genes(graph):
    """Identical through the chain, half, overlap; apart on the other strand; nothing where a gene has no place."""
    assert graph.place_class("A.1", 4, "B.1", 5) == "identical"
    assert graph.place_class("A.1", 4, "C.1", 5) == "half"
    assert graph.place_class("A.1", 3, "D.1", 3) == "overlap"
    assert graph.place_class("B.1", 6, "G.1", 6) == "apart"
    assert graph.place_class("A.1", 6, "B.1", 6) is None


def test_two_places_on_assemblies_that_no_mapping_joins_are_not_compared():
    """Two genes on two assemblies without a chain between them: nothing compares them (``None``), not ``apart``."""
    from tests.unit.test_track import GraphBuilder

    builder = GraphBuilder(range(1, 10), assembly_of={r: 37 if r <= 4 else 38 for r in range(1, 10)})
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.place("A.1", "1", 100, 200, 1, range(1, 5)).place("B.1", "1", 100, 200, 1, range(5, 10))
    builder.place("C.1", "1", 5000, 6000, 1, range(5, 10))
    builder.track()
    graph = builder.graph
    assert graph.place_class("A.1", 2, "B.1", 9) is None
    assert graph.place_class("B.1", 9, "C.1", 9) == "apart"


def test_a_release_that_is_not_the_graphs_is_refused(graph):
    """Every look-up that takes a release refuses one the graph does not hold: absence is never read from a mistake."""
    from idtrack.errors import UnknownReleaseError

    calls = [
        lambda r: graph.versions_at("T1", r),
        lambda r: graph.parts_of("A.1", r),
        lambda r: graph.holders_of_part("T2", r),
        lambda r: graph.keys_of("A.1", r),
        lambda r: graph.holders_of_key(RecordKey("HGNC", "NOSUCH"), r),
        lambda r: graph.record_of_label("NOSUCH", r),
        lambda r: graph.labels_of_record(RecordKey("HGNC", "NOSUCH"), r),
        lambda r: graph.genes_at_place(38, "1", 1, 5000, 6000, r),
        lambda r: graph.genes_overlapping(38, "1", 1, 5000, 6000, r),
        lambda r: graph.place_class("A.1", r, "B.1", 5),
        lambda r: graph.assembly_relation(r, 5),
    ]
    for call in calls:
        with pytest.raises(UnknownReleaseError):
            call(999)


def test_a_place_outside_the_reference_sequence_is_compared_only_on_its_own_region():
    """A gene on a patch is compared only with places on its own region.

    P lies on a patch, B on chromosome 1 and C elsewhere on the patch: P and B are not compared (``None``), P and C are,
    and lie apart; two genes on the reference sequence on two chromosomes lie apart.
    """
    from tests.unit.test_track import GraphBuilder

    builder = GraphBuilder(range(1, 10))
    builder.gene("P", [(1, 1, 9)]).gene("B", [(1, 1, 9)]).gene("C", [(1, 1, 9)]).gene("D", [(1, 1, 9)])
    builder.place("P.1", "PATCH_1", 100, 200, 1, range(1, 10)).place("C.1", "PATCH_1", 5000, 6000, 1, range(1, 10))
    builder.place("B.1", "1", 100, 200, 1, range(1, 10)).place("D.1", "2", 100, 200, 1, range(1, 10))
    builder.outside("P.1", range(1, 10)).outside("C.1", range(1, 10))
    builder.track()
    graph = builder.graph
    assert graph.place_class("P.1", 5, "B.1", 5) is None
    assert graph.place_class("P.1", 5, "C.1", 5) == "apart"
    assert graph.place_class("B.1", 5, "D.1", 5) == "apart"


def test_the_place_index_follows_the_tables_it_was_made_of(graph):
    """An index made of other tables is made again (a graph made in memory may be given its places after it froze)."""
    store = graph._frozen()
    index = store.place_index()
    assert store.place_index() is index and index.of(store.places, store.carried)


def test_assembly_relations_follow_the_mappings_ensembl_publishes():
    """``chain`` through a published mapping, directly or through the assembly between; ``none`` otherwise."""
    both = {"a": {"from": 36, "to": 37}, "b": {"from": 37, "to": 38}}
    serving = {1: 36, 2: 36, 3: 37, 4: 38, 5: 38}
    assert _assembly_relations(serving, both) == {(36, 37): "chain", (36, 38): "chain", (37, 38): "chain"}
    later = {"b": {"from": 37, "to": 38}}
    assert _assembly_relations(serving, later) == {(36, 37): "none", (36, 38): "none", (37, 38): "chain"}
    assert _assembly_relations(serving, {}) == {(36, 37): "none", (36, 38): "none", (37, 38): "none"}


def test_assembly_relation_of_two_releases(graph):
    """One assembly serves both releases: ``same``; two without a mapping (a graph made in memory has none): ``none``."""
    assert graph.assembly_relation(5, 9) == "same" and graph.assembly_relation(9, 2) == "none"
    with pytest.raises(Exception, match="not one of the graph"):
        graph.assembly_relation(5, 99)


def test_the_record_states_each_databases_spellings_and_scheme():
    """A database's identifier schemes state its spellings with their counts and its scheme; an entry lacking one is refused."""
    from idtrack.graph.record import _schemes

    spelling = {
        "form": "#", "affix": "C:", "side": "prefix", "canonical_form": "C:#", "older": 75, "newer": 76,
        "links_leaving": 20, "links_moved": 19, "links_arriving": 20, "share": 0.95, "joined": True,
    }  # fmt: skip
    entry = {"forms": {"C:#": 20}, "embeds": [], "spellings": [spelling], "scheme": "C:#"}
    assert _schemes({"C": entry}) == {"C": entry}
    unmeasured = {**spelling, "affix": None, "side": None, "joined": False}
    assert _schemes({"C": {**entry, "spellings": [unmeasured]}})["C"]["spellings"] == [unmeasured]
    for broken in ({k: v for k, v in entry.items() if k != "scheme"}, {**entry, "spellings": [{**spelling, "side": "x"}]},
                   {**entry, "spellings": [{k: v for k, v in spelling.items() if k != "links_moved"}]}):  # fmt: skip
        with pytest.raises(ValueError):
            _schemes({"C": broken})


def test_a_node_that_carries_no_link_is_no_identifier():
    """A record's key that only the key tables name is read as no identifier; a key that is also a link's is that id.

    ``HGNC:9`` is a node of the graph that carries no link (as the records of the records class are); ``HGNC:1`` is a
    record whose string is also an identifier of a link. Fails if a reading of a string sees a node without links: by
    its exact name, without letter case, with separators folded, in the listing of a string's candidates.
    """
    w = _Writer()
    w.gene("A", [(1, 1, 9)]).xref("HGNC:1", "A.1", "HGNC", list(range(1, 10)))
    w.graph.add_node("HGNC:9", node_type=ids.EXTERNAL)
    w.graph.add_node("HGNC_8", node_type=ids.EXTERNAL)
    graph = w.graph.freeze()
    store = graph._frozen()
    assert "HGNC:9" in store.index and not store.is_identifier(store.index["HGNC:9"])
    for text in ("HGNC:9", "hgnc:9", "HGNC-8", "HGNC.8"):
        assert graph.resolve_name(text) == (None, None) and not graph.readings(text).taken, text
        assert graph.name_candidates(text) == (), text
    assert graph.resolve_name("HGNC:1") == ("HGNC:1", "exact") and graph.resolve_name("hgnc:1") == ("HGNC:1", "case")
    assert graph.name_candidates("HGNC:1") == ("HGNC:1",)


# ----------------------------------------------------------------------------- the order and types of the tables


@pytest.mark.parametrize(
    "make",
    [
        lambda: _PartHolders(np.array([2, 1]), np.array([0, 0]), np.array([-1, -1]), np.ones((2, 1), np.uint64)),
        lambda: _PartHolders(np.array([1]), np.array([0]), np.array([-1]), np.zeros((1, 1), np.uint64)),
        lambda: _PartHolders(np.array([1]), np.array([0]), np.array([-1]), np.ones((1, 1), np.int64)),
        lambda: _KeyHolders(*(np.array([1]),) * 4, np.ones((1, 1), np.uint64), np.full((1, 1), 2, np.uint64), ["a", "b"]),
        lambda: _KeyLabels(np.array([1]), np.array([0]), np.array([2]), np.array([5]), np.ones((1, 1), np.uint64), ["a"]),
        lambda: _Meanings(
            np.array([1, 1]), np.array([0, 0]), np.array([3, 4]), np.array([0, 0]), np.array([-1, -1]),
            np.array([[4], [2]], np.uint64), ["a"],
        ),  # fmt: skip
        lambda: _Meanings(
            np.array([1]), np.array([0]), np.array([3]), np.array([-1]), np.array([-1]), np.ones((1, 1), np.uint64), ["a"]
        ),
        lambda: _EventGroups(np.array([0, 2, -1]), np.array([1, 1, 1]), np.array([0, 1, -1]), np.array([1, 1])),
        lambda: _EventGroups(np.array([0, -1]), np.array([1]), np.array([-1, 0]), np.array([1])),
        lambda: _PartEvents(
            *(np.array([1, 1]),) * 2, np.array([4, 4]), np.array([5, 5]), np.zeros(2, np.int8), np.zeros(2),
            *(np.array([0, 0]), np.array([1])) * 2,
        ),  # fmt: skip
        lambda: _AuthorityLinks(
            np.array([2, 1]), np.array([-1, -1]), np.array([0, 0]), np.array([0, 0]), np.array([1, 1]), ["HGNC"], 3
        ),
        lambda: _GeneFacts(
            np.array([5, 3]), *(np.zeros((2, 1), np.uint64),) * 2, np.zeros(2), *(np.zeros(0),) * 7,
            np.zeros((0, 1), np.uint64), *(np.zeros(0),) * 5, [],
        ),  # fmt: skip
    ],
    ids=[
        "holders out of order",
        "a holder at no release",
        "masks that are not words",
        "own outside the releases held",
        "a database code the graph does not list",
        "meanings out of the order of their first release",
        "a record without its database",
        "groups with a gap",
        "an event in a fork and in no merge",
        "the same part event twice",
        "statements out of order",
        "facts out of order",
    ],
)
def test_a_table_out_of_order_or_of_another_type_is_refused(make):
    """Every table checks its order, dtypes and codes when it is made, so that a file holding such a table is refused."""
    with pytest.raises(IntegrityError):
        make()


def test_check_tables_refuses_a_node_of_another_type(graph):
    """A holder row whose gene is a transcript is refused (``check_tables``, run at every load)."""
    store = graph._frozen()
    good = store.part_holders
    try:
        n = store.index
        store.part_holders = _PartHolders.of({(n["T1.1"], n["T2.1"], -1): 2})
        with pytest.raises(IntegrityError, match="another type"):
            store.check_tables()
    finally:
        store.part_holders = good


def test_check_tables_refuses_a_table_of_another_width(graph):
    """Every mask of a graph's evidence has the graph's one width; a table of another is refused at load."""
    store = graph._frozen()
    good = store.part_holders
    try:
        words = good.masks.shape[1]
        store.check_tables(words)
        store.part_holders = _PartHolders(good.part, good.gene, good.via, np.pad(good.masks, ((0, 0), (0, 1))))
        store.check_tables()
        with pytest.raises(IntegrityError, match="words"):
            store.check_tables(words)
    finally:
        store.part_holders = good


# ----------------------------------------------------------------------------- the census


@pytest.fixture(scope="module")
def retired() -> TheGraph:
    """Six ids that the snapshot 9 no longer lists, one per pattern, beside the genes that live at 9.

    ``R1`` (1 to 4) has an event to ``B.1``; ``R2``'s transcript ``T2.1`` is held by ``K.1`` at 5 to 9; ``R3``'s place on
    37, carried onto 38, is identical to ``P.1``'s; ``R4``'s own record ``HGNC:4`` is ``Q.1``'s own at 9; ``R5`` has
    nothing; ``R6`` (5 to 8, on 38) lies where ``S.1`` lies at 9.
    """
    w = _Writer()
    for name in ("R1", "R2", "R3", "R4", "R5"):
        w.gene(name, [(1, 1, 4)])
    w.gene("R6", [(1, 5, 8)])
    for name in ("B", "K", "P", "Q"):
        w.gene(name, [(1, 5, 9)])
    w.gene("S", [(1, 9, 9)])
    w.event("R1.1", "B.1", 4, 0.9)
    w.transcript("T2.1", "R2.1", EARLY).transcript("T2.1", "K.1", LATE)
    w.xref("HGNC:4", "R4.1", "HGNC", EARLY).xref("HGNC:4", "Q.1", "HGNC", LATE)
    graph = w.graph.freeze()
    store = graph._frozen()
    n = store.index
    store.key_holders = _KeyHolders.of(
        {
            (n["HGNC:4"], "HGNC", n["R4.1"], n["R4.1"]): (mask(EARLY), mask(EARLY)),
            (n["HGNC:4"], "HGNC", n["Q.1"], n["Q.1"]): (mask(LATE), mask(LATE)),
        },
        ["HGNC"],
    )
    store.places = _Places.of(
        {
            (n["R3.1"], 37, "1", 100, 200, 1, genes_rule.CHROMOSOME): mask(EARLY),
            (n["P.1"], 38, "1", 1100, 1200, 1, genes_rule.CHROMOSOME): mask(LATE),
            (n["R6.1"], 38, "2", 500, 900, -1, genes_rule.CHROMOSOME): mask(range(5, 9)),
            (n["S.1"], 38, "2", 500, 900, -1, genes_rule.CHROMOSOME): mask([9]),
        }
    )
    store.carried = _Places.of({(n["R3.1"], 38, "1", 1100, 1200, 1, genes_rule.CHROMOSOME): mask(EARLY)})
    return graph


def test_the_census_counts_each_kind_where_it_can_speak(retired):
    """The census of six retired ids, counted by hand: one pattern each, by the relation of their assemblies.

    Fails if an id the snapshot lists is counted, if a kind is read at the id's last release instead of the snapshot
    (or the reverse), or if the relation of the assemblies is that of the snapshot to itself.
    """
    assert census.census(retired) == {
        "retired": 6,
        "relations": {
            "same": {"ids": 1, "patterns": {"0010": 1}},
            "chain": {"ids": 0, "patterns": {}},
            "none": {"ids": 5, "patterns": {"0000": 1, "0001": 1, "0010": 1, "0100": 1, "1000": 1}},
        },
    }
    assert census.pattern(retired, ["B.1"], 9) is None


# ----------------------------------------------------------------------------- the graphs of the cut real tables


@pytest.fixture(scope="module", params=["sus_scrofa", "homo_sapiens"])
def world(real_world, request):
    """The graph of a real organism built from its cut tables, loaded from its file."""
    return real_world(request.param)


def file_of(world) -> str:
    """The graph file of a real world."""
    (path,) = glob.glob(os.path.join(world.repository, "graph_*.npz"))
    return path


def test_the_holders_of_every_part_are_ensembls_own_at_every_release(world):
    """Every transcript and translation of every release's tables is held by its gene, through its transcript.

    Read from Ensembl's id tables of the release (the gene of a transcript, the transcript of a translation), apart
    from the relation tables the build reads. Fails if a membership is counted on an assembly that does not serve the
    release, or a translation's holder misses its transcript.
    """
    graph = world.api.graph
    for release, assembly in sorted(world.backbone.items()):
        ensembl = world.ensembl
        genes = ensembl._ids(assembly, release, "gene")[["gene_id", "stable_id", "version"]]
        gene_of = {g: ids.join(s, v) for g, s, v in zip(genes["gene_id"], genes["stable_id"], genes["version"])}
        transcripts = ensembl._ids(assembly, release, "transcript")
        transcript_of = {}
        expected: dict[str, set[Holder]] = {}
        for t, s, v, g in zip(
            transcripts["transcript_id"], transcripts["stable_id"], transcripts["version"], transcripts["gene_id"]
        ):
            transcript_of[t] = (ids.join(s, v), gene_of[g])
            expected.setdefault(s, set()).add(Holder(gene_of[g], ids.join(s, v), None, None, False))
        translations = ensembl._ids(assembly, release, "translation")
        for t, s, v in zip(translations["transcript_id"], translations["stable_id"], translations["version"]):
            via, gene = transcript_of[t]
            expected.setdefault(s, set()).add(Holder(gene, ids.join(s, v), via, None, False))
        found = {stable_id: set(graph.holders_of_part(stable_id, release)) for stable_id in expected}
        assert found == expected, release


def test_the_stored_groups_holders_and_facts_are_those_of_a_second_reading(world):
    """The tables stored in the file are those that the graph's other content gives, read a second way.

    The fork groups from every gene's history edges (:py:meth:`idtrack.TheGraph.history_edges`), the holders of the
    parts from the cross-reference edges of each part (:py:meth:`idtrack.TheGraph.xref_edges`), and the facts of every
    gene from the one rule (:py:func:`idtrack.graph.derive.gene_fact_maps`).
    """
    graph = TheGraph.load(file_of(world))
    store = graph._frozen()
    # the forks: (old stable id, step) -> the distinct new stable ids, from the history edges of every gene version
    forks: dict[tuple[str, int], set[str]] = {}
    for name in graph.nodes:
        if graph.node_type(name) != "ensembl_gene" or ids.split(name)[1] in ids.SENTINEL_VERSIONS:
            continue
        for edge in graph.history_edges(name):
            if edge.new_release != float("inf") and ids.split(edge.node)[1] not in ids.SENTINEL_VERSIONS:
                forks.setdefault((ids.split(name)[0], edge.old_release), set()).add(ids.split(edge.node)[0])
    stored = {}
    for name in graph.nodes:
        if graph.node_type(name) == "ensembl_gene":
            for event in graph.gene_events(name):
                stored[(ids.split(event.old)[0], event.old_release)] = event.fork_size
    assert stored == {key: len(new) for key, new in forks.items()}
    # the holders: per part, the gene edges counted on the serving assembly
    line = graph.serving_line
    holders = store.part_holders
    for j in range(0, len(holders), max(1, len(holders) // 2000)):
        part, gene, via = (
            store.names[int(c[j])] if c[j] >= 0 else None for c in (holders.part, holders.gene, holders.via)
        )
        if via is None:
            connection = graph.connection(part, gene)
            assert connection is not None
            assert ReleaseSet.from_mask(
                int(sum(int(w) << (64 * k) for k, w in enumerate(holders.masks[j])))
            ) == ReleaseSet.from_mask(
                sum(
                    r.mask & line.get(a, ReleaseSet.of(())).mask
                    for db, a, r in connection.items
                    if db == "ensembl_transcript"
                )
            )
        else:
            assert graph.connection(part, via) is not None and graph.connection(via, gene) is not None
    # the facts
    facts, joined = derive.gene_fact_maps(graph)
    stored_facts, stored_joined = graph._gene_fact_maps()
    assert dict(stored_facts) == facts and dict(stored_joined) == joined


def test_a_file_saved_and_loaded_holds_every_table_as_it_was(world, tmp_path):
    """Every table of the evidence, filled with rows of the graph's own nodes, is the same after a save and a load.

    Fails if a member is written or read in another dtype, order or shape, or if a table is left out of the file.
    """
    graph = TheGraph.load(file_of(world))
    store = graph._frozen()
    names = store.names
    of_type = {
        t: [i for i in range(store.n) if store.node_type(i) == t]
        for t in ("ensembl_gene", "ensembl_transcript", "external", "base_ensembl_gene")
    }
    genes_, parts, externals, bases = (
        of_type[t] for t in ("ensembl_gene", "ensembl_transcript", "external", "base_ensembl_gene")
    )
    genes_ = [g for g in genes_ if ids.split(names[g])[1] not in ids.SENTINEL_VERSIONS]
    databases = ["EntrezGene", "HGNC", "HGNC Symbol"]
    store.part_events = _PartEvents.of(
        [
            (parts[0], parts[1], 80, 81, 0, 0.5),
            (parts[0], parts[2], 80, 81, 0, float("nan")),
            (parts[3], parts[1], 90, 91, 0, 1.0),
        ],
        ranks(graph, [names[p] for p in parts[:4]]),
    )
    store.key_labels = _KeyLabels.of({(externals[0], "HGNC Symbol", externals[1], "HGNC"): mask([100, 101])}, databases)
    store.key_holders = _KeyHolders.of(
        {(externals[1], "HGNC", genes_[0], genes_[0]): (mask([100, 101, 115]), mask([101])),
         (externals[2], "EntrezGene", parts[0], genes_[1]): (mask([60]), 0)},
        databases,
    )  # fmt: skip
    store.meanings = _Meanings.of(
        [
            (externals[0], "HGNC Symbol", externals[1], "HGNC", -1, mask([100, 101])),
            (externals[0], "EntrezGene", -1, None, bases[0], mask([70])),
        ],
        databases,
    )
    store.authority = _AuthorityLinks.of(
        [(externals[0], bases[0], "HGNC", 8, 20261119)], ["HGNC"], len(AUTHORITY_RELATIONS)
    )
    path = str(tmp_path / os.path.basename(file_of(world)))
    graph.save(path)
    loaded = TheGraph.load(path)
    for table in (
        "gene_groups",
        "part_events",
        "part_holders",
        "key_labels",
        "key_holders",
        "meanings",
        "authority",
        "gene_facts",
    ):
        assert getattr(loaded._store, table).digest_bytes() == getattr(store, table).digest_bytes(), table
    assert loaded._store.key_databases == databases and loaded.record == graph.record
    assert loaded.part_events(names[parts[0]])[1].score is None


def test_a_file_whose_table_is_of_another_type_or_incomplete_is_refused(world, tmp_path):
    """A member of the evidence of another dtype, or one member missing, is no graph file of this format."""
    with np.load(file_of(world), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    assert set(_EVIDENCE_MEMBERS) <= set(arrays)
    for name, changed in (("hp_part", arrays["hp_part"].astype(np.int64)), ("facts_flags", None)):
        broken = dict(arrays)
        if changed is None:
            del broken[name]
        else:
            broken[name] = changed
        path = str(tmp_path / f"graph_{name}.npz")
        with open(path, "wb") as handle:
            np.savez(handle, **broken)
        with pytest.raises(GraphFileError, match="does not hold what a graph file"):
            TheGraph.load(path)


def test_a_file_without_the_tables_of_the_evidence_is_refused(world, tmp_path):
    """A file without the members of the evidence is no graph file of this format."""
    with np.load(file_of(world), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files if name not in _EVIDENCE_MEMBERS}
    path = str(tmp_path / "graph_without_evidence.npz")
    with open(path, "wb") as handle:
        np.savez(handle, **arrays)
    with pytest.raises(GraphFileError):
        TheGraph.load(path)


def test_the_census_of_a_real_graph_counts_every_retired_id_once(world):
    """The census counts each gene stable id the snapshot no longer lists once, under the relation of its assemblies."""
    graph = world.api.graph
    counted = census.census(graph)
    versions = [
        name
        for name in graph.nodes
        if graph.node_type(name) == "ensembl_gene" and ids.split(name)[1] not in ids.SENTINEL_VERSIONS
    ]
    listed = {ids.split(name)[0] for name in versions if graph.is_active(name, graph.snapshot_release)}
    every = {ids.split(name)[0] for name in versions}
    assert counted["retired"] == len(every - listed) == sum(r["ids"] for r in counted["relations"].values())
    assert all(sum(r["patterns"].values()) == r["ids"] for r in counted["relations"].values())


def test_the_records_nodes_of_a_real_graph_are_no_identifiers(world):
    """Every external node of the cut graph that carries no link is read as nothing, in its spelling and in lower case."""
    graph = world.api.graph
    store = graph._frozen()
    alone = [store.names[i] for i in range(store.n) if not store.is_identifier(i)]
    assert alone, "the records of the records class give nodes without links"
    for name in alone:
        assert graph.resolve_name(name) == (None, None) and graph.resolve_name(name.lower()) == (None, None), name
