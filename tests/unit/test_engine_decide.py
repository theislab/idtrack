"""The rules that decide an answer from the statements (:py:mod:`idtrack.engine.decide`): rules A to K.

Graphs written by hand (releases 1 to 9, one assembly unless a test says otherwise), with places, transcripts and
records of other databases where a rule needs them. Each test is named for the rule it proves and says the plausible
wrong version it fails under; the designs' worked cases are among them as shapes (the copy at the old place, the gene
nested in another, the id kept while its content moved), never as named genes.
"""

from __future__ import annotations

import pytest

from idtrack import API
from idtrack.engine import decide, defaults
from idtrack.graph import RecordKey
from idtrack.graph.store import _KeyHolders
from tests.unit.test_track import GraphBuilder, genes

ALL = range(1, 10)
EARLY, LATE = range(1, 5), range(5, 10)


def mask(releases) -> int:
    """The bit mask of releases."""
    return sum(1 << r for r in releases)


def split_at_places(content_to: str | None = None) -> GraphBuilder:
    """A (1-4) splits at 4 into B and C (equal scores); B lies where A lay, C elsewhere; A's transcript may go along."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("B.1", "1", 100, 190, 1, LATE)
    builder.place("C.1", "1", 5000, 6000, 1, LATE)
    if content_to is not None:
        builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", content_to, LATE)
    return builder


def test_rule_a_the_record_speaks_first():
    """Where the record names one gene, it is the answer, whatever a lower kind names (the content here).

    Fails where the content, which names another gene, is read first.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).event("A.1", "B.1", 4, 0.9)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
    result = builder.track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["B.1"], "record")
    assert result.agreement == "contested" and result.origins_against == ("mapping",)
    assert ("contested", ("C.1",)) in result.rules  # rule C: the dissent changes nothing and is said


def test_rule_b_the_content_separates_the_record_s_genes():
    """The record names B and C, both apart from A's place; the content names C alone of them: C, by the content.

    Fails where a split's branches stay a tie although the transcripts went to one of them.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
    result = builder.track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["C.1"], "content")
    assert ("fork_separated", ("C.1",)) in result.rules


def test_rule_b_the_nearest_place_separates_where_the_content_is_silent():
    """The copy at the old place: B half-covers A's place, C lies apart; no transcript: B, decided by the place.

    Fails where Ensembl's equal scores leave a tie, or where the nearer class names a gene the record did not.
    """
    result = split_at_places().track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["B.1"], "place")
    nearest = {row.gene: row.place for row in result.evidence if row.kind == "nearest_place"}
    assert nearest == {"B.1": "half"}


def test_rule_b_content_and_place_naming_two_genes_are_a_tie(monkeypatch):
    """The content names C, the nearest place B: by default the two tie; the comparison T3 may let content decide.

    Fails where either kind silently wins over the other.
    """
    builder = split_at_places(content_to="C.1")
    result = builder.track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["B.1", "C.1"], "tie")
    monkeypatch.setattr(defaults, "WHERE_CONTENT_AND_PLACE_DIFFER", "content")
    assert genes(builder.track().convert("A.1", from_release=2), best=True) == ["C.1"]


def test_rule_a_identical_place_answers_where_record_and_content_are_silent():
    """A retired without a successor; B lies at A's identical place: B, decided by the place.

    Fails where the identical place is not asked before a shared identifier, or where an overlap is enough.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("H", [(1, 1, 9)])
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("B.1", "1", 100, 200, 1, LATE)
    builder.place("H.1", "1", 50, 900, 1, ALL)  # a host gene that contains A's place
    result = builder.track().convert("A.1", from_release=2, explain=True)
    assert (genes(result, best=True), result.decided_by) == (["B.1"], "place")
    # rule F: containing names no gene; the host is a candidate whose row does not vote
    assert genes(result) == ["B.1", "H.1"]
    assert [(r.kind, r.votes) for r in result.evidence if r.gene == "H.1"] == [("part", False)]
    assert [result.path.steps[i].kind for i in result.candidates[0].path] == ["same_coordinates"]


def test_rule_f_a_gene_that_only_contains_the_place_is_never_the_answer():
    """A retired without a successor and only a host gene contains its place: nothing (rule J), not the host.

    Fails where an overlap or containment answers.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("H", [(1, 1, 9)])
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("H.1", "1", 50, 900, 1, ALL)
    result = builder.track().convert("A.1", from_release=2)
    assert result.candidates == () and result.reason == "no_path_to_target"


def test_rule_k_inference_off_asks_record_and_content_only():
    """Without inference the identical place is not asked: the retired gene of the test above has no answer."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)])
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("B.1", "1", 100, 200, 1, LATE)
    track = builder.track()
    assert genes(track.convert("A.1", from_release=2), best=True) == ["B.1"]
    assert track.convert("A.1", from_release=2, inference=False).candidates == ()


def kept_id_content_moved() -> GraphBuilder:
    """A lives throughout; of its three transcripts of release 2, two belong to B from 5, one stays."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 5, 9)])
    for name, later in (("T1.1", "B.1"), ("T2.1", "B.1"), ("T3.1", "A.1")):
        builder.transcript(name, "A.1", EARLY).transcript(name, later, LATE)
    return builder


def test_rule_d1_is_a_note_by_default_and_the_answer_only_where_in_force(monkeypatch):
    """The id kept while its content moved: the record's own id stands with the note; D1 in force answers B.

    Fails where the record's answer departs silently, or where the content overrides the record by default.
    """
    builder = kept_id_content_moved()
    builder.track()
    api = API(builder.graph)
    result = api.convert("A.1", from_release=2)
    assert (result.genes, result.decided_by, result.record_answer) == (("A.1",), "record", ("A.1",))
    assert "id_kept_content_moved" in result.note_codes() and result.agreement == "contested"
    monkeypatch.setattr(defaults, "D1_ANSWERS", True)
    moved = API(builder.graph).convert("A.1", from_release=2)
    assert (moved.genes, moved.decided_by, moved.record_answer) == (("B.1",), "content", ("A.1",))
    assert "id_kept_content_moved" in moved.note_codes()


def test_rule_i_d1_needs_a_release_given(monkeypatch):
    """Read without a release (as today, at the target), the id labels itself: no D1, even in force."""
    monkeypatch.setattr(defaults, "D1_ANSWERS", True)
    builder = kept_id_content_moved()
    builder.track()
    result = API(builder.graph).convert("A.1")
    assert result.genes == ("A.1",) and "id_kept_content_moved" not in result.note_codes()


def test_rule_d1_holds_within_one_assembly_only(monkeypatch):
    """Across a change of assembly the content alone does not stand against the record (its note is not given)."""
    monkeypatch.setattr(defaults, "D1_ANSWERS", True)
    builder = GraphBuilder(ALL, assembly_of={r: 37 if r <= 4 else 38 for r in ALL})
    builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 5, 9)])
    for name, later in (("T1.1", "B.1"), ("T2.1", "B.1"), ("T3.1", "A.1")):
        builder.transcript(name, "A.1", EARLY).transcript(name, later, LATE)
    result = builder.track().convert("A.1", from_release=2)
    assert genes(result, best=True) == ["A.1"] and not any(code == "id_kept_content_moved" for code, _ in result.rules)


def test_rule_d2_content_and_place_against_the_record(monkeypatch):
    """The record names B; the content and the identical place name C: by default B stands, contested.

    T7 may let the second origin decide.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).event("A.1", "B.1", 4, 0.9)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("C.1", "1", 100, 200, 1, LATE)
    builder.place("B.1", "2", 100, 200, 1, LATE)
    track = builder.track()
    result = track.convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by, result.agreement) == (["B.1"], "record", "contested")
    assert result.origins_for == ("mapping",) and result.origins_against == ("mapping", "coordinates")
    monkeypatch.setattr(defaults, "D2_ANSWERS", True)
    moved = builder.track().convert("A.1", from_release=2)
    assert (genes(moved, best=True), moved.decided_by) == (["C.1"], "place")


def with_keys(builder: GraphBuilder, holders: dict[tuple[str, str], tuple[range, range]]) -> None:
    """Store the holders of records ``(accession, gene) -> (releases held, releases own)`` of the database HGNC."""
    graph = builder.graph
    store = graph._frozen()
    n = store.index
    for accession, _ in holders:
        assert accession in n, accession
    store.key_holders = _KeyHolders.of(
        {
            (n[accession], "HGNC", n[gene], n[gene]): (mask(held), mask(own))
            for (accession, gene), (held, own) in holders.items()
        },
        ["HGNC"],
    )
    store.check_tables()


def test_rule_a_keys_answer_where_record_content_and_place_are_silent():
    """A retired without a successor; its own committee record is B's own later: B, decided by the keys.

    Fails where the keys are not read at the target release, or where a record held by no gene as its own counts.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 6, 9)])
    builder.xref("HGNC:1", "A.1", "HGNC", EARLY).xref("HGNC:1", "B.1", "HGNC", range(6, 10))
    track = builder.track()
    with_keys(builder, {("HGNC:1", "A.1"): (EARLY, EARLY), ("HGNC:1", "B.1"): (range(6, 10), range(6, 10))})
    assert RecordKey("HGNC", "HGNC:1") in builder.graph.keys_of("A.1", 2)
    result = track.convert("A.1", from_release=2, inference=True)
    assert (genes(result, best=True), result.decided_by) == (["B.1"], "keys")
    (row,) = (row for row in result.evidence if row.kind == "record_key")
    assert (row.objects, row.held_release) == (("HGNC:HGNC:1",), 9)
    explained = track.convert("A.1", from_release=2, explain=True)
    assert [explained.path.steps[i].kind for i in explained.candidates[0].path] == ["record_key"]


def test_rule_g_asked_for_the_release_read_the_answer_is_its_table():
    """Read and asked at one release, the gene read is the answer, whatever its record or content says later."""
    builder = kept_id_content_moved()
    result = builder.track().convert("A.1", from_release=3, to_release=3)
    assert (genes(result, best=True), result.decided_by) == (["A.1"], "same_release")


def test_rule_j_silence_is_unresolved_with_the_record_s_answer_empty():
    """No kind names a gene: no candidate, the reason said, the record's answer empty (a gene was read)."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)])
    result = builder.track().convert("A.1", from_release=2)
    assert result.candidates == () and result.record_answer == () and result.reason == "no_path_to_target"


@pytest.mark.parametrize("statement", decide.ORDER)
def test_every_kind_of_statement_has_its_place_in_rule_a(statement):
    """The order of rule A is the order of the interface's statements, the last kind apart."""
    from idtrack.results import STATEMENTS

    assert decide.ORDER == tuple(s for s in STATEMENTS if s != "shared_identifier")
    assert statement in STATEMENTS


def test_rule_f_a_gene_that_only_overlaps_is_a_candidate_and_never_the_answer():
    """Rule F: C only overlaps A's place; it is a candidate with a row ``part`` that does not vote.

    A (1-4) is retired without a successor; B (5-9) lies at A's identical place and is the answer; C (5-9) covers part
    of it. Without inference no place is read, and C is no candidate. Fails if a part is left out of the candidates, or
    if it votes (a tie of B and C).
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.place("A.1", "1", 1000, 1500, 1, range(1, 5)).place("B.1", "1", 1000, 1500, 1, range(5, 10))
    builder.place("C.1", "1", 1200, 2400, 1, range(5, 10))
    builder.track()
    api = API(builder.graph)
    result = api.convert("A.1", from_release=2, to_release=9)
    assert result.genes == ("B.1",) and result.decided_by == "place"
    assert [c.gene for c in result.candidates] == ["B.1", "C.1"]
    assert [(r.kind, r.votes, r.place) for r in result.evidence_of("C.1")] == [("part", False, "overlap")]
    plain = api.convert("A.1", from_release=2, to_release=9, inference=False)
    assert "C.1" not in [c.gene for c in plain.candidates]


def test_a_candidate_that_never_votes_sets_no_copy_of_the_answer_apart():
    """The record names P, a copy outside the reference sequence; R only overlaps A's place on the reference sequence.

    A copy is set apart beside a gene of the reference sequence that a statement names; R is named by no statement (its
    row ``part`` does not vote), so P stays the answer. Fails if a candidate that never votes counts as a gene named.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("P", [(1, 5, 9)]).gene("R", [(1, 5, 9)]).event("A.1", "P.1", 4, 0.9)
    builder.place("A.1", "1", 1000, 1500, 1, range(1, 5)).place("P.1", "PATCH_1", 1000, 1500, 1, range(5, 10))
    builder.place("R.1", "1", 1100, 1600, 1, range(5, 10)).outside("P.1", range(5, 10))
    result = builder.track().convert("A.1", from_release=2, to_release=9)
    assert genes(result, best=True) == ["P.1"] and list(result.alternative_locus_genes) == []
