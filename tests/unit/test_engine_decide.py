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


def test_rule_b_the_content_does_not_separate_the_record_s_genes(monkeypatch):
    """The record names B and C, no place compared; the content names C alone of them: a tie of B and C.

    The content is an evidence row and counts in the agreement; the comparison "content as a separator" may let it
    decide. Fails where the transcripts alone pick a recorded successor.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
    result = builder.track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["B.1", "C.1"], "tie")
    assert [(r.kind, r.gene, r.votes) for r in result.evidence if r.kind == "kept_transcript"] == [
        ("kept_transcript", "C.1", True)
    ]
    monkeypatch.setattr(defaults, "CONTENT_SEPARATES", True)
    assert genes(builder.track().convert("A.1", from_release=2), best=True) == ["C.1"]


def test_rule_b_the_nearest_place_does_not_separate_the_record_s_genes(monkeypatch):
    """The copy at the old place: B half-covers A's place, C lies apart: a tie of B and C, B's row of place shown.

    The comparison "nearest place as a separator" may let it decide. Fails where the place silently picks a recorded
    successor, or where the row of nearest place is not on the candidate.
    """
    result = split_at_places().track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["B.1", "C.1"], "tie")
    nearest = {row.gene: row.place for row in result.evidence if row.kind == "nearest_place"}
    assert nearest == {"B.1": "half"}
    monkeypatch.setattr(defaults, "NEAREST_PLACE_SEPARATES", True)
    assert genes(split_at_places().track().convert("A.1", from_release=2), best=True) == ["B.1"]


def test_rule_b_content_and_place_naming_two_genes_are_a_tie_the_place_s_gene_first(monkeypatch):
    """Where both separate, the content names B, the nearest place C: the two tie, C (the place's) listed first.

    Fails where either kind silently wins over the other, or where the tie is listed by id alone.
    """
    monkeypatch.setattr(defaults, "NEAREST_PLACE_SEPARATES", True)
    monkeypatch.setattr(defaults, "CONTENT_SEPARATES", True)
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("C.1", "1", 100, 190, 1, LATE)
    builder.place("B.1", "1", 150, 900, 1, LATE)  # it overlaps A's place: content may vote for it
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "B.1", LATE)
    result = builder.track().convert("A.1", from_release=2)
    assert ([c.gene for c in result.candidates if c.best], result.decided_by) == (["C.1", "B.1"], "tie")
    monkeypatch.setattr(defaults, "WHERE_CONTENT_AND_PLACE_DIFFER", "content")
    assert genes(builder.track().convert("A.1", from_release=2), best=True) == ["B.1"]


def test_rule_b_the_nearest_place_separates_only_where_places_can_be_compared(monkeypatch):
    """The relations of the assemblies in which places are compared bound every rule of place.

    With nearest place as a separator, and one assembly left out of the relations, the copy at the old place no
    longer separates: a tie. Fails where a rule of place holds whatever the relation.
    """
    monkeypatch.setattr(defaults, "NEAREST_PLACE_SEPARATES", True)
    assert genes(split_at_places().track().convert("A.1", from_release=2), best=True) == ["B.1"]
    monkeypatch.setattr(defaults, "PLACE_RELATIONS", frozenset({"chain"}))
    result = split_at_places().track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by) == (["B.1", "C.1"], "tie")


def test_the_record_s_one_successor_stands_beside_the_gene_at_the_old_place():
    """The record names B; C lies at A's identical place, no key, no transcript: B, contested, C listed beside it.

    Fails where the place overrides the record, or where the gene at the old place is not shown.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).event("A.1", "B.1", 4, 0.9)
    builder.place("A.1", "1", 100, 200, 1, EARLY).place("C.1", "1", 100, 200, 1, LATE)
    builder.place("B.1", "2", 100, 200, 1, LATE)
    builder.track()
    result = API(builder.graph).convert("A.1", from_release=2)
    assert (result.genes, result.decided_by, result.agreement) == (("B.1",), "record", "contested")
    assert [c.gene for c in result.candidates] == ["B.1", "C.1"] and "gene_at_old_place" in result.note_codes()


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
    # rule F: containing names no gene, and beside the identical place's answer no part is listed
    assert genes(result) == ["B.1"]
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


def test_the_first_exception_is_a_tie_of_the_id_and_the_gene_that_holds_its_transcripts(monkeypatch):
    """The id kept while its content moved, a release given, one assembly: a tie of A and B, A first, with the note.

    The record's answer is the id itself. Fails where the record's answer departs silently, or where either gene wins.
    """
    builder = kept_id_content_moved()
    builder.track()
    result = API(builder.graph).convert("A.1", from_release=2)
    assert (result.genes, result.decided_by, result.record_answer) == (("A.1", "B.1"), "tie", ("A.1",))
    assert [c.gene for c in result.candidates if c.best] == ["A.1", "B.1"]
    assert "id_kept_content_moved" in result.note_codes() and result.status == "tie"
    monkeypatch.setattr(defaults, "FIRST_EXCEPTION", "record")
    assert API(builder.graph).convert("A.1", from_release=2).genes == ("A.1",)
    monkeypatch.setattr(defaults, "FIRST_EXCEPTION", "content")
    assert API(builder.graph).convert("A.1", from_release=2).genes == ("B.1",)


def test_the_first_exception_needs_a_release_given():
    """Read without a release (as today, at the target), the id labels itself: no exception, no note."""
    builder = kept_id_content_moved()
    builder.track()
    result = API(builder.graph).convert("A.1")
    assert result.genes == ("A.1",) and "id_kept_content_moved" not in result.note_codes()


def test_the_first_exception_holds_within_one_assembly_only():
    """Across a change of assembly the id stands; the note says that the transcripts moved."""
    builder = GraphBuilder(ALL, assembly_of={r: 37 if r <= 4 else 38 for r in ALL})
    builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 5, 9)])
    for name, later in (("T1.1", "B.1"), ("T2.1", "B.1"), ("T3.1", "A.1")):
        builder.transcript(name, "A.1", EARLY).transcript(name, later, LATE)
    builder.track()
    result = API(builder.graph).convert("A.1", from_release=2)
    assert (result.genes, result.decided_by) == (("A.1",), "record")
    assert result.assembly_relation != "same" and "id_kept_content_moved" in result.note_codes()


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
    assert ("gene_at_old_place", ("C.1",)) in result.rules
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


def test_rule_a_keys_answer_where_record_content_and_place_are_silent_only_where_they_are_a_kind(monkeypatch):
    """A retired without a successor; its own committee record is B's own later: B, decided by the keys as a kind.

    Without :py:data:`idtrack.engine.defaults.KEYS_ARE_A_KIND` the keys name no gene: they do not answer, and give no
    row on B, which no other kind names (a shared identifier, the last kind, may). Fails where the keys are not read at
    the target release, or where the keys decide while they are no kind.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 6, 9)])
    builder.xref("HGNC:1", "A.1", "HGNC", EARLY).xref("HGNC:1", "B.1", "HGNC", range(6, 10))
    track = builder.track()
    with_keys(builder, {("HGNC:1", "A.1"): (EARLY, EARLY), ("HGNC:1", "B.1"): (range(6, 10), range(6, 10))})
    off = track.convert("A.1", from_release=2, inference=True)
    assert off.decided_by != "keys" and not [r for r in off.evidence if r.kind == "record_key"]
    monkeypatch.setattr(defaults, "KEYS_ARE_A_KIND", True)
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


def keys_tie_world() -> GraphBuilder:
    """The record leads A to B and C alike; A's committee record HGNC:1 is B's own later."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    builder.xref("HGNC:1", "A.1", "HGNC", EARLY).xref("HGNC:1", "B.1", "HGNC", LATE)
    builder.track()
    with_keys(builder, {("HGNC:1", "A.1"): (EARLY, EARLY), ("HGNC:1", "B.1"): (LATE, LATE)})
    return builder


def test_the_keys_are_evidence_rows_that_decide_nothing_while_no_constant_lets_them(monkeypatch):
    """The keys of A name B among the record's tie: a row on B that decides nothing.

    The row votes for nothing, separates nothing, counts in no agreement, and marks nothing contested.

    Each use is a constant of its own, tested both ways: :py:data:`idtrack.engine.defaults.KEYS_SEPARATE` (B alone),
    :py:data:`idtrack.engine.defaults.KEYS_IN_AGREEMENT` (the origin ``attachment`` for the answer). Fails where the
    keys enter a decision or the agreement without their constant.
    """
    result = API(keys_tie_world().graph).convert("A.1", from_release=2, to_release=9)
    assert (set(result.genes), result.decided_by) == ({"B.1", "C.1"}, "tie")
    assert [(r.kind, r.gene, r.votes) for r in result.evidence if r.kind == "record_key"] == [
        ("record_key", "B.1", False)
    ]
    assert "attachment" not in (*result.origins_for, *result.origins_against)
    assert not any(
        rule[0] == "contested"
        for rule in API(keys_tie_world().graph).engine.convert("A.1", from_release=2, to_release=9).rules
    )
    monkeypatch.setattr(defaults, "KEYS_SEPARATE", True)
    assert API(keys_tie_world().graph).convert("A.1", from_release=2, to_release=9).genes == ("B.1",)
    monkeypatch.setattr(defaults, "KEYS_SEPARATE", False)
    monkeypatch.setattr(defaults, "KEYS_IN_AGREEMENT", True)
    agreed = API(keys_tie_world().graph).convert("A.1", from_release=2, to_release=9)
    assert "attachment" in agreed.origins_for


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


def overlapping_world(identical: bool) -> GraphBuilder:
    """A (1-4) retired without a successor, its name X carried on by S (5-9), which overlaps a little of A's place.

    C covers more than half of A's place and A of C's; H, a host, contains it; B lies at the identical place where
    ``identical``.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("S", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).gene("H", [(1, 5, 9)])
    builder.place("A.1", "1", 1000, 2000, 1, EARLY).place("S.1", "1", 1900, 5000, 1, LATE)
    builder.place("C.1", "1", 1200, 2200, 1, LATE).place("H.1", "1", 500, 9000, 1, LATE)
    builder.xref("X", "A.1", "HGNC Symbol", EARLY).xref("X", "S.1", "HGNC Symbol", LATE)
    if identical:
        builder.gene("B", [(1, 5, 9)]).place("B.1", "1", 1000, 2000, 1, LATE)
    builder.track()
    return builder


def test_rule_f_a_gene_that_covers_half_is_a_candidate_where_the_place_is_asked_and_never_the_answer():
    """Rule F: where record, content and identical place are silent, C (half) is a candidate whose row does not vote.

    The answer is S, through the shared identifier X. H, which only contains the place, is no candidate; beside an
    answer of the identical place (B) no part is listed; without inference no place is read. Fails if a part votes,
    if a gene that only shares some bases is listed, or if parts are listed beside an answer a statement gave.
    """
    api = API(overlapping_world(identical=False).graph)
    result = api.convert("A.1", from_release=2, to_release=9)
    assert result.genes == ("S.1",) and result.decided_by == "shared_identifier"
    assert [c.gene for c in result.candidates] == ["S.1", "C.1"]
    assert [(r.kind, r.votes, r.place) for r in result.evidence_of("C.1")] == [("part", False, "half")]
    plain = api.convert("A.1", from_release=2, to_release=9, inference=False)
    assert "C.1" not in [c.gene for c in plain.candidates]
    beside = API(overlapping_world(identical=True).graph).convert("A.1", from_release=2, to_release=9)
    assert (beside.genes, [c.gene for c in beside.candidates]) == (("B.1",), ["B.1"])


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


def test_content_against_a_retired_record_leaves_the_record_s_gene_standing(monkeypatch):
    """A is retired, its record names B; its transcripts went to C: B stands, contested, with ``record_contradicted``.

    The contest "content against a retired record" may make it a tie or the content's gene. Fails where the
    transcripts override the record's one gene by default.
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).event("A.1", "B.1", 4, 0.9)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
    result = builder.track().convert("A.1", from_release=2)
    assert (genes(result, best=True), result.decided_by, result.agreement) == (["B.1"], "record", "contested")
    assert any(code == "record_contradicted" for code, _ in result.rules)
    monkeypatch.setattr(defaults, "CONTENT_AGAINST_RETIRED_RECORD", "tie")
    tied = builder.track().convert("A.1", from_release=2)
    assert [c.gene for c in tied.candidates if c.best] == ["B.1", "C.1"] and tied.decided_by == "tie"
    monkeypatch.setattr(defaults, "CONTENT_AGAINST_RETIRED_RECORD", "content")
    assert genes(builder.track().convert("A.1", from_release=2), best=True) == ["C.1"]


def test_content_does_not_vote_for_a_holder_that_lies_apart_where_places_are_compared(monkeypatch):
    """A is retired without a successor; its transcript is C's at 9, and C lies apart from A's place on one assembly.

    C is a candidate whose row does not vote: no answer. A holder that overlaps A answers; across assemblies that no
    mapping joins (nothing compares the places) the holder answers as before; the measurement's other word lets the
    apart holder vote. Fails where a kept transcript id found elsewhere in the genome answers, or where the rule
    reaches beyond the places it compares.
    """

    def world(holder_start: int, assemblies: dict | None = None) -> GraphBuilder:
        builder = GraphBuilder(ALL, assembly_of=assemblies) if assemblies else GraphBuilder(ALL)
        builder.gene("A", [(1, 1, 4)]).gene("C", [(1, 5, 9)])
        builder.place("A.1", "1", 1000, 2000, 1, EARLY).place("C.1", "1", holder_start, holder_start + 1000, 1, LATE)
        builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
        return builder

    withdrawn = world(50_000).track().convert("A.1", from_release=2, to_release=9)
    assert genes(withdrawn, best=True) == []
    assert [(r.kind, r.gene, r.votes) for r in withdrawn.evidence] == [("kept_transcript", "C.1", False)]
    overlapping = world(1500).track().convert("A.1", from_release=2, to_release=9)
    assert (genes(overlapping, best=True), overlapping.decided_by) == (["C.1"], "content")
    unmapped = world(50_000, {r: 37 if r <= 4 else 38 for r in ALL}).track().convert("A.1", from_release=2)
    assert (genes(unmapped, best=True), unmapped.decided_by) == (["C.1"], "content")
    monkeypatch.setattr(defaults, "CONTENT_HOLDER_APART_VOTES", True)
    voted = world(50_000).track().convert("A.1", from_release=2, to_release=9)
    assert (genes(voted, best=True), voted.decided_by) == (["C.1"], "content")


def test_the_gene_read_s_own_id_holds_its_transcripts_wherever_it_lies():
    """A moves from chromosome 1 to chromosome 3 at 5 and keeps T1; B, at A's old place, holds T2.

    The place test of a holder lying apart is not asked of the gene read's own id: A.2 holds one transcript and B one,
    so no other gene holds strictly more, and the record's A.2 is the answer. Fails where the own id's moved place
    withholds its vote (the first exception would then make a tie of A.2 and B).
    """
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4), (2, 5, 9)]).gene("B", [(1, 5, 9)])
    builder.place("A.1", "1", 1000, 2000, 1, EARLY).place("A.2", "3", 1000, 2000, 1, LATE)
    builder.place("B.1", "1", 1000, 2000, 1, LATE)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "A.2", LATE)
    builder.transcript("T2.1", "A.1", EARLY).transcript("T2.1", "B.1", LATE)
    result = builder.track().convert("A.1", from_release=2, to_release=9)
    assert (genes(result, best=True), result.decided_by) == (["A.2"], "record")
    assert [(r.gene, r.votes) for r in result.evidence if r.kind == "kept_transcript"] == [("A.2", True), ("B.1", True)]


def test_among_genes_read_alike_the_higher_kind_of_statement_answers():
    """The name N is G1's and G2's at release 2, by one database each; G1's record leads to H1, G2's content to C.

    After the reading's own rule (display name, support) leaves them equal, rule A is read across the genes read: the
    record's answer before the content's. Fails where the two are a tie because both answers come from Ensembl's
    tables.
    """
    builder = GraphBuilder(ALL)
    builder.gene("G1", [(1, 1, 4)]).gene("G2", [(1, 1, 4)]).gene("H1", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("G1.1", "H1.1", 4, 0.9)
    builder.transcript("T1.1", "G2.1", EARLY).transcript("T1.1", "C.1", LATE)
    builder.xref("N", "G1.1", "HGNC Symbol", EARLY).xref("N", "G2.1", "UniProtKB Gene Name", EARLY)
    result = builder.track().convert("N", from_release=2, to_release=9)
    assert (genes(result, best=True), result.decided_by) == (["H1.1"], "record")


def copies_world(beside: str, shared: bool = False) -> GraphBuilder:
    """A (1-4) on chromosome 1 leads to P (5-9) on a patch that stands for A's region, and to another gene.

    ``beside`` says how: ``"R"``, the record leads to R too, the gene at A's place that P copies; ``"C"``, the record
    leads to C (5-9) on chromosome 5 too, a gene P does not copy; ``"content"``, A's transcript goes to C. R lies at
    A's place only with ``"R"``. With ``shared``, the committee record HGNC:1 is P's own from 5 to 8 and R's at 9.
    """
    from idtrack.graph.types import AssemblyException, ReleaseSet

    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("P", [(1, 5, 9)]).gene("R", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "P.1", 4, 0.9)
    if beside == "content":
        builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "C.1", LATE)
    else:
        builder.event("A.1", f"{beside}.1", 4, 0.9)
    builder.place("A.1", "1", 1000, 2000, 1, EARLY).place("P.1", "PATCH_1", 100, 1100, 1, LATE)
    builder.place("C.1", "5", 1000, 2000, 1, LATE)
    if beside == "R":
        builder.place("R.1", "1", 1000, 2000, 1, LATE)
    builder.outside("P.1", LATE)
    if shared:
        builder.xref("HGNC:1", "P.1", "HGNC", range(5, 9)).xref("HGNC:1", "R.1", "HGNC", [9])
    builder.track()
    if shared:
        with_keys(
            builder, {("HGNC:1", "P.1"): (range(5, 9), range(5, 9)), ("HGNC:1", "R.1"): (range(9, 10), range(9, 10))}
        )
    store = builder.graph._frozen()
    store.exceptions = (
        AssemblyException(
            38, "PATCH_1", 1, 5000, "PATCH_FIX", "1", 500, 4500, "chromosome", ReleaseSet.from_mask(mask(LATE)), ()
        ),
    )
    builder.graph.__dict__.pop("_c_exceptions", None)
    return builder


def test_a_copy_is_set_apart_only_beside_the_gene_it_copies():
    """P stands for R's region: beside R among the genes named it is set apart; beside C, elsewhere, it answers.

    Setting a copy apart never silences a statement: where the record names only the copy and the content another gene
    of the reference sequence, which the copy does not copy, the record speaks with the copy; the note says the answer
    is a copy. Fails where any gene of the reference sequence sets a copy apart.
    """
    beside = API(copies_world("R").graph).convert("A.1", from_release=2, to_release=9)
    assert (beside.genes, beside.decided_by, list(beside.alternative_locus_genes)) == (("R.1",), "record", ["P.1"])
    elsewhere = API(copies_world("C").graph).convert("A.1", from_release=2, to_release=9)
    assert (set(elsewhere.genes), elsewhere.decided_by, list(elsewhere.alternative_locus_genes)) == (
        {"C.1", "P.1"},
        "tie",
        [],
    )
    alone = API(copies_world("content").graph).convert("A.1", from_release=2, to_release=9)
    assert (alone.genes, alone.decided_by, list(alone.alternative_locus_genes)) == (("P.1",), "record", [])
    assert "outside_reference" in alone.note_codes()


def test_a_copy_asked_at_its_own_release_answers_itself(monkeypatch):
    """Rule G holds for a copy: asked for the release read, the queried copy answers itself, as that release's table.

    P (a copy of R's region) holds the committee record HGNC:1 as its own from 5 to 8, R at 9. Asked from 9 to 9, P
    answers P (the table of release 9); asked from 5 to 9, the keys name R, the copy rule sets P apart beside it, R
    answers, and the note ``read_as_copy`` says so.
    """
    monkeypatch.setattr(defaults, "KEYS_ARE_A_KIND", True)  # the keys name R (a made-up graph's keys as a kind)
    api = API(copies_world("R", shared=True).graph)
    same = api.convert("P.1", from_release=9, to_release=9)
    assert (same.genes, same.decided_by, list(same.alternative_locus_genes)) == (("P.1",), "same_release", [])
    later = api.convert("P.1", from_release=5, to_release=9)
    assert (later.genes, later.decided_by, list(later.alternative_locus_genes)) == (("R.1",), "keys", ["P.1"])
    assert "read_as_copy" in later.note_codes() and "read_as_copy" not in same.note_codes()
