"""One decision, stated once: every field of a result is the gene-level decision's, read from the same rows.

The decision is of genes and the database asked for does not change it; what a kind of statement names is read by one
function (:py:func:`idtrack.engine.decide.named`) for the decision, the agreement, the notes and the check of a result;
a result joined from several readings of one string states its agreement and fork over the rows that the check reads.
"""

from __future__ import annotations

import pytest

from idtrack import API
from idtrack.engine import decide, defaults
from tests.unit.test_track import GraphBuilder

ALL = range(1, 10)
EARLY, LATE = range(1, 5), range(5, 10)


def first_exception_world() -> GraphBuilder:
    """A.1 is listed at 1 to 9; B.1 takes T1 to T3 of A at 5, A keeps T4; one assembly; only A has an HGNC Symbol."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 9)]).gene("B", [(1, 5, 9)])
    for name, later in (("T1.1", "B.1"), ("T2.1", "B.1"), ("T3.1", "B.1"), ("T4.1", "A.1")):
        builder.transcript(name, "A.1", EARLY).transcript(name, later, LATE)
    builder.xref("ASYM", "A.1", "HGNC Symbol", ALL)
    builder.track()
    return builder


def record_tie_world() -> GraphBuilder:
    """The record leads A to X and Y; of A's eight transcripts Y holds five and Z three; X and Z have an HGNC Symbol."""
    builder = GraphBuilder(ALL)
    builder.gene("A", [(1, 1, 4)]).gene("X", [(1, 5, 9)]).gene("Y", [(1, 5, 9)]).gene("Z", [(1, 5, 9)])
    builder.event("A.1", "X.1", 4, 0.5).event("A.1", "Y.1", 4, 0.5)
    for i in range(8):
        builder.transcript(f"T{i}.1", "A.1", EARLY).transcript(f"T{i}.1", "Y.1" if i < 5 else "Z.1", LATE)
    builder.xref("XSYM", "X.1", "HGNC Symbol", LATE).xref("ZSYM", "Z.1", "HGNC Symbol", LATE)
    builder.track()
    return builder


def test_the_database_asked_for_does_not_change_the_first_exception():
    """The first exception's tie of A and B, asked in HGNC Symbol where only A has one: the tie and its note stay.

    Fails where a gene of the answer without an id in the database asked for leaves the decision: one gene with
    ``decided_by == "tie"``, the note of the first exception gone, or a check of the result that fails.
    """
    api = API(first_exception_world().graph)
    genes = api.convert("A.1", from_release=2, to_release=9)
    named = api.convert("A.1", from_release=2, to_release=9, to_database="HGNC Symbol")
    assert api.verify_evidence(named) == ()
    assert (named.decided_by == "tie") == named.tie
    assert (named.genes, named.decided_by) == (genes.genes, genes.decided_by) == (("A.1", "B.1"), "tie")
    assert [c.target for c in named.best] == ["ASYM"]
    assert "id_kept_content_moved" in named.note_codes() and "answer_gene_without_id" in named.note_codes()
    assert (named.agreement, named.origins_for, named.origins_against) == (
        genes.agreement,
        genes.origins_for,
        genes.origins_against,
    )


def test_the_database_asked_for_does_not_change_a_record_s_tie():
    """The record's tie of X and Y, asked in HGNC Symbol where Y has none: the tie, the agreement and the rows stay.

    Without Y the content would seem to name Z alone and the answer would turn contested. Fails where the decision is
    read from the rows of the genes with an id.
    """
    api = API(record_tie_world().graph)
    genes = api.convert("A.1", from_release=2, to_release=9)
    named = api.convert("A.1", from_release=2, to_release=9, to_database="HGNC Symbol")
    assert api.verify_evidence(named) == ()
    assert (named.genes, named.decided_by, named.tie) == (genes.genes, "tie", True) and set(named.genes) == {
        "X.1",
        "Y.1",
    }
    assert (named.agreement, named.origins_against) == (genes.agreement, genes.origins_against)
    assert named.agreement != "contested"
    assert "answer_gene_without_id" in named.note_codes()


def test_a_result_joined_from_two_readings_is_found_again_by_its_check():
    """``SY1_1`` is ``SY1-1`` (G1 and G2) and ``SY1.1`` (G3) at one step: a tie of X and Y that its check finds again.

    G1's record leads to X; G2's transcripts to Z (its record is silent); G3's record to Y. Fails where the joined
    agreement or fork reads rows that the check leaves out (the content of G2, a gene read the answer does not rest
    on), or where the joined tie loses its order.
    """
    builder = GraphBuilder(ALL)
    builder.graph.graph["organism"] = "homo_sapiens"
    builder.gene("G1", [(1, 1, 4)]).gene("G2", [(1, 1, 4)]).gene("G3", [(1, 1, 4)])
    builder.gene("X", [(1, 5, 9)]).gene("Y", [(1, 5, 9)]).gene("Z", [(1, 5, 9)])
    builder.event("G1.1", "X.1", 4, 0.9).event("G3.1", "Y.1", 4, 0.9)
    for i in range(3):
        builder.transcript(f"T{i}.1", "G2.1", EARLY).transcript(f"T{i}.1", "Z.1", LATE)
    builder.xref("SY1-1", "G1.1", "Clone_based_ensembl_gene", EARLY).xref(
        "SY1-1", "G2.1", "Clone_based_ensembl_gene", EARLY
    )
    builder.xref("SY1.1", "G3.1", "Clone_based_ensembl_gene", EARLY)
    builder.track()
    api = API(builder.graph)
    result = api.convert("SY1_1", from_release=2, to_release=9)
    assert set(result.genes) == {"X.1", "Y.1"} and result.tie
    assert api.verify_evidence(result) == ()
    assert [c.gene for c in result.best] == list(result.genes)


def contested_world(assembly_of: dict[int, int] | None = None) -> GraphBuilder:
    """A.1 is retired at 4 with an event to X.1; T1 is kept under X, T2 to T4 under Y.1."""
    builder = GraphBuilder(ALL, assembly_of=assembly_of)
    builder.gene("A", [(1, 1, 4)]).gene("X", [(1, 5, 9)]).gene("Y", [(1, 5, 9)])
    builder.event("A.1", "X.1", 4, 0.9)
    builder.transcript("T1.1", "A.1", EARLY).transcript("T1.1", "X.1", LATE)
    for i in range(2, 5):
        builder.transcript(f"T{i}.1", "A.1", EARLY).transcript(f"T{i}.1", "Y.1", LATE)
    builder.track()
    return builder


def _contested_is_said(result) -> bool:
    """A result that says ``contested`` has a note that says which kind names which gene, and the other way round."""
    return (result.agreement == "contested") == ("contested" in result.note_codes())


@pytest.mark.parametrize("assembly_of", [None, {r: 37 if r <= 4 else 38 for r in ALL}])
@pytest.mark.parametrize(
    "constant, value",
    [
        (None, None),
        ("CONTENT_HOLDER_APART_VOTES", True),
        ("IDENTICAL_PLACE_DECIDES", False),
        ("PLACE_RELATIONS", frozenset()),
        ("FIRST_EXCEPTION_RELATIONS", frozenset()),
        ("SHARED_IDENTIFIER_KIND", False),
    ],
)
def test_a_contested_answer_has_its_note(monkeypatch, assembly_of, constant, value):
    """The record names X; the transcripts name Y: contested, and the note ``contested`` names the content and Y.

    With no release given and with one given, on one assembly and across two, and with each constant of
    :py:mod:`idtrack.engine.defaults` at its other value. Fails where the agreement and the notes read what the
    content names differently.
    """
    if constant is not None:
        monkeypatch.setattr(defaults, constant, value)
    api = API(contested_world(assembly_of).graph)
    for given in (None, 2):
        result = api.convert("A.1", from_release=given, to_release=9)
        assert result.genes == ("X.1",) and result.agreement == "contested", (given, result.agreement)
        assert _contested_is_said(result), (given, result.note_codes())
        note = next(n for n in result.notes if n.code == "contested")
        assert "Y.1" in note.text


def test_the_one_reading_of_the_rows_is_the_decision_s():
    """What ``decide.named`` reads from a result's rows is what decided it, for the record, the content and the place."""
    api = API(contested_world().graph)
    result = api.convert("A.1", to_release=9, from_release=2)
    said = decide.named(result.evidence, result.assembly_relation)
    assert (said["record"], said["content"]) == (("X.1",), ("Y.1",))


def test_each_gene_of_the_answer_rests_on_the_gene_read_that_decided_it():
    """``SY2`` is G1 and G2 at one step; G1's record leads to X and its transcripts to G2; G2's record names G2 itself.

    The answer is the tie of X and G2; G2 rests on G2, the gene read whose decision names it, not on G1, whose content
    only dissents. Fails where a gene of the answer is attributed to the first gene read whose rows name it, so that its
    path and notes tell another reading's story and the check of the result decides the answer again without G2.
    """
    builder = GraphBuilder(ALL)
    builder.graph.graph["organism"] = "homo_sapiens"
    builder.gene("G1", [(1, 1, 4)]).gene("G2", [(1, 1, 9)]).gene("X", [(1, 5, 9)])
    builder.event("G1.1", "X.1", 4, 0.9)
    builder.transcript("T1.1", "G1.1", EARLY).transcript("T1.1", "G2.1", LATE)
    builder.transcript("T2.1", "G2.1", ALL)
    builder.xref("SY2", "G1.1", "Clone_based_ensembl_gene", EARLY).xref(
        "SY2", "G2.1", "Clone_based_ensembl_gene", EARLY
    )
    builder.track()
    api = API(builder.graph)
    result = api.convert("SY2", from_release=2, to_release=9)
    assert set(result.genes) == {"X.1", "G2.1"} and result.tie
    assert {c.gene: c.entry_gene for c in result.best} == {"X.1": "G1.1", "G2.1": "G2.1"}
    assert api.verify_evidence(result) == ()


def test_the_notes_hold_for_a_gene_of_the_answer_without_an_id():
    """``SY`` is G1 and G2: G1's record leads to A, whose transcripts Z holds; G2's record to B; only B has a symbol.

    The tie of A and B, contested by Z, asked in HGNC Symbol: the notes of the genes read (contested, record_contradicted,
    a tie's note for each gene, replaced for each gene read) are those asked in genes, though A has no candidate. Fails
    where the notes read the rows of fewer genes read than the agreement does.
    """
    builder = GraphBuilder(ALL)
    builder.graph.graph["organism"] = "homo_sapiens"
    for gene in ("G1", "G2"):
        builder.gene(gene, [(1, 1, 4)])
    for gene in ("A", "B", "Z"):
        builder.gene(gene, [(1, 5, 9)])
    builder.event("G1.1", "A.1", 4, 0.9).event("G2.1", "B.1", 4, 0.9)
    for i in range(3):
        builder.transcript(f"T{i}.1", "G1.1", EARLY).transcript(f"T{i}.1", "Z.1", LATE)
    for gene in ("G1.1", "G2.1"):
        builder.xref("SY", gene, "Clone_based_ensembl_gene", EARLY)
    builder.xref("BSYM", "B.1", "HGNC Symbol", LATE)
    builder.track()
    api = API(builder.graph)
    genes = api.convert("SY", from_release=2, to_release=9)
    named = api.convert("SY", from_release=2, to_release=9, to_database="HGNC Symbol")
    assert (named.genes, named.tie, named.agreement) == (genes.genes, True, "contested")
    assert set(named.genes_read) == set(genes.genes_read) == {"G1.1", "G2.1"}
    codes = [n.code for n in named.notes]
    for code in ("contested", "record_contradicted", "tie", "replaced"):
        assert codes.count(code) == [n.code for n in genes.notes].count(code), code
    assert "answer_gene_without_id" in codes
    assert api.verify_evidence(named) == api.verify_evidence(genes) == ()
