"""The words of an answer (:py:mod:`idtrack.notes`): ``change`` and the notes, on a small graph written by hand.

The graph is written with the writer of :py:mod:`tests.unit.test_explained_path` (releases 1 to 9; assembly 37 serves 1
to 4, 38 serves 5 to 9) and holds one case of each word of ``change``, a name that is also another gene's synonym, the
symbols a spreadsheet and a Greek letter damage, and a link through a shared identifier. Each test names the plausible
wrong version it fails under. No rule here may change an answer: a test holds every answer to the same search with
and without the path. The notes of the engine's kinds of statement are tested on constructed results, since the present
engine states none of their fields.
"""

from __future__ import annotations

import dataclasses
import re
import sys
from pathlib import Path

import pytest

from idtrack import API, notes, reading
from idtrack.graph.names import NameResolution
from idtrack.results import (
    CHANGES,
    NOTE_CODES,
    NOTE_TONES,
    STATUS_NOTE_CODES,
    ConversionResult,
    EvidenceRow,
    Note,
)
from tests.unit.test_explained_path import _Writer

ALL = range(1, 10)
EARLY, LATE = range(1, 5), range(5, 10)
SYMBOL = "HGNC Symbol"
SYNONYM = "synonym_id::HGNC Symbol"


def graph() -> _Writer:
    """The genes of these tests (HGNC Symbol the one label database; the organism human)."""
    w = _Writer()
    w.graph.graph["label_databases"] = [SYMBOL, "UniProtKB Gene Name"]
    # unchanged: one gene, one symbol throughout
    w.gene("U", [(1, 1, 9)]).xref("USYM", "U.1", SYMBOL, ALL)
    # renamed: the symbol changes at 5, the old one kept as a synonym
    w.gene("R", [(1, 1, 9)]).xref("ROLD", "R.1", SYMBOL, EARLY).xref("RNEW", "R.1", SYMBOL, LATE)
    w.xref("synonym_id::ROLD", "R.1", SYNONYM, LATE)
    # reassigned: P's symbol passes at 5 to Q, P takes another
    w.gene("P", [(1, 1, 9)]).xref("PNAME", "P.1", SYMBOL, EARLY).xref("PNEW", "P.1", SYMBOL, LATE)
    w.gene("Q", [(1, 1, 9)]).xref("PNAME", "Q.1", SYMBOL, LATE)
    # replaced: Y is replaced by Z at 4
    w.gene("Y", [(1, 1, 4)]).gene("Z", [(1, 5, 9)]).event("Y.1", "Z.1", 4, 0.8)
    w.xref("YSYM", "Y.1", SYMBOL, EARLY).xref("YSYM", "Z.1", SYMBOL, LATE)
    # split: A splits at 4 into B and C; merged: D merges into B at 4
    w.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)]).gene("D", [(1, 1, 4)])
    w.event("A.1", "B.1", 4, 0.9).event("A.1", "C.1", 4, 0.1).event("D.1", "B.1", 4, 0.5)
    w.xref("BSYM", "B.1", SYMBOL, LATE).xref("CSYM", "C.1", SYMBOL, LATE)
    # a name that is also another gene's synonym at the same release
    w.gene("M", [(1, 1, 9)]).xref("MCMX", "M.1", SYMBOL, ALL)
    w.gene("N", [(1, 1, 9)]).xref("NSYM", "N.1", SYMBOL, ALL).xref("synonym_id::MCMX", "N.1", SYNONYM, ALL)
    # what a spreadsheet and a Greek letter damage
    w.gene("S", [(1, 1, 9)]).xref("MARCH1", "S.1", SYMBOL, ALL)
    w.gene("I", [(1, 1, 9)]).xref("IL1B", "I.1", SYMBOL, ALL)
    # a link through a shared identifier: E (1 to 4) and F (6 to 9) share the EntrezGene id 123
    w.gene("E", [(1, 1, 4)]).gene("F", [(1, 6, 9)])
    w.xref("123", "E.1", "EntrezGene", EARLY).xref("123", "F.1", "EntrezGene", range(6, 10))
    return w


@pytest.fixture(scope="module")
def api() -> API:
    """An API over the graph."""
    return API(graph().graph)


def codes(result: ConversionResult) -> list[str]:
    """The codes of a result's notes, in order."""
    return list(result.note_codes())


def text_of(result: ConversionResult, code: str) -> str:
    """The sentence of a result's one note of a code."""
    (note,) = (n for n in result.notes if n.code == code)
    return note.text


# --------------------------------------------------------------------------------------------- change


@pytest.mark.parametrize(
    ("identifier", "from_release", "change"),
    [
        ("USYM", 2, "unchanged"),
        ("U.1", 2, "unchanged"),
        ("ROLD", 2, "renamed"),
        ("PNAME", 2, "reassigned"),
        ("Y.1", 2, "replaced"),
        ("YSYM", 2, "replaced"),
        ("A.1", 2, "split"),
        ("D.1", 2, "merged"),
        ("E.1", 2, "replaced"),
    ],
)
def test_change_says_what_became_of_the_identifier(api, identifier, from_release, change):
    """One word per row, from the path and the names. Fails if a rule of :py:func:`idtrack.notes.change_of` is lost."""
    assert api.convert(identifier, from_release=from_release).change == change


def test_change_without_an_answer(api):
    """Nothing read: no word; a gene read and no gene at the target: ``retired`` (with inference off, E has none)."""
    assert api.convert("nothing-of-this-graph").change is None
    retired = api.convert("E.1", from_release=2, inference=False)
    assert retired.status == "unresolved" and retired.change == "retired"


def test_the_order_of_change_puts_the_dangerous_first():
    """The order is the one the documentation states; every word is a word of the vocabulary."""
    assert notes.CHANGE_ORDER == ("reassigned", "split", "merged", "replaced", "renamed", "unchanged")
    assert set(notes.CHANGE_ORDER) | {"retired"} == set(CHANGES)


def test_a_renamed_name_is_said_with_its_new_symbol(api):
    """``ROLD`` from 2: the gene is named RNEW at 9. Fails if the note keeps the code's general meaning."""
    result = api.convert("ROLD", from_release=2)
    text = text_of(result, "renamed")
    assert "ROLD" in text and "RNEW" in text and "R.1" in text
    assert text != NOTE_CODES["renamed"].meaning


def test_a_name_given_to_another_gene_is_a_warning_with_that_gene(api):
    """``PNAME`` from 2 follows P; at 9 HGNC gives it to Q. Fails if the reassignment is not said, or said as a fact."""
    result = api.convert("PNAME", from_release=2)
    assert [c.gene for c in result.best] == ["P.1"]
    (note,) = (n for n in result.notes if n.code == "name_now_another_gene")
    assert note.tone == "warning" and "Q.1" in note.text and "PNEW" in note.text and note.genes == ("Q.1",)
    assert "renamed" not in codes(result)  # a reassignment is not also a renaming


def test_a_split_names_every_gene_and_the_answer(api):
    """``A.1`` from 2 leads to B and C; the note names both and the answer. Fails if only the answer is named."""
    result = api.convert("A.1", from_release=2)
    text = text_of(result, "split")
    assert "B.1" in text and "C.1" in text and "BSYM" in text
    assert result.notes[0].tone == "warning"


def test_a_merge_names_the_genes_that_passed_in(api):
    """``D.1`` from 2: D merges into B, which A also passes to. Fails if the merge's other gene is not named."""
    result = api.convert("D.1", from_release=2)
    assert "A.1" in text_of(result, "merged")


# --------------------------------------------------------------------------------------------- other readings


def test_a_name_that_is_another_gene_s_synonym_is_reported_and_the_name_answers(api):
    """``MCMX``: M's symbol and N's synonym. The answer stays M; the synonym is an other reading with a note.

    Fails if the synonym joins the answer (a changed answer), or if it is not reported.
    """
    result = api.convert("MCMX")
    assert [c.gene for c in result.best] == ["M.1"] and result.status == "converted"
    (other,) = result.other_readings
    assert (other.reason, other.match, other.genes) == ("synonym_of_another_gene", "synonym:exact", ("N.1",))
    note = text_of(result, "other_reading")
    assert "N.1" in note and "NSYM" in note and "M.1" not in note.split("for ", 1)[1].split(",", 1)[0]


def test_a_synonym_of_the_same_gene_is_no_other_reading(api):
    """``ROLD`` at 6 is a synonym of R only, and no name there: nothing to report. Fails on a reading of the answer."""
    assert api.convert("RNEW", from_release=6).other_readings == ()


def test_a_spreadsheet_date_is_read_as_the_symbols_it_damages_never_as_the_answer(api):
    """``1-Mar`` is MARCH1 as a spreadsheet writes it: not found, with S as an other reading and a warning."""
    result = api.convert("1-Mar")
    assert result.status == "not_found" and result.candidates == ()
    (other,) = result.other_readings
    assert (other.graph_id, other.reason, other.genes) == ("MARCH1", "spreadsheet_date", ("S.1",))
    assert codes(result) == ["not_in_graph", "spreadsheet_date"]
    assert "MARCH1" in text_of(result, "spreadsheet_date")


def test_a_greek_letter_is_read_as_its_latin_initial_never_as_the_answer(api):
    """``IL-1β``: IL1B without the separator; not found, I as an other reading. Fails if it is answered."""
    result = api.convert("IL-1β")
    assert result.status == "not_found"
    assert [(o.graph_id, o.reason, o.genes) for o in result.other_readings] == [("IL1B", "greek_letter", ("I.1",))]
    assert "IL1B" in text_of(result, "greek_letter")


@pytest.mark.parametrize(
    ("text", "date"),
    [
        ("1-Mar", (3, 1)),
        ("01-Mar-2019", (3, 1)),
        ("Mar-01", (3, 1)),
        ("2-Sep", (9, 2)),
        ("Sept 2", (9, 2)),
        ("31-Dec-19", (12, 31)),
        ("30-Feb", None),
        ("1-Ma", None),
        ("43525", None),
        ("MARCH1", None),
        ("1-Mxr", None),
    ],
)
def test_a_spreadsheet_date_is_a_rule_of_the_string(text, date):
    """A day and a month's name (three letters or more); a day the month has. Fails on a serial or a symbol."""
    assert reading.spreadsheet_date(text) == date


def test_the_symbols_of_a_date_begin_with_the_month_s_name():
    """``2-Sep``: SEPTEMBER2 down to SEP2, with 02 and a hyphen; never fewer than three letters."""
    names = reading.spreadsheet_names("2-Sep")
    assert names[0] == "SEPTEMBER2" and "SEPT2" in names and "SEP-02" in names
    assert all(re.fullmatch(r"SEP[A-Z]*-?0?2", name) for name in names)
    assert reading.spreadsheet_names("TP53") == ()


@pytest.mark.parametrize(
    ("text", "forms"),
    [
        ("TNFα", ("TNFA",)),
        ("IL-1β", ("IL-1B", "IL1B")),
        ("TGF-β1", ("TGF-B1", "TGFB1")),
        ("ς", ("S",)),
        ("ά1", ("A1",)),
        ("TP53", ()),
    ],
)
def test_a_greek_letter_is_its_latin_initial_by_its_unicode_name(text, forms):
    """The initial of the last word of the letter's name, accents taken off. Fails on a hand-made table of letters."""
    assert reading.latin_forms(text) == forms


# --------------------------------------------------------------------------------------------- notes


def test_the_status_note_comes_first_and_names_the_row(api):
    """A string not found: its note first, with the string and the graph's releases. Fails on the general meaning."""
    result = api.convert("nothing-of-this-graph")
    assert codes(result)[0] == "not_in_graph"
    assert "nothing-of-this-graph" in result.notes[0].text and "1–9" in result.notes[0].text


def test_warnings_come_before_facts_after_the_status(api):
    """The order of :py:attr:`ConversionResult.notes`: the status's codes, then warnings, then facts."""
    for identifier in ("A.1", "D.1", "E.1", "PNAME", "MCMX", "1-Mar"):
        result = api.convert(identifier, from_release=2 if "." in identifier or identifier == "PNAME" else None)
        tones = [n.tone for n in result.notes if n.code not in STATUS_NOTE_CODES]
        assert tones == sorted(tones, key=list(NOTE_TONES).index), identifier
        status = [n.code for n in result.notes if n.code in STATUS_NOTE_CODES]
        assert codes(result)[: len(status)] == status


def test_a_shared_identifier_is_said_without_a_release_distance(api):
    """``E.1`` from 2 reaches F only through the EntrezGene id 123: a warning that names it and no gap of releases."""
    result = api.convert("E.1", from_release=2)
    note = text_of(result, "shared_identifier")
    assert "123" in note and "inference" in note and "gap" not in note
    assert all("releases against" not in n.text for n in result.notes)


def test_a_tie_says_what_each_gene_rests_on(api):
    """Two genes that carry one symbol tie: one note per gene, each naming the symbol and the database that gives it."""
    w = graph()
    w.xref("TWIN", "U.1", SYMBOL, ALL).xref("TWIN", "M.1", SYMBOL, ALL)
    result = API(w.graph).convert("TWIN")
    assert result.status == "tie"
    tied = [n for n in result.notes if n.code == "tie"]
    assert [n.genes for n in tied] == [("M.1",), ("U.1",)]
    assert all("TWIN" in n.text and "HGNC Symbol" in n.text for n in tied)


def test_what_made_a_tie_is_worked_out_once_per_row(monkeypatch):
    """What made a tie is worked out once per row, not once per gene.

    Three genes that carry one symbol tie, each with transcripts to show: every gene's note says what made the tie, a
    sentence of the row (worked out for every gene, it made a tie's cost grow with the square of its size).
    """
    w = graph()
    w.xref("TRIPLET", "U.1", SYMBOL, ALL).xref("TRIPLET", "M.1", SYMBOL, ALL).xref("TRIPLET", "N.1", SYMBOL, ALL)
    tripled = API(w.graph)
    result = tripled.convert("TRIPLET")
    assert result.status == "tie" and len(result.genes) == 3
    shown = dataclasses.replace(
        result, candidates=tuple(dataclasses.replace(c, content=(1, 1)) if c.best else c for c in result.candidates)
    )
    readers: list[str] = []
    genes_read = ConversionResult.genes_read

    def counted(self):
        readers.append(sys._getframe(1).f_code.co_name)  # the function that reads the genes read
        return genes_read.fget(self)

    monkeypatch.setattr(ConversionResult, "genes_read", property(counted))
    tied = [n for n in notes.notes_of(shown, tripled._facts) if n.code == "tie"]
    assert len(tied) == 3 and all("which decides nothing" in n.text for n in tied)
    assert readers.count("_tie_made_by") == 1


def _a_tie_of(count: int) -> tuple[API, ConversionResult]:
    """A name that *count* genes carry, read at 5 with its path: a tie of *count* genes, each read as itself."""
    w = graph()
    for gene in ("U.1", "M.1", "N.1", "S.1")[:count]:
        w.xref("MANY", gene, SYMBOL, ALL)
    tied = API(w.graph)
    result = tied.convert("MANY", from_release=5, explain=True)
    assert result.status == "tie" and len(result.genes) == len(result.genes_read) == count
    return tied, result


def _without_ids(result: ConversionResult) -> ConversionResult:
    """The tie with candidates for its first gene only: the others are answered by their rows (``_tie_by_rows``)."""
    first = result.genes[0]
    return dataclasses.replace(result, candidates=tuple(c for c in result.candidates if c.gene == first))


def _callers(monkeypatch, owner: type, name: str) -> list[str]:
    """Record, for every call of a method or read of a property of *owner*, the name of the function that makes it."""
    found: list[str] = []
    kept = owner.__dict__[name]

    if isinstance(kept, property):

        def read(self):
            found.append(sys._getframe(1).f_code.co_name)
            return kept.fget(self)

        monkeypatch.setattr(owner, name, property(read))
    else:

        def call(self, *args, **kwargs):
            found.append(sys._getframe(1).f_code.co_name)
            return kept(self, *args, **kwargs)

        monkeypatch.setattr(owner, name, call)
    return found


class _Passes(tuple):
    """The rows of a result's evidence, counting the passes made over them."""

    passes = 0

    def __iter__(self):
        type(self).passes += 1
        return super().__iter__()


def _passes_over_the_evidence(tied: API, result: ConversionResult) -> int:
    """The passes over a result's rows of evidence that its notes make."""

    class Counted(_Passes):
        pass

    notes.notes_of(dataclasses.replace(result, evidence=Counted(result.evidence)), tied._facts)
    return Counted.passes


def test_a_row_asks_its_result_for_the_answer_s_genes_once(monkeypatch):
    """Every rule of a row reads the answer's genes; the row asks its result for them once, not at every use."""
    tied, result = _a_tie_of(3)
    asked = _callers(monkeypatch, ConversionResult, "genes")
    notes.notes_of(result, tied._facts)
    assert len(asked) == 1


def test_a_tie_s_notes_take_each_gene_s_rows_from_one_grouping_made_once_per_row(monkeypatch):
    """A tie's notes take the rows of evidence of each gene from one grouping of the rows made once per row.

    With candidates and without (answered by its rows): no pass over every row for each gene, so a tie of four genes
    makes as many passes over the rows as a tie of three.
    """
    for made in (lambda r: r, _without_ids):
        passes = [_passes_over_the_evidence(tied, made(result)) for tied, result in (_a_tie_of(3), _a_tie_of(4))]
        assert passes[0] == passes[1]
    tied, result = _a_tie_of(3)
    asked = _callers(monkeypatch, ConversionResult, "evidence_of")
    notes.notes_of(_without_ids(result), tied._facts)
    assert not {"_tie", "_tie_made_by", "_tie_by_rows"} & set(asked)


def test_the_rules_of_each_gene_read_take_its_rows_from_one_grouping_made_once_per_row(monkeypatch):
    """The rules that look at the rows of each gene read take them from one grouping made once per row.

    The first exception, the content's and the place's notes: not a pass over every row for each gene read.
    """
    monkeypatch.setattr(ConversionResult, "evidence_of", lambda self, gene: ())  # the rows of each gene left aside
    passes = [_passes_over_the_evidence(tied, result) for tied, result in (_a_tie_of(3), _a_tie_of(4))]
    assert passes[0] == passes[1]


def test_the_gene_read_of_each_gene_of_a_tie_is_worked_out_once_per_row(monkeypatch):
    """The gene read each gene of a tie rests on is worked out for every gene at once, per row.

    A tie's genes without a candidate say it; it is not asked of the result for each gene (a pass over the answer's
    genes each time).
    """
    tied, result = _a_tie_of(3)
    asked = _callers(monkeypatch, ConversionResult, "gene_read_of")
    tie = [n for n in notes.notes_of(_without_ids(result), tied._facts) if n.code == "tie"]
    assert len(tie) == 3
    assert not {"_tie_by_rows", "_decided_by_content", "_decided_by_place"} & set(asked)


def test_the_genes_that_carry_a_renamed_name_are_looked_up_once_per_row(monkeypatch):
    """Whether each candidate still carries the name read is one look-up of the name's genes per row, not one each."""
    tied, result = _a_tie_of(3)
    looked = _callers(monkeypatch, NameResolution, "genes_carrying")
    notes.notes_of(result, tied._facts)
    assert looked.count("_renamed") + looked.count("carries") == 1


def test_every_note_is_a_sentence_of_the_row_never_the_code_s_meaning(api):
    """Every note made here ends with a full stop and is not its code's general meaning."""
    for identifier, release in (("A.1", 2), ("D.1", 2), ("E.1", 2), ("PNAME", 2), ("ROLD", 2), ("MCMX", None)):
        for note in api.convert(identifier, from_release=release).notes:
            assert note.text.endswith(".") and note.text != NOTE_CODES[note.code].meaning, (identifier, note)


def test_every_code_has_its_sentence_in_the_module():
    """Every code of NOTE_CODES is made by a rule or a function of :py:mod:`idtrack.notes` (its literal is there)."""
    source = Path(notes.__file__).read_text(encoding="utf-8")
    missing = [code for code in NOTE_CODES if f"{code!r}".replace("'", '"') not in source]
    assert missing == []


def test_the_note_of_another_part_names_its_values():
    """The note whose facts no field of a result holds is a function of those facts, naming their values."""
    note = notes.range_note("NAA38", {75: ["ENSG00000128534.9"], 76: ["ENSG00000183011.10"]})
    assert note.code == "answers_differ_in_range" and "at 75 ENSG00000128534.9" in note.text
    assert note.releases == (75, 76)


def _with_evidence(api, rows, **fields):
    """A result of ``A.1`` from 2 (best B.1, runner C.1) given rows of evidence and the fields of the kinds."""
    base = api.convert("A.1", from_release=2, to_release=9, explain=True)
    kept = tuple(dataclasses.replace(c, best=c.gene == "B.1") for c in base.candidates if c.gene in ("B.1", "C.1"))
    return dataclasses.replace(
        base, candidates=kept, answer_genes=("B.1",), status="converted", tie=False, evidence=tuple(rows), **fields
    )


def _row(kind, gene, objects=(), votes=True, place=None):
    """A row of evidence from A.1 (read at 2) to a gene of 9."""
    return EvidenceRow(kind, "A.1", gene, tuple(objects), (), 2, 9, votes, place)


def test_the_kinds_of_statement_say_how_the_answer_was_decided(api):
    """Constructed results of the engine's rules (the present engine states none of these fields)."""
    facts = api._facts

    def made(result):
        return {n.code: n for n in notes.notes_of(result, facts)}

    # rule C: the record decided B, the content names C only
    contested = made(
        _with_evidence(
            api,
            [_row("gene_record", "B.1"), _row("kept_transcript", "C.1", ["T.1"])],
            decided_by="record",
            record_answer=("B.1",),
            agreement="contested",
            origins_for=("mapping",),
            origins_against=("mapping",),
        )
    )["contested"]
    assert "C.1" in contested.text and "1:1" in contested.text and contested.tone == "warning"
    # the first exception: the id read (A) is still listed, its transcripts are B's
    kept = _with_evidence(
        api,
        [_row("same_id", "A.2"), _row("kept_transcript", "B.1", ["T.1", "T.2"])],
        decided_by="content",
        record_answer=("A.2",),
        agreement="contested",
    )
    kept = dataclasses.replace(
        kept, candidates=tuple(dataclasses.replace(c, content=(2, 3)) if c.best else c for c in kept.candidates)
    )
    assert "2 of its 3 transcripts" in made(kept)["id_kept_content_moved"].text
    # the record names another id, C; with a release given, one assembly, its transcripts went to B: C stands
    other = made(
        _with_evidence(
            api,
            [_row("gene_record", "C.1"), _row("kept_transcript", "B.1", ["T.1"])],
            decided_by="record",
            record_answer=("C.1",),
            agreement="contested",
            assembly_relation="same",
        )
    )
    assert "C.1" in other["record_contradicted"].text
    # the place
    place = made(
        _with_evidence(
            api,
            [_row("same_coordinates", "B.1", place="identical")],
            decided_by="place",
            record_answer=(),
            assembly_relation="same",
        )
    )
    assert "exactly the same place" in place["same_coordinates"].text
    # C at the old place, the record names B: C is listed, not best
    old = made(
        _with_evidence(
            api,
            [
                _row("gene_record", "B.1"),
                _row("same_coordinates", "C.1", place="identical"),
            ],
            decided_by="record",
            record_answer=("B.1",),
            assembly_relation="same",
        )
    )
    assert "C.1" in old["gene_at_old_place"].text


def test_a_copy_of_a_batch_says_it_is_one(api):
    """``USYM.1`` beside ``USYM`` is its copy: the copy's notes say so and its change is the item's."""
    table = api.convert_many(["USYM", "USYM.1"])
    copy = table[1]
    assert copy.match == "copy:exact" and copy.change == table[0].change == "unchanged"
    assert "USYM.1" in text_of(copy, "match_copy") and "USYM" in text_of(copy, "match_copy")


@pytest.mark.wrong_argument_type
def test_an_error_of_a_batch_says_what_raised(api):
    """A missing value in a batch: the note names the error. Fails on the code's general meaning."""
    (result,) = api.convert_many([None])
    assert result.status == "error" and "MissingValueError" in result.notes[0].text


# --------------------------------------------------------------------------------------------- no answer changes


@pytest.mark.parametrize("identifier", ["USYM", "ROLD", "PNAME", "Y.1", "A.1", "D.1", "E.1", "MCMX", "1-Mar", "IL-1β"])
@pytest.mark.parametrize("from_release", [None, 2, 7])
def test_the_path_built_for_the_notes_changes_no_answer(api, identifier, from_release):
    """With and without ``explain`` a result is the same but for the path and each candidate's indices into it.

    Fails if building the path for the notes changed a candidate, the status or anything else of the answer.
    """
    plain = api.convert(identifier, from_release=from_release)
    explained = api.convert(identifier, from_release=from_release, explain=True)
    stripped = dataclasses.replace(
        explained,
        path=None,
        candidates=tuple(dataclasses.replace(c, path=(), final_path=()) for c in explained.candidates),
    )
    assert plain == stripped
    assert all(c.path == () and c.final_path == () for c in plain.candidates) and plain.path is None


def test_a_note_is_checked_against_the_vocabulary():
    """A note's code and tone are the vocabulary's (``Note`` refuses anything else)."""
    with pytest.raises(Exception, match="NOTE_CODES"):
        Note.of("no_such_code")


# --------------------------------------------------------------------------------------------- the rarest notes


def test_a_target_of_another_release_is_said():
    """An id attached at the target release to a transcript the gene had before, not to the gene."""
    w = graph()
    w.gene("G", [(1, 1, 9)]).transcript("T.1", "G.1", range(1, 4)).xref("NM_1", "T.1", "RefSeq_mRNA", ALL)
    api = API(w.graph)
    other = api.convert("G.1", to_database="RefSeq_mRNA")
    assert "final_other_release" in codes(other) and "NM_1" in text_of(other, "final_other_release")


def test_two_names_of_one_step_are_said():
    """``AY1_1`` reads AY1-1 and AY1.1, names of two genes at one release: the second reading has its note."""
    w = graph()
    w.gene("H1", [(1, 1, 9)]).xref("AY1-1", "H1.1", "Clone_based_ensembl_gene", ALL)
    w.gene("H2", [(1, 1, 9)]).xref("AY1.1", "H2.1", "Clone_based_ensembl_gene", ALL)
    result = API(w.graph).convert("AY1_1")
    assert result.status == "tie" and "also_read_same_step" in codes(result)


@pytest.mark.parametrize("code", STATUS_NOTE_CODES)
def test_every_status_note_names_the_identifier(api, code):
    """Each note of a status is a sentence that names the identifier (or the error), never the code's meaning."""
    base = api.convert("nothing-of-this-graph")
    made = dataclasses.replace(base, read_at_given=None)
    (note,) = notes.notes_of(made, api._facts, status_codes=(code,), source="HGNC Symbol")[:1]
    assert note.code == code and note.text != NOTE_CODES[code].meaning
    assert "nothing-of-this-graph" in note.text or code == "no_id_in_final_database"
