"""Dating a list and reading at a range of releases (:py:mod:`idtrack.dating`), on a small graph written by hand.

Releases 1 to 9; assembly 37 (GRCh37) serves 1 to 4, 38 (GRCh38) serves 5 to 9; Ensembl's table dates releases 3 to 9
(January to November 2002), and states no date for 1 and 2. Each test names the plausible wrong version it fails
under.
"""

from __future__ import annotations

import json

import pytest

from idtrack import API, dating
from idtrack.errors import ArgumentTypeError, InvalidArgumentError, UnknownReleaseError
from idtrack.releases import ReleaseRange
from idtrack.results import ConversionResult, GeneList, ListDate
from tests.unit.test_explained_path import _Writer

ALL = range(1, 10)
EARLY, LATE = range(1, 5), range(5, 10)
#: Six gene ids of releases 3 and 4 only, and six names of theirs.
OLD = [f"ENSG0000000010{i}" for i in range(6)]
#: Eight gene ids of releases 6 to 9 only, and eight names of theirs.
NEW = [f"ENSG0000000020{i}" for i in range(8)]


def ensembl(gene: str) -> str:
    """Return a gene id's first version."""
    return f"{gene}.1"


@pytest.fixture(scope="module")
def api() -> API:
    """The genes of these tests in one graph (the names and ids of the module's constants)."""
    w = _Writer()
    for i, gene in enumerate(OLD):
        w.gene(gene, [(1, 3, 4)]).xref(f"OLDNAME{i}", ensembl(gene), "HGNC Symbol", range(3, 5))
    for i, gene in enumerate(NEW):
        w.gene(gene, [(1, 6, 9)]).xref(f"NEWNAME{i}", ensembl(gene), "HGNC Symbol", range(6, 10))
    # a name that HGNC gave one gene at 1 to 4 and another at 5 to 9
    w.gene("ENSG00000000301", [(1, 1, 9)]).gene("ENSG00000000302", [(1, 1, 9)])
    w.xref("SWITCH", "ENSG00000000301.1", "HGNC Symbol", EARLY)
    w.xref("SWITCH", "ENSG00000000302.1", "HGNC Symbol", LATE)
    # a name of one gene at every release, and a gene id of 1 to 3 only
    w.gene("ENSG00000000303", [(1, 1, 9)]).xref("STEADY", "ENSG00000000303.1", "HGNC Symbol", ALL)
    w.gene("ENSG00000000304", [(1, 1, 3)])
    return API(w.graph)


# ------------------------------------------------------------------------------------------------- dating a list


def test_a_list_of_one_release_is_dated_to_it_by_each_kind_and_both(api):
    """The ids and names of releases 3 and 4: the range is 3 to 4, on GRCh37, datable.

    Fails if one release of the two is picked, if the kinds are not dated apart, or if the range spans releases
    where nothing of the list is.
    """
    dated = api.date_list(OLD + [f"OLDNAME{i}" for i in range(6)])
    assert isinstance(dated, ListDate) and dated.range == ReleaseRange(3, 4) and dated.assembly == "GRCh37"
    assert dated.datable and dated.years == (2002, 2002) and dated.rests_on == "gene ids and symbols"
    assert set(dated.by_kind) == {"gene ids", "symbols"}
    assert dated.by_kind["gene ids"].band == (3, 4) and dated.by_kind["symbols"].band == (3, 4)
    assert (dated.found, dated.distinct, dated.next_best, dated.margin) == (12, 12, 1, 12)
    assert dated.changes_if_read_today is None and dated.differ_within_range is None
    assert dated.sentence == (
        "written at Ensembl 3 (January 2002) or 4 (March 2002), GRCh37; by its gene ids and symbols, 12 of 12 "
        "identifiers found"
    )
    assert ListDate.from_dict(json.loads(json.dumps(dated.to_dict()))) == dated


def test_a_gene_list_is_dated_by_its_column_of_ids_and_its_column_of_names(api):
    """Fails if only the identifiers converted (the ids) are dated, and the names beside them are left out."""
    names = tuple(f"OLDNAME{i}" for i in range(6))
    genes = GeneList(
        identifiers=tuple(OLD), symbols=names, ids=tuple(OLD), columns=("1", "2"), source="x", kind="table"
    )
    dated = api.date_list(genes)
    assert dated.by_kind["symbols"].identifiers == 6 and dated.by_kind["gene ids"].identifiers == 6
    assert dated.range == ReleaseRange(3, 4)


def test_a_short_list_cannot_tell_its_release_and_says_so(api):
    """One name of every release: the range is every release, not datable, said in words.

    Fails if a release is offered for a list that fits every release alike.
    """
    dated = api.date_list(["STEADY"])
    assert dated.range == ReleaseRange(1, 9) and not dated.datable and dated.assembly is None
    assert dated.sentence.startswith("cannot tell when it was written: its symbols fit every release from 1 to 9")
    assert "(two assemblies)" in dated.sentence and dated.margin is None and dated.next_best is None


def test_the_kinds_that_disagree_give_the_range_of_the_kind_more_identifiers_rest_on(api):
    """Six old ids and eight new names: no release fits both; the names' range, and the sentence says why.

    Fails if an empty intersection is returned as a range, or the kind with fewer identifiers wins.
    """
    dated = api.date_list(OLD + [f"NEWNAME{i}" for i in range(8)])
    assert dated.rests_on == "symbols" and dated.range == ReleaseRange(6, 9)
    assert "its gene ids fit no release of this range alike (their band: 3 and 4)" in dated.sentence


def test_a_time_of_writing_cuts_the_range_and_a_list_that_does_not_fit_it_is_said_so(api):
    """Fails if the year is ignored, or a list written before its releases existed is given a range."""
    steady = api.date_list(["STEADY", "SWITCH"], written="2002-03")
    assert (
        steady.range == ReleaseRange(3, 4)
        and "cut to the releases in use for a list written in 2002-03" in steady.sentence
    )
    new = api.date_list(NEW, written="2002-03")
    assert new.range is None and not new.datable
    assert "it fits releases 6 to 9, none of the releases in use for a list written in 2002-03 (3 to 4)" in new.sentence
    with pytest.raises(InvalidArgumentError, match="no year or month"):
        api.date_list(NEW, written="March 2002")


def test_counting_what_reading_at_the_range_changes(api):
    """SWITCH, read at 3 to 6, differs within the range and from the answer without a release.

    Fails if the counts are made without reading at the range.
    """
    dated = api.date_list(["SWITCH", "STEADY", "ENSG00000000301"], written="2002-06", changes=True)
    assert dated.range == ReleaseRange(3, 6)
    assert (dated.changes_if_read_today, dated.differ_within_range) == (1, 1)


@pytest.mark.wrong_argument_type
def test_a_changes_that_is_not_a_boolean_is_refused(api):
    """Fails if a truthy string turns the counts on."""
    with pytest.raises(ArgumentTypeError):
        api.date_list(["SWITCH"], changes="yes")


def test_the_sign_test_and_the_kinds():
    """Fails if a difference of a few identifiers places a band, or a name is taken for an Ensembl id."""
    assert dating.kind_of("ENSG00000141510.5") == "gene ids" and dating.kind_of("TP53") == "symbols"
    assert set(dating.KINDS) == {"gene ids", "symbols"} and dating.DATABLE_YEARS == 3
    band = dating.band_of([frozenset({1, 2})] * 20 + [frozenset({1})] * 2)
    assert band.band == (1, 2) and band.margin is None and band.identifiers == 22
    band = dating.band_of([frozenset({1, 2})] * 20 + [frozenset({1})] * 9)
    assert band.band == (1,) and band.margin == 9 and band.counts == ((1, 29), (2, 20))
    assert dating.band_of([], 3).band == () and dating.band_of([], 3).not_found == 3


# ------------------------------------------------------------------------------------------- reading at a range


def test_answers_that_agree_within_a_range_are_the_answer_read_at_the_range(api):
    """SWITCH at 1 to 4 names one gene: one answer, read at the range.

    Fails if a range of agreeing answers is a tie, or if the range read is not reported.
    """
    result = api.convert("SWITCH", from_release=ReleaseRange(1, 4))
    assert result.status == "converted" and result.genes == ("ENSG00000000301.1",)
    assert result.read_at == ReleaseRange(1, 4) == result.read_at_given and not result.read_at_fallback
    assert "answers_differ_in_range" not in result.note_codes()


def test_answers_that_differ_within_a_range_are_a_tie_never_one_release_picked(api):
    """SWITCH at 3 to 6: two genes, each with its releases and share.

    Fails if the first or the last release decides, or if the tie loses an answer that one release of the range
    gives (a dated reading is never worse).
    """
    result = api.convert("SWITCH", from_release=ReleaseRange(3, 6))
    each = {api.convert("SWITCH", from_release=r).genes for r in range(3, 7)}
    assert result.status == "tie" and result.tie and set(result.genes) == set().union(*each)
    assert result.genes == ("ENSG00000000301.1", "ENSG00000000302.1") and result.decided_by is None
    (note,) = (n for n in result.notes if n.code == "answers_differ_in_range")
    assert note.tone == "warning" and note.releases == (3, 4, 5, 6)
    assert note.genes == ("ENSG00000000301.1", "ENSG00000000302.1")
    assert note.text == (
        "SWITCH answers differently inside the range read (at 3–4 ENSG00000000301.1; at 5–6 ENSG00000000302.1): the "
        "answer is the tie of those genes."
    )
    # as within one release, the answer is of genes whatever database is asked for, and a gene without an id in the
    # database asked is no target beside one that has an id
    named = api.convert("SWITCH", from_release=ReleaseRange(3, 6), to_database="HGNC Symbol")
    assert named.status == "tie" and named.targets() == ("SWITCH",) and named.genes == result.genes
    assert named.no_target_genes == ("ENSG00000000301.1",) and not named.no_target
    assert "answer_gene_without_id" in named.note_codes()
    differs = [n for n in named.notes if n.code == "answers_differ_in_range"]
    assert len(differs) == 1 and differs[0].genes == ("ENSG00000000301.1", "ENSG00000000302.1")


def test_a_range_tie_explained_keeps_every_path(api):
    """Fails if the joined candidates point at steps of another release's path."""
    result = api.convert("SWITCH", from_release=ReleaseRange(3, 6), explain=True)
    steps = result.path.steps
    assert steps and all(i < len(steps) for c in result.candidates for i in (*c.path, *c.final_path))
    assert round_trips(result)


def test_an_identifier_held_at_part_of_a_range_is_read_where_it_is_held(api):
    """A gene id of 1 to 3, read at 2 to 5: read at 2 to 3.

    Fails if the releases without it are answered by the rule without a release, or if the range read is the range
    given.
    """
    result = api.convert("ENSG00000000304", from_release=ReleaseRange(2, 5))
    assert result.read_at == ReleaseRange(2, 3) and result.read_at_given == ReleaseRange(2, 5)
    assert not result.read_at_fallback and result.status == "unresolved"


def test_an_identifier_held_at_no_release_of_a_range_is_read_as_without_a_release(api):
    """Fails if an id of 6 to 9, read at 3 to 4, is answered as not found or as read at the range."""
    result = api.convert(NEW[0], from_release=ReleaseRange(3, 4))
    assert (
        result.read_at_fallback and result.read_at_given == ReleaseRange(3, 4) and result.read_at == ReleaseRange(9, 9)
    )
    assert "read_at_another_release" in result.note_codes()


def test_the_starting_release_accepts_a_release_a_range_or_infer_and_nothing_else(api):
    """A release, a range of releases or "infer"; nothing else.

    Fails if a range of one release is read as a range, a range outside the graph is accepted, or a range written as
    text is guessed.
    """
    one = api.convert("SWITCH", from_release=ReleaseRange(5, 5))
    assert one.read_at == ReleaseRange(5, 5) and one.genes == ("ENSG00000000302.1",)
    with pytest.raises(UnknownReleaseError, match="holds no release of this graph"):
        api.convert("SWITCH", from_release=ReleaseRange(20, 30))
    with pytest.raises(ArgumentTypeError, match='or "infer"'):
        api.convert("SWITCH", from_release="3-6")
    partly = api.convert("SWITCH", from_release=ReleaseRange(8, 12))  # the releases the graph covers are read
    assert partly.read_at == ReleaseRange(8, 9) and partly.read_at_given == ReleaseRange(8, 12)
    inferred = api.convert("STEADY", from_release="infer")
    assert inferred.read_at_given == ReleaseRange(1, 9) and inferred.genes == ("ENSG00000000303.1",)


def test_a_batch_read_at_infer_is_dated_first_and_its_provenance_says_so(api):
    """Fails if each item is dated alone, or the provenance hides the dating."""
    items = OLD + [f"OLDNAME{i}" for i in range(6)] + ["SWITCH"]
    table = api.convert_many(items, from_release="infer")
    assert all(r.read_at_given == ReleaseRange(3, 4) for r in table)
    assert table[-1].genes == ("ENSG00000000301.1",) and table[-1].read_at == ReleaseRange(3, 4)
    options = table.provenance.options
    assert options["from_release"] == "infer" and options["read_at"] == "3-4"
    assert options["dating"].startswith("written at Ensembl 3 (January 2002) or 4 (March 2002)")
    ranged = api.convert_many(["SWITCH", "SWITCH-1", None], from_release=ReleaseRange(3, 6))
    assert ranged.provenance.options["from_release"] == "3-6"
    assert ranged[1].match == "copy:" + ranged[0].match and ranged[1].genes == ranged[0].genes
    assert ranged[2].status == "error" and ranged[2].read_at_given == ReleaseRange(3, 6)


def round_trips(result: ConversionResult) -> bool:
    """Tell whether a result reads back from its JSON unchanged."""
    return ConversionResult.from_dict(json.loads(json.dumps(result.to_dict(), allow_nan=False))) == result


def test_the_rows_the_command_prints(api):
    """Fails if a field of the dating is left out of the command's rows, or a kind the list lacks gets a row."""
    rows = dating.date_rows(api.date_list(OLD + ["OLDNAME0"]))
    assert [field for field, _ in rows] == [*dating.DATE_COLUMNS]
    assert dict(rows)["range"] == "3-4" and dict(rows)["gene ids"] == "3 and 4 (6 found, 0 not found)"
    assert dict(rows)["datable"] == "yes" and dict(rows)["years"] == "2002-2002"
    only = dict(dating.date_rows(api.date_list(["STEADY"])))
    assert "gene ids" not in only and only["changes_if_read_today"] == "" and only["datable"] == "no"


def test_a_string_not_found_was_read_at_no_release_whatever_was_given(api):
    """``read_at`` is ``None`` for a string the graph holds at no release, at a range, a release or none given.

    Fails if a result not found carries the range (or the release) given as the release read, which says a string was
    read where the graph holds no identifier of it.
    """
    for given in (ReleaseRange(3, 6), 4, None):
        result = api.convert("NOT_A_GENE", from_release=given)
        assert result.status == "not_found" and result.read_at is None, given
        expected = ReleaseRange(given, given) if isinstance(given, int) else given
        assert result.read_at_given == expected, given
