"""Unit tests of the result types and the vocabulary of every output (:py:mod:`idtrack.results`).

The results are made by hand; no graph is needed.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from idtrack import errors, results
from idtrack.releases import ReleaseRange
from idtrack.results import (
    CHANGES,
    CRITERIA,
    LINK_KINDS,
    NOTE_CODES,
    NOTE_TONES,
    REPORT_CLASSES,
    ROUTES,
    STATUS_NOTE_CODES,
    STATUSES,
    STEP_KINDS,
    TIE_POLICIES,
    Candidate,
    ConversionResult,
    ConversionTable,
    GeneLife,
    GeneList,
    GenePlace,
    GeneVersion,
    ListDate,
    NameMatch,
    Note,
    PathStep,
    Provenance,
    SourceInference,
    VocabularyMap,
    route_of,
)


def candidate(gene: str, target: str, best: bool = True) -> Candidate:
    """A candidate reached through *gene*, made by hand."""
    return Candidate(
        gene=gene,
        target=target,
        best=best,
        entry_gene=gene,
        entry_databases=(),
        authority=False,
        display_name=False,
        display_rank=2,
        entry_support=1,
        own_version=False,
        final_confidence=0,
        bridges=0,
        bridge_gap=0,
        score=1.0,
        unscored_steps=0,
        same_as_query=False,
        external_steps=0,
        history_steps=0,
        annotation=None,
    )


def result(candidates: tuple[Candidate, ...] = (), status: str = "converted", **more) -> ConversionResult:
    """A result of the query ``Q`` with *candidates*, made by hand."""
    fields: dict[str, Any] = dict(
        query_id="Q",
        graph_id="Q",
        match="exact",
        known_versions=(),
        read_at=ReleaseRange(101, 101),
        read_at_given=None,
        read_at_fallback=False,
        from_databases=(),
        to_release=101,
        final_database="HGNC Symbol" if candidates else None,
        candidates=candidates,
        status=status,
        route=None,
        change=None,
        notes=(),
        tie=len({(c.gene, c.target) for c in candidates if c.best}) > 1,
        decided_by=None,
        alternative_locus_genes=(),
        no_target=status == "no_target",
        no_target_genes=(),
    )
    fields.update(more)
    return ConversionResult(**fields)


def round_trip(value):
    """Write a result as strict JSON and read it back."""
    return type(value).from_dict(json.loads(json.dumps(value.to_dict(), allow_nan=False)))


def provenance(written: str = "2026-12-01T00:00:00Z") -> Provenance:
    """A provenance made by hand."""
    return Provenance(
        package_version="0.2.0",
        graph_digest="d",
        organism="homo_sapiens",
        first_release=48,
        snapshot_release=115,
        graph_format=7,
        options={"to_release": 115, "read_at": "74-75"},
        command=None,
        written=written,
    )


class TestVocabulary:
    """One word for one thing, each with its meaning."""

    def test_statuses_name_unresolved(self):
        """The statuses are the glossary's: ``unresolved`` is the word, ``no_conversion`` is gone."""
        assert list(STATUSES) == [
            "converted",
            "tie",
            "no_target",
            "unresolved",
            "not_found",
            "unknown_version",
            "error",
        ]
        assert "no_conversion" not in STATUSES

    def test_every_table_gives_each_word_a_meaning(self):
        """Every word of every table has a sentence of its own."""
        tables = [STATUSES, ROUTES, CHANGES, NOTE_TONES, STEP_KINDS, TIE_POLICIES, *REPORT_CLASSES.values()]
        for table in tables:
            assert all(
                isinstance(word, str) and isinstance(meaning, str) and meaning for word, meaning in table.items()
            )
        assert all(code.meaning and code.tone in NOTE_TONES for code in NOTE_CODES.values())

    def test_routes_are_ordered_and_links_name_them(self):
        """Every link kind gives a route; the routes go from the strongest to the weakest."""
        assert list(ROUTES) == ["same_id", "gene_record", "transcript_record", "inferred"]
        assert set(LINK_KINDS.values()) <= set(ROUTES) - {"same_id"}
        assert route_of([]) == "same_id"
        assert route_of(["history", "history"]) == "gene_record"
        assert route_of(["history", "kept_transcript"]) == "transcript_record"
        assert route_of(["bridge", "history", "transcript_history"]) == "inferred"
        with pytest.raises(errors.IntegrityError, match="unknown kind"):
            route_of(["history", "teleport"])

    def test_the_join_classes_and_the_criteria(self):
        """The report classes of a join and the ranking's criteria are those of the design."""
        assert list(REPORT_CLASSES["join"]) == [
            "kept",
            "lost_by_id",
            "lost_by_symbol",
            "restored",
            "another_gene_by_symbol",
            "merged",
            "tie",
            "unresolved",
            "not_found",
        ]
        assert set(REPORT_CLASSES) == {"join", "crosswalk", "vocab"}
        assert CRITERIA[:3] == ("own_version", "final_confidence", "tier") and CRITERIA[-1] == "annotation"

    def test_the_status_notes_are_codes_of_their_own(self):
        """The notes that say why there is no target are note codes, each once."""
        assert set(STATUS_NOTE_CODES) <= set(NOTE_CODES)
        assert len(set(STATUS_NOTE_CODES)) == len(STATUS_NOTE_CODES)
        assert NOTE_CODES["read_at_another_release"].tone == "warning"
        assert NOTE_CODES["not_in_graph"].tone == "fact"


class TestNote:
    """A note carries a code of the vocabulary, its tone and a sentence."""

    def test_of_fills_the_tone_and_the_meaning(self):
        """Without a text the note says the code's meaning."""
        note = Note.of("no_path_to_target")
        assert (note.code, note.tone) == ("no_path_to_target", "fact")
        assert note.text == NOTE_CODES["no_path_to_target"].meaning
        named = Note.of("tie", "TAZ names two genes.", genes=["G2", "G1", "G1"], releases=[115, 75])
        assert (named.text, named.genes, named.releases) == ("TAZ names two genes.", ("G1", "G2"), (75, 115))
        assert round_trip(named) == named

    def test_an_unknown_code_or_a_wrong_tone_is_refused(self):
        """A note outside the vocabulary cannot be made."""
        with pytest.raises(errors.IntegrityError, match="not one of NOTE_CODES"):
            Note.of("no_conversion")
        with pytest.raises(errors.IntegrityError, match="not one of NOTE_CODES"):
            Note("nothing", "fact", "x")
        with pytest.raises(errors.IntegrityError, match="its code's tone"):
            Note("not_in_graph", "warning", "x")


class TestConversionResult:
    """The views of one result: the best gene and target, every gene of a tie."""

    def test_one_gene_one_target(self):
        """A converted result has one gene and one target."""
        one = result((candidate("G.1", "S"), candidate("H.1", "T", best=False)))
        assert (one.gene, one.genes, one.target) == ("G.1", ("G.1",), "S")
        assert (one.targets(), one.targets("all")) == (("S",), ("S", "T"))

    def test_a_tie_has_no_single_gene(self):
        """A tie of two genes has neither one gene nor one target; a tie of two ids of one gene has one gene."""
        tie = result((candidate("G.1", "S"), candidate("H.1", "T")), status="tie")
        assert (tie.gene, tie.genes, tie.target) == (None, ("G.1", "H.1"), None)
        ids = result((candidate("G.1", "S1"), candidate("G.1", "S2")), status="tie")
        assert (ids.gene, ids.target, ids.targets()) == ("G.1", None, ("S1", "S2"))

    def test_no_target_never_has_a_gene_id_as_its_target(self):
        """For ``no_target`` the gene is the gene and the target is empty; the targets stand in as they do."""
        none = result((candidate("G.1", "G.1"),), status="no_target", final_database="ensembl_gene")
        assert (none.gene, none.target, none.targets()) == ("G.1", None, ("G.1",))

    def test_without_an_answer(self):
        """Nothing found: no gene, no target, the notes say why."""
        nothing = result(status="not_found", graph_id=None, match=None, read_at=None, notes=(Note.of("not_in_graph"),))
        assert (nothing.gene, nothing.genes, nothing.target) == (None, (), None)
        assert nothing.note_codes() == ("not_in_graph",)

    def test_round_trip_with_ranges_notes_and_places(self):
        """Every new field is strict JSON and reads back equal."""
        place = GenePlace(assembly=38, region="1", start=10, end=20, strand=1, releases=((100, 101),), reference=True)
        best = dataclasses.replace(
            candidate("G.1", "S"),
            route="gene_record",
            links=("history",),
            place_at_start=place,
            place_at_target=place,
        )
        full = result(
            (best,),
            read_at=ReleaseRange(74, 75),
            read_at_given=ReleaseRange(74, 75),
            route="gene_record",
            change="renamed",
            notes=(Note.of("renamed", "GNB2L1 is RACK1's former symbol."),),
        )
        assert round_trip(full) == full
        assert full.to_dict()["read_at"] == {"first": 74, "last": 75}


class TestConversionTable:
    """A batch: a sequence of results with the provenance of the call."""

    def test_sequence_and_summary(self):
        """Indexing, slicing, iteration and the counts by status, route, change and note."""
        rows = (
            result((candidate("G.1", "S"),), route="same_id", change="unchanged"),
            result((candidate("G.1", "S"), candidate("H.1", "T")), status="tie", notes=(Note.of("tie"),)),
            result(status="unresolved", notes=(Note.of("no_path_to_target"), Note.of("read_at_another_release"))),
        )
        made = provenance()
        table = ConversionTable(rows, made)
        assert len(table) == 3 and list(table) == list(rows) and table[1] is rows[1] and rows[2] in table
        assert table[1:].results == rows[1:] and table[1:].provenance is made
        summary = table.summary()
        assert summary["results"] == 3
        assert summary["status"] == {
            "converted": 1,
            "tie": 1,
            "no_target": 0,
            "unresolved": 1,
            "not_found": 0,
            "unknown_version": 0,
            "error": 0,
        }
        assert summary["route"]["same_id"] == 1 and summary["route"]["none"] == 2
        assert summary["change"]["unchanged"] == 1 and summary["change"]["none"] == 2
        assert summary["notes"] == {"no_path_to_target": 1, "read_at_another_release": 1, "tie": 1}
        json.dumps(summary, allow_nan=False)
        assert round_trip(table) == table and round_trip(table).provenance == made

    def test_equal_whatever_the_time_of_the_call(self):
        """Two tables of the same results are equal; their provenance is not compared."""
        rows = (result((candidate("G.1", "S"),)),)
        assert ConversionTable(rows, provenance()) == ConversionTable(rows, provenance("2026-12-02T00:00:00Z"))

    def test_a_value_outside_the_vocabulary_is_an_integrity_error(self):
        """The summary refuses a word that is not one of the vocabulary."""
        with pytest.raises(errors.IntegrityError, match="outside the vocabulary"):
            ConversionTable((result(route="teleport"),)).summary()


class TestReleaseRange:
    """A range of releases, inclusive."""

    def test_one_release_and_a_range(self):
        """A range iterates, has a length, answers ``in`` and writes itself as it is read."""
        one, two = ReleaseRange(115, 115), ReleaseRange(74, 75)
        assert (str(one), str(two), list(two), len(two)) == ("115", "74-75", [74, 75], 2)
        assert (74 in two, 76 in two, True in two) == (True, False, False)
        assert (one.release, two.release) == (115, None)
        assert ReleaseRange.parse("74-75") == two and ReleaseRange.parse(" 115 ") == one
        assert ReleaseRange.parse(115) == one and ReleaseRange.parse(two) is two
        assert two.years == (2013, 2014) and round_trip(two) == two

    def test_what_is_no_range_is_refused(self):
        """A range that ends before it begins, a release that is no integer, a text of another form."""
        with pytest.raises(errors.InvalidArgumentError, match="ends before it begins"):
            ReleaseRange(75, 74)
        with pytest.raises(errors.ArgumentTypeError):
            ReleaseRange(74.0, 75)  # type: ignore[arg-type]
        with pytest.raises(errors.ArgumentTypeError):
            ReleaseRange.parse(True)
        for text in ("74-", "74..75", "latest", "74-75-76"):
            with pytest.raises(errors.InvalidArgumentError, match="no range of releases"):
                ReleaseRange.parse(text)


class TestTheOtherResults:
    """The results of lists, dating, a gene's life and a vocabulary."""

    def test_gene_list(self):
        """A gene list checks its kind and the lengths of its columns, and reads back equal."""
        listed = GeneList(
            identifiers=("ENSG1", "ENSG2"),
            symbols=("A", "B"),
            ids=("ENSG1", "ENSG2"),
            columns=("1", "2"),
            source="features.tsv: ids in column 1, symbols in column 2",
            kind="10x_features",
            counts=(1.0, 2.5),
            set_apart=(("CD3_TotalSeqB", "Antibody Capture"),),
        )
        assert len(listed) == 2 and round_trip(listed) == listed
        with pytest.raises(errors.IntegrityError, match="LIST_KINDS"):
            dataclasses.replace(listed, kind="excel")
        with pytest.raises(errors.IntegrityError, match="1 entries for 2 identifiers"):
            dataclasses.replace(listed, symbols=("A",))

    def test_list_date(self):
        """A dating holds the dating of each kind of identifier and reads back equal."""
        kind = SourceInference(
            mode="release", band=(74, 75), margin=479, counts=((74, 10), (75, 10)), identifiers=10, not_found=0
        )
        dated = ListDate(
            range=ReleaseRange(74, 75),
            assembly="GRCh37",
            datable=True,
            years=(2013, 2014),
            rests_on="gene ids",
            found=10,
            distinct=10,
            margin=479,
            next_best=76,
            by_kind={"gene ids": kind},
            changes_if_read_today=None,
            differ_within_range=None,
            sentence="written at Ensembl 74 or 75",
        )
        assert round_trip(dated) == dated

    def test_gene_life(self):
        """A gene's life reads back equal."""
        place = GenePlace(assembly=38, region="1", start=10, end=20, strand=1, releases=((100, 101),), reference=True)
        life = GeneLife(
            gene="G",
            organism="homo_sapiens",
            versions=(GeneVersion("G.1", ((100, 101),), (), (place,)),),
            names=(NameMatch("S", "G.1", "HGNC Symbol", False, (100, 101)),),
            before=(),
            after=(PathStep(kind="history", source="G.1", target="H.1", old_release=101, new_release=102),),
        )
        assert round_trip(life) == life

    def test_vocabulary_map_checks_its_tie_policy(self):
        """A vocabulary map has one of the tie policies."""
        with pytest.raises(errors.IntegrityError, match="TIE_POLICIES"):
            VocabularyMap(
                index=None, plan=None, measured=None, table=None, ties="first", provenance=None  # type: ignore[arg-type]
            )
        assert set(TIE_POLICIES) == {"none", "split", "each"}

    def test_every_exported_name_exists(self):
        """``__all__`` names only what the module defines."""
        assert all(hasattr(results, name) for name in results.__all__)
