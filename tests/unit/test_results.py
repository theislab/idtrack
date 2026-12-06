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
    AGREEMENTS,
    ASSEMBLY_RELATIONS,
    CHANGES,
    DECIDED_BY,
    EVIDENCE_KINDS,
    NOTE_CODES,
    NOTE_TONES,
    ORIGINS,
    PLACE_CLASSES,
    REPORT_CLASSES,
    ROUTES,
    SHARED_IDENTIFIER_RULES,
    SHARED_IDENTIFIER_RULES_TAKEN,
    STANDARD_COLUMNS,
    STATEMENTS,
    STATUS_NOTE_CODES,
    STATUSES,
    STEP_KINDS,
    STEP_REASON_TITLES,
    STEP_REASONS,
    TIE_POLICIES,
    Candidate,
    ConversionResult,
    ConversionTable,
    EvidenceRow,
    ExplainedPath,
    GeneLife,
    GeneList,
    GenePlace,
    GeneVersion,
    ListDate,
    NameMatch,
    Note,
    PathStep,
    Provenance,
    SharedIdentifierCheck,
    SourceInference,
    VocabularyMap,
    class_of,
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
        final_confidence=0,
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
        record_answer=None,
        agreement=None,
        origins_for=(),
        origins_against=(),
        assembly_relation=None,
        fork=None,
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
        tables = [
            STATUSES, ROUTES, CHANGES, NOTE_TONES, STEP_KINDS, STEP_REASONS, TIE_POLICIES, STATEMENTS, ORIGINS,
            DECIDED_BY, AGREEMENTS, PLACE_CLASSES, ASSEMBLY_RELATIONS,
            SHARED_IDENTIFIER_RULES, STANDARD_COLUMNS, *REPORT_CLASSES.values(),
        ]  # fmt: skip
        for table in tables:
            assert all(
                isinstance(word, str) and isinstance(meaning, str) and meaning for word, meaning in table.items()
            )
        assert all(code.meaning and code.tone in NOTE_TONES for code in NOTE_CODES.values())

    def test_every_note_code_has_a_short_title_that_a_note_does_not_carry(self):
        """Every note code has a short title of its own, which a note does not carry.

        A title has at most 28 characters, no final period, a small first letter unless its first word is a name
        (written so in the code's meaning), and no two codes share one; a note's data hold no title.

        Fails if a code lacks a title, if one would not fit the narrowest place it is shown, if two notes would read
        alike, or if the title entered the serialisation of a note (the digests of whole results would change).
        """
        titles = {code: entry.title for code, entry in NOTE_CODES.items()}
        assert all(isinstance(title, str) and title.strip() == title and title for title in titles.values())
        assert max(len(title) for title in titles.values()) <= 28
        assert not [title for title in titles.values() if title.endswith(".")]
        for code, title in titles.items():
            first = title.split()[0].rstrip(",")
            assert title[0].islower() or first in NOTE_CODES[code].meaning, (code, title)
        assert len(set(titles.values())) == len(titles)
        note = Note("tie", "warning", "A tie.")
        assert list(note.to_dict()) == ["code", "tone", "text", "genes", "releases"]

    def test_every_step_reason_has_a_short_title_that_a_step_does_not_carry(self):
        """``STEP_REASON_TITLES`` holds a title for every reason of ``STEP_REASONS`` and for nothing else.

        A title has at most 28 characters, no final period, and no two reasons share one; a step's data hold no title.
        Fails if a reason lacks a title, if a title names no reason, or if the title entered the serialisation of a step.
        """
        assert list(STEP_REASON_TITLES) == list(STEP_REASONS)
        titles = list(STEP_REASON_TITLES.values())
        assert all(isinstance(t, str) and t and t.strip() == t and len(t) <= 28 and not t.endswith(".") for t in titles)
        assert len(set(titles)) == len(titles)
        assert "title" not in PathStep(kind="history", source="A.1", target="B.1", reason="replaced").to_dict()

    def test_routes_are_ordered_and_the_strongest_kind_of_evidence_names_them(self):
        """Every kind of evidence gives a route; the strongest kind that names a gene decides, never the weakest."""
        assert list(ROUTES) == ["same_id", "gene_record", "transcript_record", "inferred"]
        assert {kind.route for kind in EVIDENCE_KINDS.values()} == set(ROUTES)
        assert route_of([]) is None
        assert route_of(["same_id"]) == "same_id"
        assert route_of(["gene_record", "gene_record"]) == "gene_record"
        assert route_of(["kept_transcript", "same_coordinates"]) == "transcript_record"
        # a gene the record names stays a recorded answer, however many weaker kinds agree (in any order)
        assert route_of(["shared_identifier", "record_key", "gene_record"]) == "gene_record"
        assert (
            route_of(["shared_identifier"]) == route_of(["record_key"]) == route_of(["same_coordinates"]) == "inferred"
        )
        with pytest.raises(errors.IntegrityError, match="unknown kind"):
            route_of(["gene_record", "teleport"])

    def test_the_kinds_of_evidence_belong_to_a_statement_an_origin_and_a_step(self):
        """The kinds of evidence are ordered by their statements; each has an origin, a route and its step's kind."""
        assert list(STATEMENTS) == ["record", "content", "place", "keys", "shared_identifier"]
        assert list(ORIGINS) == ["mapping", "coordinates", "attachment"]
        assert list(EVIDENCE_KINDS) == [
            "same_id",
            "gene_record",
            "kept_transcript",
            "transcript_history",
            "kept_translation",
            "translation_history",
            "same_coordinates",
            "nearest_place",
            "part",
            "record_key",
            "shared_identifier",
        ]
        order = list(STATEMENTS)
        positions = [order.index(kind.statement) for kind in EVIDENCE_KINDS.values()]
        assert positions == sorted(positions)  # the strongest statement first
        for name, kind in EVIDENCE_KINDS.items():
            assert kind.origin in ORIGINS and kind.route in ROUTES and kind.meaning, name
            assert kind.step is None or kind.step in STEP_KINDS, name
        # the record and the content are one origin; the place another; the keys and a shared identifier the third
        origin_of = {kind.statement: kind.origin for kind in EVIDENCE_KINDS.values()}
        assert origin_of == {
            "record": "mapping",
            "content": "mapping",
            "place": "coordinates",
            "keys": "attachment",
            "shared_identifier": "attachment",
        }
        # the rows that select among genes, list a gene that never votes, or show a record that decides nothing take
        # no step of a path
        assert {name for name, kind in EVIDENCE_KINDS.items() if kind.step is None} == {
            "nearest_place",
            "part",
            "record_key",
        }

    def test_what_decides_an_answer_is_a_statement_the_same_release_or_a_tie(self):
        """``decided_by`` has one word per kind of statement that decides, one for the release's own table and a tie.

        The records of other databases (the statement ``keys``) are evidence that decides nothing.
        """
        assert list(DECIDED_BY) == ["same_release", *(s for s in STATEMENTS if s != "keys"), "tie"]
        assert list(AGREEMENTS) == ["corroborated", "single", "contested"]
        assert list(PLACE_CLASSES) == ["identical", "half", "overlap", "apart"]
        assert list(ASSEMBLY_RELATIONS) == ["same", "chain", "none"]

    def test_the_class_of_an_answer_is_a_label_of_its_four_parts(self):
        """The class joins what decided, the agreement, the assemblies and the fork; nothing where a part is missing."""
        assert class_of("content", "contested", "same", True) == "content/contested/same/fork"
        assert class_of("record", "single", "chain", False) == "record/single/chain/no_fork"
        for parts in (
            (None, "single", "same", False),
            ("record", None, "same", False),
            ("record", "single", None, False),
        ):
            assert class_of(*parts) is None
        assert class_of("record", "single", "same", None) is None
        with pytest.raises(errors.IntegrityError, match="outside its vocabulary"):
            class_of("bridge_gap", "single", "same", False)

    def test_no_word_of_the_vocabulary_states_a_bridge_or_a_release_distance(self):
        """The link through an identifier two genes carried is ``shared_identifier`` everywhere, without a gap."""
        words = set(STEP_KINDS) | set(STEP_REASONS) | set(NOTE_CODES) | set(EVIDENCE_KINDS) | set(DECIDED_BY)
        assert not [word for word in words if "bridge" in word or "gap" in word]
        assert "shared_identifier" in STEP_KINDS and "record_key" not in STEP_KINDS
        assert {"shared_identifier_out", "shared_identifier_in"} <= set(STEP_REASONS)
        assert {"shared_identifier", "shared_identifier_beside", "places_unknown"} <= set(NOTE_CODES)
        fields = {field.name for field in dataclasses.fields(Candidate)}
        assert not {"bridges", "bridge_gap"} & fields and {"links", "route", "content"} <= fields
        assert {field.name for field in dataclasses.fields(ExplainedPath)} == {
            "nodes",
            "steps",
            "shared_identifiers",
            "refused",
        }
        assert SHARED_IDENTIFIER_RULES_TAKEN < set(SHARED_IDENTIFIER_RULES)
        assert not hasattr(results, "CRITERIA") and not hasattr(results, "LINK_KINDS")
        assert not hasattr(results, "BridgeCheck") and not hasattr(results, "BRIDGE_RULES")

    def test_the_notes_of_the_rules_are_codes_with_a_tone(self):
        """The notes of a dissent, and of the stated exceptions are codes with a tone."""
        warnings = {
            "contested",
            "id_kept_content_moved",
            "record_contradicted",
            "gene_at_old_place",
        }
        assert {code: NOTE_CODES[code].tone for code in warnings} == dict.fromkeys(warnings, "warning")
        assert list(STANDARD_COLUMNS)[8:12] == ["route", "change", "class", "record_answer"]

    def test_the_join_classes(self):
        """The report classes of a join are those of the design."""
        assert list(REPORT_CLASSES["join"]) == [
            "kept",
            "lost_by_id",
            "lost_by_symbol",
            "restored",
            "another_gene_by_symbol",
            "merged_in_list",
            "tie",
            "unresolved",
            "not_found",
            "error",
        ]
        assert set(REPORT_CLASSES) == {"join", "crosswalk", "vocab"}
        assert all(list(classes)[-1] == "error" for classes in REPORT_CLASSES.values())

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

    def test_the_genes_of_a_tie_are_told_from_the_decision_s_by_a_set(self):
        """The best candidates' genes outside the decision's are told apart by one set of the decision's genes.

        Not by a search of its tuple for each gene, which made the genes of a tie cost the square of its size.
        """

        class Searched(tuple):
            searches = 0

            def __contains__(self, item):
                type(self).searches += 1
                return super().__contains__(item)

        tie = result(
            (candidate("G.1", "S"), candidate("H.1", "T"), candidate("K.1", "U")),
            status="tie",
            answer_genes=Searched(("G.1",)),
            answer_read=("G.1",),
        )
        assert tie.genes == ("G.1", "H.1", "K.1")
        assert Searched.searches == 0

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
        assert summary["decided_by"] == {**dict.fromkeys(DECIDED_BY, 0), "none": 3}
        assert summary["agreement"] == {**dict.fromkeys(AGREEMENTS, 0), "none": 3}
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
        """A gene's life reads back equal: its ranges, the release that drops it, every kind of link, a missing score."""
        place = GenePlace(assembly=38, region="1", start=10, end=20, strand=1, releases=((100, 101),), reference=True)
        life = GeneLife(
            gene="G",
            organism="homo_sapiens",
            active=((99, 101), (104, 104)),
            retired=105,
            versions=(
                GeneVersion("G.1", ((99, 101),), (), (place,)),
                GeneVersion("G.2", ((104, 104),), ((104, 104),), ()),
            ),
            names=(NameMatch("S", "G.1", "HGNC Symbol", False, (100, 101)),),
            within=(PathStep(kind="self_loop", source="G.1", target="G.1", key=1, old_release=99, new_release=100),),
            before=(PathStep(kind="history", source="F.1", target="G.1", old_release=98, new_release=99, merges=1),),
            after=(
                PathStep(kind="history", source="G.1", target="H.1", old_release=101, new_release=102, weight=None),
            ),
        )
        assert round_trip(life) == life
        assert round_trip(dataclasses.replace(life, retired=None)).retired is None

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


class TestEvidence:
    """The rows of evidence of an answer, and what a result says of its decision."""

    @staticmethod
    def rows() -> tuple[EvidenceRow, ...]:
        """The rows of an answer by hand: the record names A itself, the content and the place name B."""
        return (
            EvidenceRow("kept_transcript", "A.1", "B.1", ("T1", "T2"), (), 4, 9, True),
            EvidenceRow("transcript_history", "A.1", "B.1", ("T3",), (("T3.1", "T9.1", 5, 6, 0.97, None),), 4, 9, True),
            EvidenceRow("same_coordinates", "A.1", "B.1", (), (), 4, 9, True, "identical"),
            EvidenceRow("same_id", "A.1", "A.2", (), (), 4, 9, True),
            EvidenceRow("gene_record", "A.1", "A.2", (), (("A.1", "A.2", 5, 6, None, 3),), 4, 9, True),
        )

    def test_a_row_names_its_statement_and_origin_and_refuses_unknown_words(self):
        """A row's statement and origin follow from its kind; a kind or a place outside the vocabulary is refused."""
        kept, by_record, place, same, record = self.rows()
        assert (kept.statement, kept.origin) == (by_record.statement, by_record.origin) == ("content", "mapping")
        assert (place.statement, place.origin, place.place) == ("place", "coordinates", "identical")
        assert (same.statement, record.statement, record.origin) == ("record", "record", "mapping")
        with pytest.raises(errors.IntegrityError, match="not one of EVIDENCE_KINDS"):
            EvidenceRow("bridge", "A.1", "B.1", (), (), 4, 9, True)
        with pytest.raises(errors.IntegrityError, match="not one of PLACE_CLASSES"):
            EvidenceRow("nearest_place", "A.1", "B.1", (), (), 4, 9, False, "near")

    def test_a_result_carries_its_evidence_its_decision_and_the_records_own_answer(self):
        """By hand, the content decides against the record; the record's answer and the dissent stand beside it.

        Fails if a field of the decision, the record's own answer or the rows of evidence is lost or renamed.
        """
        answered = result(
            candidates=(candidate("B.1", "B.1"), candidate("A.2", "A.2", best=False)),
            decided_by="content",
            record_answer=("A.2",),
            agreement="contested",
            origins_for=("mapping", "coordinates"),
            origins_against=("mapping",),
            assembly_relation="same",
            fork=False,
            evidence=self.rows(),
        )
        assert answered.answer_class == "content/contested/same/no_fork"
        assert [row.kind for row in answered.evidence_of("B.1")] == [
            "kept_transcript",
            "transcript_history",
            "same_coordinates",
        ]
        assert [row.kind for row in answered.evidence_of("A.2")] == ["same_id", "gene_record"]
        assert answered.evidence_of("C.1") == ()
        assert answered.record_answer == ("A.2",) and answered.gene == "B.1"  # a departure, never silent
        back = round_trip(answered)
        assert back == answered and back.evidence[1].events == (("T3.1", "T9.1", 5, 6, 0.97, None),)
        assert back.evidence[4].events[0][5] == 3 and isinstance(back.evidence[0].objects, tuple)

    def test_a_result_of_an_engine_that_states_nothing_has_no_class(self):
        """Where the conversion states neither decision nor evidence, the fields are ``None`` or empty."""
        plain = result()
        assert (plain.decided_by, plain.record_answer, plain.agreement) == (None,) * 3
        assert (plain.origins_for, plain.origins_against, plain.evidence) == ((), (), ())
        assert (plain.assembly_relation, plain.fork, plain.answer_class) == (None, None, None)
        assert round_trip(plain) == plain

    @pytest.mark.parametrize(
        "more",
        [
            {"decided_by": "bridge_gap"},
            {"decided_by": "display_name"},
            {"agreement": "confirmed"},
            {"assembly_relation": "lifted"},
            {"origins_for": ("record",)},
            {"origins_against": ("sequence",)},
        ],
    )
    def test_a_result_refuses_a_word_outside_the_vocabulary(self, more):
        """A criterion of the earlier ranking, or any other word outside its table, is no value of a result."""
        with pytest.raises(errors.IntegrityError):
            result(**more)

    def test_a_candidate_states_its_links_and_content(self):
        """A candidate's links are kinds of evidence; its share of the content reads back."""
        made = dataclasses.replace(
            candidate("B.1", "B.1"),
            links=("kept_transcript", "same_coordinates"),
            route=route_of(["kept_transcript", "same_coordinates"]),
            content=(7, 8),
        )
        assert made.route == "transcript_record"
        back = Candidate.from_dict(json.loads(json.dumps(made.to_dict(), allow_nan=False)))
        assert back == made and back.content == (7, 8)

    def test_the_check_of_a_shared_identifier_reads_back(self):
        """The explained path lists the links through a shared identifier that the search considered."""
        check = SharedIdentifierCheck("A.1", "B.1", "places_overlap", True, (("123", "places_overlap"),))
        path = ExplainedPath(nodes=(), steps=(), shared_identifiers=(check,))
        assert ExplainedPath.from_dict(json.loads(json.dumps(path.to_dict()))) == path
