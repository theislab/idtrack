"""The typed results of IDTrack's public calls, and the words every output of IDTrack uses.

Every result is plain data: strings, integers, floats (never NaN or infinity: a missing number is ``None``),
booleans, ``None``, tuples and nested results. ``to_dict()`` turns a result into ``dict``/``list``/scalars that
``json.dumps(..., allow_nan=False)`` writes, and ``from_dict()`` reads it back into an equal result. The results
that hold tables (:py:class:`JoinReport`, :py:class:`Crosswalk`, :py:class:`VocabularyMap`,
:py:class:`VocabularyCard`) hold pandas and NumPy objects and are written by their own methods instead; a join's report
and a crosswalk also have ``to_dict()`` and ``from_dict()``, their frames written as lists of row objects.

**One vocabulary.** Every row IDTrack writes carries the same fields with the same words, each word defined once
here, with its meaning, as a table a program can read:

- :py:data:`STATUSES`: what came back (``converted``, ``tie``, ``no_target``, ``unresolved``, ``not_found``,
  ``unknown_version``, ``error``);
- :py:data:`ROUTES`: what the answer rests on (``same_id``, ``gene_record``, ``transcript_record``, ``inferred``);
- :py:data:`CHANGES`: what became of the identifier between the release it was read at and the target;
- :py:data:`NOTE_CODES` with :py:data:`NOTE_TONES`: what a reader should weigh, as :py:class:`Note` objects;
- :py:data:`REPORT_CLASSES`: the classes of the reports of joins, crosswalks and vocabularies;
- :py:data:`STATEMENTS`, :py:data:`ORIGINS` and :py:data:`EVIDENCE_KINDS`: the kinds of statement an answer is
  decided by, the independent origins behind them, and the kinds of the rows of evidence (:py:class:`EvidenceRow`);
  :py:data:`DECIDED_BY` and :py:data:`AGREEMENTS`: which kind decided, and how many origins agree;
- :py:data:`STEP_KINDS`, :py:data:`STANDARD_COLUMNS` and the other tables below.

**The results.**

- :py:class:`ConversionResult`: one identifier converted (:py:meth:`idtrack.API.convert`). Its
  :py:attr:`~ConversionResult.candidates` are every target the search reached, the answer's first and marked
  (:py:attr:`Candidate.best`), then the others by the strongest kind of statement that names them; ``best`` and ``all``
  are two views of the one search (:py:meth:`ConversionResult.view`). :py:attr:`~ConversionResult.decided_by` names the
  kind of statement that produced the answer, :py:attr:`~ConversionResult.record_answer` what Ensembl's gene record
  alone gives, :py:attr:`~ConversionResult.agreement` how many independent origins agree, and
  :py:attr:`~ConversionResult.evidence` the rows a program can check; :py:attr:`~ConversionResult.status` says what came
  back and :py:attr:`~ConversionResult.notes` say, in words, what a reader should weigh.
- :py:class:`ConversionTable`: the results of a batch (:py:meth:`idtrack.API.convert_many`), with the
  :py:class:`Provenance` of the call.
- :py:class:`ExplainedPath`: the path of every candidate as data, one graph per conversion (nodes and steps),
  with every link through a shared identifier the search considered and the rule that took or refused it
  (:py:class:`SharedIdentifierCheck`).
- :py:class:`GraphDescription`: what a loaded graph holds, without the network.
- :py:class:`NameMatch`: a name of an external database attached to a gene at releases.
- :py:class:`ReleaseDate`: the month Ensembl published a release (:py:mod:`idtrack.releases`).
- :py:class:`GeneList`, :py:class:`ListDate`: a gene list as read from a file, and the dating of a list.
- :py:class:`JoinReport`, :py:class:`Crosswalk`, :py:class:`VocabularyMap`, :py:class:`VocabularyCard`,
  :py:class:`GeneLife`: the results of joining two lists, of a whole-release table, of mapping onto a model's
  vocabulary, of describing a vocabulary and of one gene's life over the releases (:py:meth:`idtrack.API.gene_page`).

This module imports only :py:mod:`idtrack.errors` (and, to read a result back, :py:mod:`idtrack.releases` for
:py:class:`idtrack.releases.ReleaseRange`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
import typing
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import IO, TYPE_CHECKING, Any, overload

from idtrack.errors import IntegrityError, InvalidArgumentError

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from idtrack.releases import ReleaseRange

#: What came back for one identifier (:py:attr:`ConversionResult.status`): status to meaning.
STATUSES: dict[str, str] = {
    "converted": "One gene at the target release, and its id in the database asked.",
    "tie": "Several genes (or several ids of one gene) that the evidence cannot rank, returned together, never chosen among.",
    "no_target": (
        "A gene was reached, but it has no id in the database asked at the target release; the candidates hold the "
        "genes."
    ),
    "unresolved": (
        "The identifier is in the graph, but neither a recorded nor an inferred link leads from it to a gene at the "
        "target release."
    ),
    "not_found": "The string is no identifier of the graph at any release.",
    "unknown_version": "An Ensembl id or a sequence accession with a version the graph does not hold.",
    "error": "In a batch, the conversion of this item raised an error (a missing value, an exceeded budget).",
}

#: What an answer rests on (:py:attr:`ConversionResult.route`, :py:attr:`Candidate.route`): route to meaning, from the
#: strongest to the weakest. The strongest kind of evidence that names a gene gives its route (:py:func:`route_of`).
ROUTES: dict[str, str] = {
    "same_id": (
        "The identifier is the answer's gene id (a version of it), or a name of it at the release read: no link "
        "between two gene ids."
    ),
    "gene_record": "Every link between two gene ids is an event of Ensembl's gene id history.",
    "transcript_record": (
        "The answer is Ensembl's own statement at another level: the gene that holds, at the target release, the "
        "transcripts of the gene read, each carried by its own stable id or by its own recorded events (a translation "
        "where its transcript cannot be carried)."
    ),
    "inferred": (
        "The answer is IDTrack's inference where Ensembl's record ends: the gene at the identical place, or a gene "
        "that carried the same identifier."
    ),
}

#: What became of an identifier between the release it was read at and the target release
#: (:py:attr:`ConversionResult.change`): change to meaning.
CHANGES: dict[str, str] = {
    "unchanged": "The same gene id (versions apart), and a name typed is still a name of it at the target release.",
    "renamed": (
        "The same gene; the name typed is no longer its name at the target release, and the organism's name authority "
        "gives it to no other gene there."
    ),
    "reassigned": (
        "The string typed names, by the organism's name authority, another gene at the target release than the answer."
    ),
    "replaced": "The answer is another gene id, reached by one chain of links without a split or a merge.",
    "split": (
        "Ensembl's record (not through an inferred link) leads the entry gene to several genes at the target release "
        "(the answer is one of them, or a tie)."
    ),
    "merged": (
        "Ensembl's history passes other genes into the answer's lineage (a merge; walking back, the other successors of "
        "a split)."
    ),
    "retired": "No gene at the target release (the status is ``unresolved``).",
}

#: How much a :py:class:`Note` weighs: tone to meaning.
NOTE_TONES: dict[str, str] = {
    "warning": "It changes how far the answer can be trusted: read it before using the answer.",
    "fact": "It says what happened, and does not change how far the answer can be trusted.",
}


@dataclass(frozen=True)
class NoteCode:
    """The tone, the meaning and the title of a code of :py:data:`NOTE_CODES`.

    Attributes:
        tone (str): A key of :py:data:`NOTE_TONES`.
        meaning (str): What a note of the code says, in general words (a note's own text gives the row's values).
        title (str): A few plain words that name the note where its sentence does not fit (a column of a table, a
            label): at most 28 characters, no final period. A note of a result does not carry it; it is read here by
            the note's code.
    """

    tone: str
    meaning: str
    title: str


#: What a reader should weigh about one answer (:py:attr:`Note.code`): code to its tone, meaning and title. The first
#: codes say why a result has no target, or answers another question than the one asked; the others describe the
#: reading, the path and the answer.
NOTE_CODES: dict[str, NoteCode] = {
    # why there is no target, or another question was answered
    "not_in_graph": NoteCode(
        "fact", "The identifier is not an identifier of this graph at any release.", "not in the graph"
    ),
    "unknown_version": NoteCode(
        "fact",
        "The identifier is an Ensembl id, or a sequence accession, with a version this graph does not hold.",
        "version not held",
    ),
    "not_an_id_of_database": NoteCode(
        "fact",
        "The identifier is an Ensembl id, not an id of the database named as its source.",
        "not an id of that database",
    ),
    "never_active": NoteCode(
        "fact",
        "The identifier is never active on the assemblies that serve the releases of this graph.",
        "never active",
    ),
    "no_gene_at_start": NoteCode(
        "fact", "At the release it is read at, the identifier is attached to no gene.", "attached to no gene"
    ),
    "no_path_to_target": NoteCode(
        "fact",
        "Neither Ensembl's record nor an inferred link allowed leads to a gene at the target release.",
        "no gene reached",
    ),
    "no_id_in_final_database": NoteCode(
        "fact", "The genes reached have no id in the database asked.", "no id in the database asked"
    ),
    "error": NoteCode(
        "warning", "The conversion of this identifier raised an error (see `error`).", "conversion error"
    ),
    "read_at_another_release": NoteCode(
        "warning",
        "The graph does not hold the identifier at the release given (`read_at_given`); it was read where the graph "
        "holds it (`read_at`), so the answer is what the identifier meant there, which can be another gene than the "
        "one it meant at the release given.",
        "read at another release",
    ),
    "version_not_judged": NoteCode(
        "fact",
        "The version written after the accession was not judged: Ensembl's records hold only an edit counter of the "
        "records of its database, not a version of the sequence; the accession was read without it.",
        "version not judged",
    ),
    # how the identifier was read
    "match_synonym": NoteCode(
        "warning", "The identifier was read as a synonym, not as the name or id itself.", "read as a synonym"
    ),
    "match_copy": NoteCode(
        "warning",
        "The item was read as the copy of another item of the batch (a name with a suffix that single-cell tools "
        "append to make names unique).",
        "read as another item's copy",
    ),
    "match_case": NoteCode("warning", "The identifier matched only without letter case.", "read without letter case"),
    "match_separator": NoteCode(
        "warning", "The identifier matched only with its separators taken as one.", "separators taken as one"
    ),
    "match_version_newer_than_graph": NoteCode(
        "warning",
        "The identifier's version is newer than any version the graph holds: it was read as the latest version held.",
        "version newer than the graph",
    ),
    "match_unicode": NoteCode("fact", "The identifier was read after a Unicode normalisation.", "Unicode normalised"),
    "match_punctuation": NoteCode(
        "fact", "The identifier was read with stray punctuation removed.", "punctuation removed"
    ),
    "match_par_y": NoteCode(
        "fact",
        "A gene's copy on the Y chromosome's pseudoautosomal region was read as its gene.",
        "Y copy read as its gene",
    ),
    "match_lrg": NoteCode("fact", "An LRG record was read as the gene it describes.", "LRG record read as its gene"),
    "match_isoform": NoteCode(
        "fact",
        "An isoform accession, a record of the graph without links, was read as written: the genes that hold it.",
        "isoform read as written",
    ),
    "match_isoform_entry": NoteCode(
        "warning",
        "An isoform accession that no translation holds at the release read was read as its entry.",
        "isoform read as its entry",
    ),
    "match_embedded": NoteCode(
        "fact",
        "An identifier inside a longer string (a label that embeds it, a header) was read as that identifier.",
        "embedded identifier",
    ),
    "bare_number": NoteCode(
        "warning",
        "The identifier is a bare number, read in every database whose ids are numbers, and the graph holds it only "
        "at an earlier release than the target: it was read as an id of a database of that time, which may not be the "
        "one meant.",
        "number of an earlier release",
    ),
    "number_read": NoteCode(
        "fact",
        "The identifier is a bare number, read in every database whose ids are numbers; naming the database "
        "(`from_database`) reads it in one database only.",
        "number read in each database",
    ),
    "other_release": NoteCode(
        "warning",
        "At other releases the same string is read otherwise and answers other genes than the best answer, part of "
        "it, or none: a list made at that time means those.",
        "other releases, other genes",
    ),
    "other_release_same_gene": NoteCode(
        "fact",
        "At other releases the same string is read otherwise but answers the same genes as the best answer.",
        "other releases, same genes",
    ),
    "other_reading": NoteCode(
        "warning",
        "The same string is also read as another identifier, with another answer (`other_readings` give each, with "
        "its reason: among them a name that is also a recorded synonym of another gene).",
        "another reading",
    ),
    "other_reading_not_followed": NoteCode(
        "warning",
        "The same string has another reading (a meaning of other releases, or another identifier) whose search needs "
        "more than its budget: the answer does not rest on it, and the genes it would answer are not listed.",
        "a reading not followed",
    ),
    "also_read_same_step": NoteCode(
        "fact", "The same string is also read as another identifier at the same step.", "also read at the same step"
    ),
    "spreadsheet_date": NoteCode(
        "warning",
        "The string is of a form a spreadsheet gives a symbol it read as a date; the symbols it can be are reported as "
        "other readings, never as the answer.",
        "spreadsheet date",
    ),
    "greek_letter": NoteCode(
        "warning",
        "The string holds a Greek letter; read with the letter as its Latin initial, it names the genes reported as "
        "other readings, never as the answer.",
        "Greek letter",
    ),
    "answers_differ_in_range": NoteCode(
        "warning",
        "The identifier was read at a range of releases and its answers differ inside the range: the answer is the "
        "tie of those answers, and the note names which release gives which gene.",
        "answers differ in the range",
    ),
    # what the answer is made of
    "tie": NoteCode(
        "warning", "Several genes (or ids) that the evidence cannot rank; the note says what each rests on.", "tie"
    ),
    "renamed": NoteCode(
        "fact", "The name typed is a former name of the answer gene, which carries another name today.", "former name"
    ),
    "name_now_another_gene": NoteCode(
        "warning",
        "At the target release, the name typed is the organism's name authority's symbol of a gene outside the best "
        "answer, and no gene of the best answer carries it: the name was followed with its gene from the release it "
        "was read at, and at the target release the authority gives it to another gene.",
        "name now another gene's",
    ),
    "name_elsewhere": NoteCode(
        "warning",
        "The name is read through several databases at the release read, but the best answer through some of them "
        "only, and no gene of it has the name from a name authority or as Ensembl's display name: the databases left "
        "out give the name to other genes.",
        "other databases, other genes",
    ),
    "replaced": NoteCode(
        "fact", "The answer is another gene id than the one read, by one chain of links.", "replaced by another id"
    ),
    "split": NoteCode(
        "warning",
        "The gene read leads to several genes at the target release; the answer is one of them, or a tie.",
        "split into several genes",
    ),
    "merged": NoteCode(
        "fact",
        "The answer gene also receives other genes of the release read (a merge of Ensembl's).",
        "other genes merged in",
    ),
    "lowest_score": NoteCode(
        "fact",
        "The lowest of Ensembl's mapping scores on the best answer's path, stated exactly.",
        "lowest Ensembl score",
    ),
    "places_apart": NoteCode(
        "warning",
        "A step of Ensembl's history on the best answer's path joins two genes that do not lie at one place: the "
        "path follows Ensembl's record, which moved the gene.",
        "step to another place",
    ),
    "gene_at_old_place": NoteCode(
        "warning",
        "Ensembl's gene record names one gene, which is the answer, while another gene lies at the identical place of "
        "the gene read: that gene is listed as another candidate, and the answer is contested.",
        "other gene at the old place",
    ),
    "contested": NoteCode(
        "warning",
        "A kind of statement below the one that decided the answer names only other genes: the answer stands, and "
        "the note names the kind and the genes.",
        "a lower statement disagrees",
    ),
    "id_kept_content_moved": NoteCode(
        "warning",
        "The gene id read is still listed at the target release, but one other gene holds strictly more of the "
        "transcripts it had at the release read: within one assembly, with a release given, the answer is a tie of "
        "the id and that gene, the id first (Ensembl's record names the id); across a change of assembly the id "
        "stands and the other gene is a candidate.",
        "id kept, transcripts moved",
    ),
    "record_contradicted": NoteCode(
        "warning",
        "Ensembl's gene record names one gene of another id, and, with a release given and within one assembly, one "
        "other gene holds strictly more of the transcripts the gene read had: the record's gene stands, and the other "
        "is a candidate.",
        "record against transcripts",
    ),
    "history_places_unknown": NoteCode(
        "fact",
        "A step of Ensembl's history on the best answer's path joins genes whose places cannot be compared (never on "
        "one assembly at one time, and nothing tells them apart); the path follows Ensembl's record.",
        "history step, places unknown",
    ),
    "mitochondrial_genome": NoteCode(
        "warning",
        "Ensembl's gene record names a gene only across the mitochondrial genome and a nuclear sequence (Ensembl gave "
        "the id of a gene of one to a gene of the other): the two are not one gene, so it counts for nothing (nor "
        "does a transcript held across the two); it stays in the record's own answer and in the rows of evidence.",
        "record across two genomes",
    ),
    "transcript_record": NoteCode(
        "warning",
        "Ensembl's gene record is silent or names several genes; the answer is the gene that holds the transcripts of "
        "the gene read at the target release (Ensembl's record at the level of the transcript).",
        "record of the transcripts",
    ),
    "same_coordinates": NoteCode(
        "warning",
        "Ensembl's record of the gene and of its transcripts ends; the answer lies at exactly the same place "
        "(IDTrack's inference).",
        "gene at the identical place",
    ),
    "shared_identifier": NoteCode(
        "warning",
        "The best answer is reached through a shared identifier: where every other kind of statement is silent, the "
        "answer is another gene that carried the same identifier, where their places overlap or cannot be compared. "
        "That is IDTrack's inference, not Ensembl's record.",
        "through a shared identifier",
    ),
    "shared_identifier_beside": NoteCode(
        "warning",
        "A link through a shared identifier on the best answer's path joins two genes that both exist at one release: "
        "the gene it enters lived beside the gene it leaves rather than after it.",
        "both carriers at one release",
    ),
    "places_unknown": NoteCode(
        "warning",
        "A link through a shared identifier on the best answer's path joins genes whose places cannot be compared, so "
        "it was taken without a check of places.",
        "shared id, places unknown",
    ),
    "outside_reference": NoteCode(
        "warning",
        "Every gene of the best answer lies outside the reference sequence at the target release (on a haplotype, a "
        "patch or an alternative locus).",
        "outside the reference",
    ),
    "answer_gene_without_id": NoteCode(
        "warning",
        "A gene of the answer has no id in the database asked for at the target release: it stays in the answer's "
        "genes and its evidence, and the targets are those of the other genes of the answer.",
        "answer gene without an id",
    ),
    "listed_as_copy": NoteCode(
        "fact",
        "The best answer is also listed among the copies the result sets apart (`alternative_locus_genes`): code that "
        "drops the genes of that list would drop it.",
        "also listed as a copy",
    ),
    # the ids in the database asked
    "final_other_release": NoteCode(
        "warning",
        "The id in the database asked is attached, at the target release, to a transcript or translation the gene had "
        "at another release, not to the gene itself.",
        "attached via another release",
    ),
    "one_gene": NoteCode(
        "fact",
        "The targets are every id the best gene carries in the database asked: IDTrack converts at the level of the "
        "gene.",
        "every id of the gene",
    ),
    "projected_symbols": NoteCode(
        "fact",
        "The database asked is a symbol database that is not the organism's name authority: it holds another "
        "authority's symbols as Ensembl projects them onto the organism's genes.",
        "projected symbols",
    ),
    "cross_reference": NoteCode(
        "fact",
        "The answer is read through, or answers in, a database of accessions: its ids reach the graph as Ensembl's "
        "cross-references, so an id answers the gene Ensembl gives it.",
        "cross-reference",
    ),
    "target_at_other_releases": NoteCode(
        "fact",
        "No gene of the answer has an id in the database asked at the target release, but the database gives the "
        "gene ids at other releases.",
        "ids at other releases",
    ),
}

#: The note codes that say why a result has no target or answers another question than the one asked, in the order in
#: which a result lists them (:py:attr:`ConversionResult.notes`).
STATUS_NOTE_CODES: tuple[str, ...] = (
    "not_in_graph",
    "unknown_version",
    "not_an_id_of_database",
    "never_active",
    "no_gene_at_start",
    "no_path_to_target",
    "no_id_in_final_database",
    "error",
    "read_at_another_release",
    "version_not_judged",
)

#: Why a step of an explained path was taken (:py:attr:`PathStep.reason`).
STEP_REASONS: dict[str, str] = {
    "identity": "The gene exists at the target release.",
    "entry": "The identifier is attached to this gene at the release it is read at.",
    "new_version": "Ensembl's id history: a new version of the id.",
    "replaced": "Ensembl's id history: the id was replaced by another.",
    "split": "Ensembl's id history: a split.",
    "merge": "Ensembl's id history: a merge.",
    "split_and_merge": "Ensembl's id history: a split and a merge.",
    "self_loop": "Ensembl re-mapped the gene to itself with a score.",
    "shared_identifier_out": (
        "The history reaches no gene at the target release: the walk leaves the gene through an id it carries."
    ),
    "shared_identifier_in": "The walk enters another gene that carries the same id.",
    "kept_transcript": "The gene holds, at the target release, transcripts of the gene read by their own stable ids.",
    "transcript_history": (
        "Transcripts of the gene read lead, by their own recorded events, to transcripts of the gene."
    ),
    "kept_translation": (
        "The gene holds, at the target release, translations of the gene read by their own stable ids (standing for "
        "transcripts that cannot be carried)."
    ),
    "translation_history": (
        "Translations of the gene read lead, by their own recorded events, to translations of the gene."
    ),
    "same_coordinates": "The gene lies at the identical place of the gene read.",
    "final": "The gene carries the id in the final database at the target release.",
    "final_other_release": (
        "The id is attached at the target release to a transcript or translation the gene had at another release."
    ),
    "mitochondrial_genome": (
        "Refused: Ensembl's history gives the id of a gene of the mitochondrial genome to a gene of a nuclear sequence, "
        "or the reverse; that is no lineage, and the walk does not follow it."
    ),
}

#: A short title of each reason of :py:data:`STEP_REASONS`, where its sentence does not fit (a column, a label): reason
#: to title, at most 28 characters. A step of a result does not carry it; it is read here by the step's reason.
STEP_REASON_TITLES: dict[str, str] = {
    "identity": "gene at the target release",
    "entry": "reading of the identifier",
    "new_version": "new version",
    "replaced": "replacement",
    "split": "split",
    "merge": "merge",
    "split_and_merge": "split and merge",
    "self_loop": "gene mapped to itself",
    "shared_identifier_out": "leaving through a shared id",
    "shared_identifier_in": "entering through a shared id",
    "kept_transcript": "kept transcript",
    "transcript_history": "transcript history",
    "kept_translation": "kept translation",
    "translation_history": "translation history",
    "same_coordinates": "identical place",
    "final": "id in the database asked",
    "final_other_release": "attached via another release",
    "mitochondrial_genome": "step across two genomes",
}

#: Where two genes lie relative to each other (:py:attr:`SharedIdentifierCheck.places` and :py:attr:`PathStep.places`), from
#: the places the graph holds (:py:meth:`idtrack.TheGraph.places`). Two places are compared base by base on one
#: assembly and on its reference sequence (they overlap when they share a base on one sequence region and one strand),
#: and across an assembly change where Ensembl's mapping of the two assemblies carries the earlier place onto the later
#: assembly; a copy on a patch or haplotype is compared by the reference region its assembly exception replaces; across
#: assemblies otherwise, two genes that lie on chromosomes or the mitochondrial genome only, on sequences of different
#: names, lie apart (:py:func:`idtrack.graph.genes.relation`).
PLACE_RELATIONS: dict[str, str] = {
    "places_overlap": (
        "On one assembly the two genes overlap (one sequence region, one strand), or a place carried onto the other's "
        "assembly by Ensembl's mapping of the two assemblies overlaps it."
    ),
    "places_apart": (
        "On one assembly the two genes do not overlap: another sequence region, another strand, or apart; or a place "
        "carried onto the other's assembly by Ensembl's mapping of the two assemblies shares no base with it; or a "
        "copy's reference region (Ensembl's assembly exception) shares no base with the other gene; or, on two "
        "assemblies that no published mapping joins, they lie on chromosomes of different names (the mitochondrial "
        "genome against a chromosome among them), which no assembly change turns one into the other."
    ),
    "other_assemblies": (
        "The two genes never lie on one assembly at the same time, and nothing tells them apart (a sequence of one "
        "name, or a scaffold): their places cannot be compared."
    ),
    "outside_reference": (
        "A gene lies outside the reference sequence (a patch, a haplotype, an alternative locus, an LRG record), and "
        "nothing places it apart from the other gene (it lies inside its assembly exception's reference region, or it "
        "is an LRG record, which has none): its place is not compared base by base with the reference sequence."
    ),
    "no_place": "The graph holds no place for one of the two genes.",
}

#: Why a link through an identifier that two genes carried was taken or refused
#: (:py:attr:`SharedIdentifierCheck.through`). A shared identifier is evidence that one gene became the other only when
#: the id leaves one gene for the other at the same place.
SHARED_IDENTIFIER_RULES: dict[str, str] = {
    "places_overlap": (
        "Taken: the two genes overlap on one assembly, or Ensembl's mapping of their two assemblies carries one onto "
        "the other."
    ),
    "never_shared": (
        "Taken: the places of the two genes cannot be compared (two assemblies, a sequence of one name or a scaffold), "
        "and no release gives the id to both: the id left one gene for the other."
    ),
    "outside_reference": (
        "Taken: a gene lies outside the reference sequence (a copy on a patch, a haplotype, an alternative locus, an "
        "LRG record), where places are not compared, both genes carried the id at one release, and at every such "
        "release the genes that carried it are one gene: the copy and the gene it stands for."
    ),
    "synonym": "Refused: a synonym is no shared identifier (it names other genes too often to stand for one).",
    "places_apart": (
        "Refused: on one assembly the two genes do not overlap, or Ensembl's mapping of their two assemblies carries "
        "one elsewhere, or a copy's reference region does not hold the other gene, or on two assemblies that no "
        "published mapping joins they lie on chromosomes of different names."
    ),
    "shared_at_one_release": (
        "Refused: the graph holds no place of a gene (a graph made in memory) and both genes carry the id at one "
        "release, so it names two living genes, not one gene that became the other."
    ),
    "copy_id_of_several_genes": (
        "Refused: a gene lies outside the reference sequence, where places are not compared, and at a release at which "
        "both genes carried the id it named several genes (a family label, a shared alias): it does not say which "
        "gene the copy stands for."
    ),
    "mitochondrial_genome": (
        "Refused: the two genes share a stable id that Ensembl gave first to a gene of the mitochondrial genome and then "
        "to a gene of a nuclear sequence (or the reverse); they are two genes, and no id makes one the other (the "
        "history step between them is refused alike)."
    ),
    "copy_id_elsewhere": (
        "Refused: a gene lies outside the reference sequence, and no release gave the id to both genes: a copy stands "
        "for the gene that carries its names while it exists, not for a gene the id reached at another time."
    ),
}

#: The rules of :py:data:`SHARED_IDENTIFIER_RULES` under which the link is taken.
SHARED_IDENTIFIER_RULES_TAKEN: frozenset[str] = frozenset({"places_overlap", "never_shared", "outside_reference"})

#: The kinds of statement an answer is decided by, in the order in which they are read: statement to meaning. For a
#: gene read at one release and a target release, each names the genes of the target release it supports; the first
#: that names a gene gives the answer, and where it names several the answer is a tie of them, which no kind below it
#: separates (:py:attr:`ConversionResult.decided_by`). ``keys`` names no gene. ``shared_identifier`` is the last kind
#: and is asked only where every kind above it is silent.
STATEMENTS: dict[str, str] = {
    "record": (
        "The genes of the target release that Ensembl's gene-level events reach from the gene read; its own id where "
        "it is listed there."
    ),
    "content": (
        "The genes of the target release that hold the transcripts the gene had at the release read, each carried by "
        "its own stable id, else by its own recorded events; a translation stands for a transcript that cannot be "
        "carried."
    ),
    "place": (
        "The gene of the target release at the identical place of the gene read (one assembly, or carried by "
        "Ensembl's mapping of the assemblies)."
    ),
    "keys": (
        "The records of other databases the gene read held at the release read (a naming committee's record, the NCBI "
        "gene, a protein or transcript entry), on the genes another kind names that hold them at the target release; "
        "rows of evidence that name no gene and decide nothing."
    ),
    "shared_identifier": (
        "The genes that carried an identifier the gene read carried, where their places overlap or cannot be compared."
    ),
}

#: The independent origins behind the statements (:py:attr:`ConversionResult.origins_for`): origin to meaning.
#: Agreement is counted by origin, never by statement: the record and the content are one origin at two levels.
ORIGINS: dict[str, str] = {
    "mapping": "Ensembl's mapping of stable ids between releases: the gene record and the content.",
    "coordinates": "Where the genes lie on the genome: the place.",
    "attachment": (
        "The attachment of another database's record to a gene: the keys and a shared identifier (Ensembl's "
        "attachment and the database's own pair of one record count once)."
    ),
}


@dataclass(frozen=True)
class EvidenceKind:
    """What a kind of :py:data:`EVIDENCE_KINDS` is.

    Attributes:
        statement (str): The statement its rows belong to, a key of :py:data:`STATEMENTS`.
        origin (str): The origin behind it, a key of :py:data:`ORIGINS`.
        route (str): The route of an answer that rests on it first, a key of :py:data:`ROUTES`.
        step (str | None): The kind of the step that shows it on an explained path, a key of :py:data:`STEP_KINDS`;
            ``None`` for a kind no step shows.
        meaning (str): What a row of the kind says.
    """

    statement: str
    origin: str
    route: str
    step: str | None
    meaning: str


#: The kinds of the rows of evidence (:py:attr:`EvidenceRow.kind`, :py:attr:`Candidate.links`), the strongest first:
#: kind to what it is. A link between the gene read and a gene of the target release is a kind of evidence.
EVIDENCE_KINDS: dict[str, EvidenceKind] = {
    "same_id": EvidenceKind(
        "record",
        "mapping",
        "same_id",
        "identity",
        "The gene id read is listed at the target release (a version of it).",
    ),
    "gene_record": EvidenceKind(
        "record",
        "mapping",
        "gene_record",
        "history",
        "Events of Ensembl's gene id history lead from the gene read to the gene (each with its score and its fork).",
    ),
    "kept_transcript": EvidenceKind(
        "content",
        "mapping",
        "transcript_record",
        "kept_transcript",
        "Transcripts of the gene read are listed under the gene at the target release, by their own stable ids.",
    ),
    "transcript_history": EvidenceKind(
        "content",
        "mapping",
        "transcript_record",
        "transcript_history",
        "Transcripts of the gene read lead, by their own recorded events, to transcripts of the gene.",
    ),
    "kept_translation": EvidenceKind(
        "content",
        "mapping",
        "transcript_record",
        "kept_translation",
        "Translations standing for transcripts that cannot be carried are listed under the gene, by their own ids.",
    ),
    "translation_history": EvidenceKind(
        "content",
        "mapping",
        "transcript_record",
        "translation_history",
        "Translations standing for transcripts that cannot be carried lead, by their recorded events, to the gene.",
    ),
    "same_coordinates": EvidenceKind(
        "place", "coordinates", "inferred", "same_coordinates", "The gene lies at the identical place of the gene read."
    ),
    "nearest_place": EvidenceKind(
        "place",
        "coordinates",
        "inferred",
        None,
        "Among genes another kind names, the gene lies nearest the place of the gene read (a class of "
        "PLACE_CLASSES); it names no gene and decides nothing.",
    ),
    "part": EvidenceKind(
        "place",
        "coordinates",
        "inferred",
        None,
        "The gene only overlaps or contains the place of the gene read: a candidate, never the answer by that fact.",
    ),
    "record_key": EvidenceKind(
        "keys",
        "attachment",
        "inferred",
        None,
        "Records of other databases that the gene read held at the release read are the gene's at the release held; "
        "the row names no gene and decides nothing.",
    ),
    "shared_identifier": EvidenceKind(
        "shared_identifier",
        "attachment",
        "inferred",
        "shared_identifier",
        "The gene, or a gene whose record leads to it, carried identifiers that the gene read, or a gene its record "
        "leads to, carried, where a rule of SHARED_IDENTIFIER_RULES takes them.",
    ),
}

#: What decided an answer (:py:attr:`ConversionResult.decided_by`): word to meaning.
DECIDED_BY: dict[str, str] = {
    "same_release": (
        "The identifier was asked for the release it was read at: the answer is that release's own table (the rows of "
        "evidence are read and shown beside it)."
    ),
    "record": "Ensembl's gene record names the answer, one gene.",
    "content": (
        "Ensembl's gene record is silent; the transcripts of the gene read name one gene at the target release, the "
        "answer."
    ),
    "place": "Ensembl's gene record and the transcripts are silent; the gene at the identical place is the answer.",
    "shared_identifier": "A shared identifier produced the answer, where every kind of statement is silent.",
    "tie": (
        "The kind of statement that spoke first names several genes, or the first exception makes a tie of the id and "
        "the gene that holds more of its transcripts: the genes are returned together."
    ),
}

#: How many independent origins agree on an answer (:py:attr:`ConversionResult.agreement`): word to meaning.
AGREEMENTS: dict[str, str] = {
    "corroborated": "Two or three independent origins name the answer, and none that speaks names only other genes.",
    "single": "One origin names the answer, and none that speaks names only other genes.",
    "contested": "An origin that speaks names only other genes (the counts for and against are given).",
}

#: How near two places are (:py:attr:`EvidenceRow.place`), the nearest first: class to meaning. Only ``identical``
#: asserts that two genes are one; the others are rows of evidence on genes that another kind of statement names, and
#: decide nothing.
PLACE_CLASSES: dict[str, str] = {
    "identical": (
        "The same assembly (or carried by Ensembl's mapping of the assemblies), sequence region, strand, first and last "
        "base."
    ),
    "half": "On one strand of one sequence region, each place covers at least half of the other.",
    "overlap": "On one strand of one sequence region, the two places share a base.",
    "apart": (
        "On one assembly, or through Ensembl's mapping of the assemblies, the two places share no base on one strand "
        "of one sequence region; places on different sequence regions are compared only where both genes lie on the "
        "reference sequence, and a gene on a patch or an alternate locus only on its own region. It names no gene and "
        "selects none; no row of evidence carries it."
    ),
}

#: How the assembly of the release read relates to that of the target release
#: (:py:attr:`ConversionResult.assembly_relation`): relation to meaning.
ASSEMBLY_RELATIONS: dict[str, str] = {
    "same": "One assembly serves both releases.",
    "chain": (
        "Two assemblies, and Ensembl publishes a mapping of the earlier onto the later (directly, or through the "
        "assembly between them)."
    ),
    "none": "Two assemblies that no published mapping joins.",
}

#: The kinds of the steps of an explained path (:py:attr:`PathStep.kind`): kind to meaning. The path is the walk of
#: Ensembl's gene record; a step of another kind joins the gene read and the gene named, and its facts are the rows of
#: evidence of the candidate (:py:attr:`ConversionResult.evidence`).
STEP_KINDS: dict[str, str] = {
    "identity": "The gene is its own answer: it exists at the target release.",
    "entry": "From the identifier to the gene it stands for at the release it is read at.",
    "history": "An event of Ensembl's gene id history.",
    "self_loop": "A scored re-mapping of a gene to itself in Ensembl's history.",
    "transcript_history": "Transcripts of the gene lead, by their own recorded events, to transcripts of another gene.",
    "translation_history": "Translations of the gene lead, by their own recorded events, to translations of another gene.",
    "kept_transcript": "Transcript ids of the gene that Ensembl lists under another gene at the target release.",
    "kept_translation": "Translation ids of the gene that Ensembl lists under another gene at the target release.",
    "same_coordinates": "IDTrack's inference where Ensembl's record ends: the gene at exactly the same place.",
    "shared_identifier": (
        "One side of a link through a shared identifier (IDTrack's inference of the last kind): the path leaves a gene "
        "through an identifier it carries, or enters another gene that carries the same identifier."
    ),
    "final": "From the gene to its id in the database asked.",
    "final_other_release": (
        "From the gene to its id in the database asked, attached at the target release to a transcript or translation "
        "the gene had at another release."
    ),
}


def route_of(links: Iterable[str]) -> str | None:
    """Return the route of an answer from the kinds of evidence that name its gene: the strongest kind decides.

    The kinds are those of :py:data:`EVIDENCE_KINDS`, whose order is from the strongest to the weakest; the route is
    that of the first of the given kinds in that order (the first kind of statement to speak names the answer: a gene
    that Ensembl's record names is a recorded answer, however many weaker kinds agree).

    Args:
        links: Keys of :py:data:`EVIDENCE_KINDS`, in any order.

    Returns:
        str | None: A key of :py:data:`ROUTES`; ``None`` without a link.

    Raises:
        idtrack.errors.IntegrityError: For a kind that is not a key of :py:data:`EVIDENCE_KINDS`.
    """
    order = list(EVIDENCE_KINDS)
    strongest: int | None = None
    for link in links:
        if link not in EVIDENCE_KINDS:
            raise IntegrityError(f"An answer holds evidence of an unknown kind: {link!r}; known: {order}.")
        position = order.index(link)
        strongest = position if strongest is None else min(strongest, position)
    if strongest is None:
        return None
    return EVIDENCE_KINDS[order[strongest]].route


def class_of(
    decided_by: str | None, agreement: str | None, assembly_relation: str | None, fork: bool | None
) -> str | None:
    """Return the class of an answer: a label of what decided it, how many origins agree, the assemblies and the fork.

    The class is a function of the rows of evidence of an answer and of its two releases; it is a label, never a number.

    Args:
        decided_by: A key of :py:data:`DECIDED_BY`.
        agreement: A key of :py:data:`AGREEMENTS`.
        assembly_relation: A key of :py:data:`ASSEMBLY_RELATIONS`.
        fork: An event of the answer's evidence belongs to a fork.

    Returns:
        str | None: ``"<decided_by>/<agreement>/<assembly_relation>/<fork|no_fork>"``; ``None`` where one of the four
        is ``None``.

    Raises:
        idtrack.errors.IntegrityError: For a word outside its vocabulary.
    """
    if decided_by is None or agreement is None or assembly_relation is None or fork is None:
        return None
    for word, table in ((decided_by, DECIDED_BY), (agreement, AGREEMENTS), (assembly_relation, ASSEMBLY_RELATIONS)):
        if word not in table:
            raise IntegrityError(
                f"An answer's class holds a word outside its vocabulary: {word!r}; known: {list(table)}."
            )
    return f"{decided_by}/{agreement}/{assembly_relation}/{'fork' if fork else 'no_fork'}"


#: How an identifier matched the graph node it was read as (:py:attr:`ConversionResult.match`): the steps of name
#: resolution (:py:meth:`idtrack.graph.TheGraph.resolve_name`). A match is one step, after the prefixes of
#: :py:data:`MATCH_PREFIXES` that apply, each followed by ``:`` (``"unicode:punctuation:synonym:exact"``).
MATCH_STEPS: dict[str, str] = {
    "exact": "The identifier as written (for an external identifier: as a database wrote it at the release read).",
    "case": "The identifier when letter case is ignored.",
    "separator": "The identifier when '-', '_' and '.' are taken as one character (and letter case is ignored).",
    "version": (
        "A sequence accession with the version written after it, read where Ensembl's cross references attached that "
        "version."
    ),
    "version_newer_than_graph": (
        "An Ensembl id or a sequence accession with a version newer than every version the graph holds, read as its "
        "latest version (an id active, an accession attached, at the graph's last release)."
    ),
    "version_not_judged": (
        "A sequence accession with a version that is not judged: Ensembl's records hold only an edit counter of the "
        "records of its database (UniProt's entry version), so the accession is read without it."
    ),
}

#: What else a match says, as prefixes of :py:attr:`ConversionResult.match` in this order.
MATCH_PREFIXES: dict[str, str] = {
    "copy": (
        "In a batch: a name made unique by a single-cell tool (another item of the batch with -1, .1 or _1 appended, "
        "itself no exact name at the release it is read at alone); the result is that item's."
    ),
    "unicode": (
        "Unicode was normalised before matching: invisible and control characters (zero-width characters, byte-order "
        "marks, bidirectional marks, soft hyphens) removed, compatibility forms (NFKC: full-width letters and digits) "
        "and Unicode dashes read as their plain characters."
    ),
    "punctuation": (
        "Stray punctuation was removed before matching: quotes or brackets around the identifier, and the punctuation "
        "that ends a "
        "sentence, a clause or an item of a list at its end (a semicolon, comma, full stop, colon, exclamation or "
        "question mark)."
    ),
    "par_y": (
        "GENCODE's form of the Y copy of a pseudoautosomal gene (<id>_PAR_Y) was read as the gene's id; the Y copy is "
        "reported apart."
    ),
    "lrg": "An LRG record's id, answered with the gene the record describes.",
    "isoform": (
        "An isoform accession (<accession>-<n>) that the graph holds without links, read as written: the genes that "
        "hold it at the release read."
    ),
    "isoform_entry": (
        "An isoform accession (<accession>-<n>), read as its entry where no link of the isoform itself exists."
    ),
    "embedded": (
        "A label of a form that embeds another identifier of its database (measured in the graph: a prefix before the "
        "database's own accession), read as that identifier."
    ),
    "synonym": "A synonym that a database records for the gene, not the name the database gives it.",
}

#: Why a reading of an identifier is reported beside the one taken (:py:attr:`OtherReading.reason`).
READING_REASONS: dict[str, str] = {
    "symbol_without_case": (
        "In an organism whose symbols follow a letter-case convention, a string written otherwise that is not exactly "
        "a name is read first as a symbol of the organism without letter case, where that names exactly one gene; "
        "this reading came after it."
    ),
    "make_unique_suffix": (
        "The string ends in a suffix that single-cell tools append to make names unique (-1, .1, _1); reading it, "
        "with its separators taken as one or without letter case, as a synonym of another gene than the string before "
        "the suffix names is not taken."
    ),
    "other_release": (
        "The string means this identifier at other releases only (the releases listed), not at the release it was read "
        "at: what it meant at another time (a name of one gene then, a synonym of another gene now). Give "
        "from_release to read it there."
    ),
    "not_followed": (
        "The string has this other reading (for a meaning of other releases, at the releases listed), and the search "
        "that follows it to the target release needed more than its budget: its genes are not listed. The answer never "
        "rests on a reading beside it. Give from_release to read the string at a release of that meaning, and a larger "
        "budget_states to follow it."
    ),
    "unversioned_database": (
        "The string is an identifier followed by a version, and the identifier is, at the release read, also an id of a "
        "database that writes its ids without a version (an NCBI gene id spelt like a numeric Havana id of the early "
        "releases): where no database has the identifier with that version at that release, the string has two "
        "readings, and this is the other one (the identifier as that database's id, without the suffix)."
    ),
    "same_step": (
        "The step that matched reached this identifier as well, at the same release; its candidates are "
        "part of the answer, ranked with those of the reading taken by the same evidence of lineage."
    ),
    "synonym_of_another_gene": (
        "At the release read, the string that was read as a name is also a synonym that a database records for "
        "other genes than the name's: this is that reading."
    ),
    "spreadsheet_date": (
        "The string is of a form a spreadsheet gives a symbol it read as a date; this is a symbol of the release read "
        "that a spreadsheet turns into that form."
    ),
    "greek_letter": (
        "The string holds a Greek letter; this is the reading with the letter written as its Latin initial (the first "
        "letter of its name in Unicode)."
    ),
}

#: The two views of the candidates of a conversion (:py:meth:`ConversionResult.view`): the best answer, and every
#: candidate ranked.
STRATEGIES: tuple[str, ...] = ("best", "all")

#: The classes of the reports (:py:class:`JoinReport`, :py:class:`Crosswalk`, :py:class:`VocabularyMap`): report to
#: ``{class: meaning}``. Each class is a function of the fields of the rows' conversions.
REPORT_CLASSES: dict[str, dict[str, str]] = {
    "join": {
        "kept": "Exact matching (by gene id, then by symbol) and identifier history both join it to the other list.",
        "lost_by_id": (
            "No feature of the other list shares its gene through identifier history, and both lists hold gene ids: "
            "exact matching by gene id joins it to no feature of its gene either."
        ),
        "lost_by_symbol": (
            "No feature of the other list shares its gene through identifier history, and a list holds no gene ids: "
            "exact matching by symbol joins it to no feature of its gene either."
        ),
        "restored": (
            "Lost by exact matching, joined through identifier history (with its route: by a recorded link, at another "
            "level of Ensembl's record, or by an inferred link)."
        ),
        "another_gene_by_symbol": (
            "Exact matching joins it only to features that IDTrack's reading puts on other genes: joined to another "
            "gene; where two genes exchanged a name, the two are swapped."
        ),
        "merged_in_list": "Another feature of the same list, with one gene, reaches one of its genes.",
        "tie": "The feature's identifier gives several genes the evidence cannot rank.",
        "unresolved": "The identifier is in the graph, but no link leads from it to a gene at the target release.",
        "not_found": "The string is no identifier of the graph at any release, or a version the graph does not hold.",
        "error": "The conversion of the feature raised an error (its status is ``error``).",
    },
    "crosswalk": {
        "same": "One gene, decided by Ensembl's record: the gene id itself, active at both releases.",
        "replaced": "One gene, decided by Ensembl's record: another id, not active at the earlier release.",
        "merged_into_present": "One gene, decided by Ensembl's record: an id already active at the earlier release.",
        "split": "A tie of several genes that Ensembl's gene record names, the kind of statement that spoke first.",
        "restored_by_transcript": (
            "One gene, decided by the content: where the record ends, the gene that holds the transcripts."
        ),
        "inferred": (
            "One gene, decided by IDTrack's inference: the gene at the identical place, or a gene that carried the same "
            "identifier."
        ),
        "retired": "No gene at the later release.",
        "tie": "Any other tie: the first exception, or the content or the place naming several genes.",
        "error": "The conversion of the gene id raised an error (its status is ``error``).",
    },
    "vocab": {
        "fed": "The feature feeds one token, the one exact matching gives it.",
        "fed_after_history": (
            "The feature feeds one token only through identifier history; exact matching fills that token from another "
            "feature."
        ),
        "dropped": "The feature feeds no token.",
        "zero_filled": (
            "The feature feeds one token that exact matching gives no feature: exact matching would fill it with zeros "
            "although its gene was measured."
        ),
        "another_token": "Exact matching would feed the feature to another gene's token.",  # noqa: S105
        "tie": (
            "The feature reaches several tokens (a tie of genes, or two tokens of its gene neither written as it is); "
            "how it feeds is the tie policy's."
        ),
        "error": "The conversion of the feature raised an error (its status is ``error``).",
    },
}

#: The ways of joining two gene lists that a join report compares (:py:class:`JoinReport`): method to meaning.
JOIN_METHODS: dict[str, str] = {
    "by_id": "Exact matching by gene id: equal gene ids without version.",
    "by_symbol": "Exact matching by symbol: equal symbols, after the suffixes single-cell tools append are removed.",
    "by_id_then_symbol": "Exact matching by gene id, then by symbol for the features left.",
    "release_aware": (
        "Each list read with its own release's table and Ensembl's record walked between the two releases: the "
        "release-aware baseline."
    ),
    "history": "Through identifier history: each list read at its release and carried to the target release by IDTrack.",
}

#: What a vocabulary map does with a feature whose identifier is a tie (:py:attr:`VocabularyMap.ties`): policy to
#: meaning.
TIE_POLICIES: dict[str, str] = {
    "none": "The feature feeds no token, and the report lists it: IDTrack never chooses.",
    "split": "The feature's counts are divided equally among the tokens of the tie.",
    "each": "The feature's counts are fed to every token of the tie.",
}

#: The kinds of file a gene list is read from (:py:attr:`GeneList.kind`): kind to meaning.
LIST_KINDS: dict[str, str] = {
    "plain": "One identifier per line.",
    "table": "A delimited text file (tab, comma or semicolon), with or without a header.",
    "10x_features": "A 10x feature file: a gene id, a name and, where present, a feature type per line.",
    "h5ad": "The ``var`` of an AnnData file.",
    "10x_h5": "The features of a 10x HDF5 matrix (``matrix/features``).",
    "matrix_folder": "A 10x matrix folder: its feature file, with counts summed over cells.",
    "frame": "A table given in memory (a pandas DataFrame or Series).",
    "sequence": "Identifiers given in memory.",
}

#: The standard columns of a conversion table, in order: column to content. A table of :py:class:`ConversionTable`,
#: and the first columns of a join, a vocabulary map and the harmonizer's ``var`` (there with the prefix
#: ``idtrack_``), hold them.
STANDARD_COLUMNS: dict[str, str] = {
    "query": "The identifier as given.",
    "read_as": "The graph's identifier it was read as (:py:attr:`ConversionResult.graph_id`).",
    "match": "How it matched (:py:attr:`ConversionResult.match`).",
    "read_at": "The release or the range of releases it was read at (``115``, ``74-75``).",
    "status": "A key of :py:data:`STATUSES`.",
    "gene": "The answer's gene id with version; several, joined by ``;``, for a tie; empty without an answer.",
    "target": (
        "Its id in the database asked; empty for ``no_target`` and without an answer (never a gene id standing in)."
    ),
    "symbol": "The organism's name authority's symbol of the gene at the target release (empty where none).",
    "route": "A key of :py:data:`ROUTES`.",
    "change": "A key of :py:data:`CHANGES`.",
    "class": "The class of the answer (:py:func:`class_of`): what decided it, how many origins agree, the assemblies, a fork.",
    "record_answer": (
        "What Ensembl's gene record alone gives (:py:attr:`ConversionResult.record_answer`): gene ids with version, "
        "joined by ``;``."
    ),
    "candidates": "The number of (gene, target) pairs the search reached.",
    "notes": "The codes of the notes (:py:data:`NOTE_CODES`), joined by ``;``.",
    "note": "The text of the first warning (or, without a warning, of the first fact).",
}


def check_strategy(strategy: Any) -> str:
    """Return a ``strategy`` argument, checked: one of :py:data:`STRATEGIES`.

    Args:
        strategy: The argument.

    Returns:
        str: The strategy.

    Raises:
        idtrack.errors.InvalidArgumentError: For anything else.
    """
    if strategy not in STRATEGIES:
        raise InvalidArgumentError(
            f"`strategy`={strategy!r} is not a strategy; valid: {list(STRATEGIES)}.",
            argument="strategy",
            value=strategy,
            allowed=STRATEGIES,
        )
    return strategy


def _plain(value: Any) -> Any:
    """Turn a field value into JSON data (tuples to lists, results to dicts); refuse what JSON cannot hold exactly."""
    if isinstance(value, _Result):
        return value.to_dict()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        if not all(isinstance(k, str) for k in value):
            raise IntegrityError(f"A result holds a mapping with keys that are not strings: {sorted(map(repr, value))}")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        raise IntegrityError(f"A result holds a number that is not finite: {value!r}")
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise IntegrityError(f"A result holds a value of type {type(value).__name__}: {value!r}")


def _read(annotation: Any, value: Any, scope: dict) -> Any:
    """Read a JSON value back into the type of a field (the inverse of :py:func:`_plain`)."""
    if isinstance(annotation, str):
        annotation = eval(annotation, scope)  # noqa: S307 - the annotations of this module's own dataclasses
    origin = typing.get_origin(annotation)
    if value is None:
        return None
    if origin in (typing.Union, types.UnionType):
        options = [a for a in typing.get_args(annotation) if a is not type(None)]
        return _read(options[0], value, scope) if len(options) == 1 else value
    if origin is tuple:
        args = typing.get_args(annotation)
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_read(args[0], v, scope) for v in value)
        return tuple(_read(a, v, scope) for a, v in zip(args, value))
    if origin is dict:
        _, value_type = typing.get_args(annotation)
        return {k: _read(value_type, v, scope) for k, v in value.items()}
    if isinstance(annotation, type) and issubclass(annotation, _Result):
        return annotation.from_dict(value)
    return value


@functools.cache
def _scope() -> dict[str, Any]:
    """Return the names the annotations of the results are read in: this module's, and the release range's.

    :py:class:`idtrack.releases.ReleaseRange` lives in :py:mod:`idtrack.releases`, which imports this module; it is
    imported here when a result is first read back, never when this module is imported.
    """
    from idtrack.releases import ReleaseRange

    return {**globals(), "ReleaseRange": ReleaseRange}


# The type hints of each result class, evaluated once (reading back many results reads them once).
_HINTS: dict[type, dict[str, Any]] = {}


def _hints(cls: type) -> dict[str, Any]:
    """Return the type hints of a result class, evaluated on its first use."""
    hints = _HINTS.get(cls)
    if hints is None:
        hints = _HINTS[cls] = typing.get_type_hints(cls, globalns=_scope())
    return hints


class _Result:
    """Common behaviour of the result dataclasses: strict JSON out and back."""

    def to_dict(self) -> dict[str, Any]:
        """Return the result as plain JSON data (``json.dumps(..., allow_nan=False)`` writes it).

        Returns:
            dict[str, Any]: One key per field, in the order of the fields.
        """
        fields = dataclasses.fields(self)  # type: ignore[arg-type]
        return {f.name: _plain(getattr(self, f.name)) for f in fields if f.metadata.get("written", True)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Any:
        """Read a result back from :py:meth:`to_dict`'s data.

        Args:
            data: The data.

        Returns:
            The result, equal to the one that wrote the data.

        Raises:
            idtrack.errors.IntegrityError: If the data hold a word outside its vocabulary.
            KeyError: If the data lack a field.
        """
        scope = _scope()
        hints = _hints(cls)
        # Every subclass is a dataclass, which the type of this mixin cannot say (as in `to_dict`).
        fields = dataclasses.fields(cls)  # type: ignore[arg-type]
        return cls(
            **{f.name: _read(hints[f.name], data[f.name], scope) for f in fields if f.metadata.get("written", True)}
        )


@dataclass(frozen=True)
class ErrorInfo(_Result):
    """An error that stopped the conversion of one identifier in a batch.

    Attributes:
        type (str): The class of the error.
        message (str): Its message.
        input_error (bool): ``True`` when the error is the caller's (:py:class:`idtrack.errors.InputError`), ``False``
            for any other (an exceeded budget, an internal error).
    """

    type: str
    message: str
    input_error: bool


@dataclass(frozen=True)
class Candidate(_Result):
    """One target of a conversion: a gene at the target release and its id in the requested database.

    The fields after :py:attr:`best` say how the identifier was read as the gene read, how the target is attached,
    and what the candidate rests on (:py:attr:`ConversionResult.evidence` holds its rows).

    Attributes:
        gene (str): The Ensembl gene (``<id>.<version>``) at the target release through which the target was reached.
        target (str): The id in the final database, as that database wrote it at the target release (the gene itself
            for ``ensembl_gene``).
        best (bool): Part of the best answer (several candidates are best in a tie).
        entry_gene (str): The gene the identifier was read as at the starting release, from which this gene was
            reached.
        entry_databases (tuple[str, ...]): The databases that attach the identifier to the entry gene at the starting
            release (for an Ensembl id, the Ensembl relation that reads it: ``base_ensembl_gene``, ...); a synonym's
            database by its own name.
        authority (bool): A name authority gives the identifier to the entry gene as its symbol at the starting
            release: HGNC, MGI or VGNC (the symbol databases of the organism) or NCBI's official symbol
            (``NCBI gene (formerly Entrezgene)``), not as a synonym (such a symbol is read before any synonym of
            another gene, :py:meth:`idtrack.graph.TheGraph.resolve_name`).
        display_name (bool): The identifier is the display name of the entry gene at the starting release
            (``gene.display_xref_id``: Ensembl's own name of the gene there, whatever database it came from). Among
            the genes a name is read as at one release such a gene is taken first, before the number of databases that
            attach the name (the reading's rule: :py:meth:`idtrack.API.convert`). It holds for the string as typed:
            where the string has letters of both cases, only a display name that its database spelt so; a string in one
            letter case carries no evidence of case and is read without it.
        display_rank (int): How the identifier is the display name of the entry gene, as the reading compares it: 0 the
            display name (for a string in one letter case in an organism whose symbols are written in mixed case, the
            display name of a name authority, read without letter case); 1 for such a string, the display name of
            another source; 2 not its display name (:py:attr:`display_name` is ``False`` only then).
        final_confidence (int | None): 0: the target is attached to the gene at the target release; 1: attached to a
            transcript or translation that belonged to the gene at another release; ``None``: no gene has an id in
            the requested database and the gene itself is the target.
        path (tuple[int, ...]): With ``explain``: the indices of :py:attr:`ExplainedPath.steps` from the identifier
            to the gene it was read as (:py:attr:`entry_gene`) and on to :py:attr:`gene`, in order: Ensembl's record
            walked to it, the steps through a shared identifier, or one step of the strongest kind of its voting rows
            that a step shows (:py:attr:`EvidenceKind.step`). A candidate reached by none of these, such as one that
            only rows that do not vote name (:py:attr:`links` is empty), has the steps to :py:attr:`entry_gene` alone;
            :py:meth:`ConversionResult.evidence_of` gives the rows that name it. Empty without ``explain``.
        final_path (tuple[int, ...]): With ``explain``: the indices of the steps from :py:attr:`gene` to
            :py:attr:`target` (empty when the gene is the target).
        route (str | None): What the candidate rests on, a key of :py:data:`ROUTES` (:py:func:`route_of` of
            :py:attr:`links`); ``None`` where :py:attr:`links` is empty.
        links (tuple[str, ...]): The kinds of the rows of :py:attr:`ConversionResult.evidence` that name the
            candidate's gene and vote (keys of :py:data:`EVIDENCE_KINDS`), each once, the strongest first. Empty where
            only rows that do not vote name it: a transcript whose record leads to several ids or whose id has several
            holders, a holder that lies apart or across the mitochondrial genome and a nuclear sequence, a gene that
            only overlaps the place, a step of the record across the two genomes (then :py:attr:`route` is ``None``).
            Such a candidate is never part of the best answer.
        place_at_start (GenePlace | None): Where :py:attr:`entry_gene` lies at the release read; ``None`` where the
            graph holds no place or it was not asked.
        place_at_target (GenePlace | None): Where :py:attr:`gene` lies at the target release; ``None`` likewise.
        content (tuple[int, int] | None): How many of the transcripts that the gene read had at the release read this
            gene holds at the target release, and how many the gene read had (``(7, 8)``: 7 of 8); ``None`` where the
            engine did not state it.
    """

    gene: str
    target: str
    best: bool
    entry_gene: str
    entry_databases: tuple[str, ...]
    authority: bool
    display_name: bool
    display_rank: int
    final_confidence: int | None
    path: tuple[int, ...] = ()
    final_path: tuple[int, ...] = ()
    route: str | None = None
    links: tuple[str, ...] = ()
    place_at_start: GenePlace | None = None
    place_at_target: GenePlace | None = None
    content: tuple[int, int] | None = None


@dataclass(frozen=True)
class GenePlace(_Result):
    """Where a gene lies at some releases: an assembly, a sequence region, its first and last base, a strand.

    Attributes:
        assembly (int): The assembly key of IDTrack's organism table.
        region (str): The sequence region as Ensembl names it (a chromosome, a scaffold, a patch).
        start (int): The first base of the gene (1-based).
        end (int): The last base of the gene (inclusive).
        strand (int): ``1`` or ``-1``.
        releases (tuple[tuple[int, int], ...]): The inclusive release ranges at which the gene lies there.
        reference (bool): The region is part of the reference sequence (not a patch, a haplotype, an alternative locus
            or an LRG record).
    """

    assembly: int
    region: str
    start: int
    end: int
    strand: int
    releases: tuple[tuple[int, int], ...]
    reference: bool


@dataclass(frozen=True)
class SharedIdentifierCheck(_Result):
    """A link through a shared identifier that the search considered between two genes, and the rule that took or refused it.

    The search considers such links only where every kind of statement (:py:data:`STATEMENTS`) is silent about every
    gene read, from every gene Ensembl's history reached, and only those it can place in time (the far side holds at a
    release between the near side's and the target release); every such pair of genes is listed once.

    Attributes:
        source (str): The gene the walk would leave.
        target (str): The gene the walk would enter.
        places (str): Where the two genes lie relative to each other: a key of :py:data:`PLACE_RELATIONS` (the nodes
            of the path hold both places).
        taken (bool): The rules allow at least one of the ids in :py:attr:`through` as a link (whether a path then
            uses it depends on the releases and on the other candidates).
        through (tuple[tuple[str, str], ...]): Every id the two genes carried in common, as ``(node, rule)`` with a
            key of :py:data:`SHARED_IDENTIFIER_RULES`; the node is an external id or a transcript.
    """

    source: str
    target: str
    places: str
    taken: bool
    through: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class PathNode(_Result):
    """A node of an explained path.

    Attributes:
        id (str): The node's id within the explanation: the identifier (a synonym written as it is, without the
            graph's bookkeeping; ``synonym:<text>`` only should the same text name another node of the explanation).
        kind (str): ``ensembl_gene``, ``base_ensembl_gene``, ``ensembl_transcript``, ``ensembl_translation``,
            ``external`` or ``synonym`` (an external id recorded as a synonym).
        label (str): The name to show for the node: the identifier.
        databases (tuple[str, ...]): For an external id, the databases that attach it to an Ensembl id at some
            release (for a synonym, the databases that record it); empty otherwise.
        active (tuple[tuple[int, int | None], ...]): For an Ensembl gene with version, the inclusive release ranges in
            which it exists (``None``: still active at the last release of the graph); empty otherwise.
        assemblies (tuple[int, ...]): For an Ensembl gene with version, the assemblies that serve its active releases.
        non_reference (tuple[tuple[int, int], ...]): For an Ensembl gene, the release ranges in which it lies outside
            the reference sequence (an alternative locus, a patch, an LRG record).
        places (tuple[GenePlace, ...]): For an Ensembl gene with version, where it lies at its releases (on the
            assembly that serves each release); empty otherwise.
    """

    id: str
    kind: str
    label: str
    databases: tuple[str, ...] = ()
    active: tuple[tuple[int, int | None], ...] = ()
    assemblies: tuple[int, ...] = ()
    non_reference: tuple[tuple[int, int], ...] = ()
    places: tuple[GenePlace, ...] = ()


@dataclass(frozen=True)
class PathStep(_Result):
    """A step of an explained path.

    Attributes:
        kind (str): A key of :py:data:`STEP_KINDS`: ``identity`` (the gene is its own answer), ``entry`` (from the
            identifier to the gene it stands for), ``history`` (an event of Ensembl's id history), ``self_loop`` (a
            scored re-mapping of a gene to itself), ``shared_identifier`` (either side of a link through an id two
            genes carry: :py:attr:`reason` says which), ``final`` (from the gene to its id in the final database), and
            the kinds that show another kind of evidence between the gene read and the gene named.
        source (str | None): The node the step leaves (``None`` for ``identity``).
        target (str): The node the step enters.
        key (int | None): The key of a history edge (Ensembl events between the same two ids); ``None`` otherwise.
        release (int | None): The release at which a cross-reference step holds (``None`` for a final step of
            confidence 1, which holds at another release).
        old_release (int | None): For a history step: the old side of Ensembl's event, the last release of the
            event's earlier id. Ensembl's events run forward in time, the walk may not: walking forward the earlier
            id is :py:attr:`source`, walking backward (to an earlier target release) it is :py:attr:`target`.
        new_release (int | None): For a history step: the new side of the event, the first release of the event's
            later id (:py:attr:`target` walking forward, :py:attr:`source` walking backward).
        weight (float | None): For a history step: Ensembl's mapping score (``None``: none given).
        splits (int): For a history step: the other stable ids of the event's stored fork group, those the event's
            earlier id passed to at :py:attr:`old_release` besides the later one (a split), the earlier id itself among
            them where Ensembl maps it to itself at that step; whatever the direction of the walk
            (:py:func:`idtrack.engine.explain.history_counts`). 0 for a ``self_loop``.
        merges (int): For a history step: the other stable ids of the event's stored merge group, those that passed to
            the event's later id at :py:attr:`new_release` besides the earlier one (a merge), the later id itself among
            them where Ensembl maps it to itself at that step; whatever the direction of the walk. 0 for a
            ``self_loop``.
        databases (tuple[str, ...]): For a cross-reference step: the databases that link the two nodes at the release
            on the assembly that serves it (for a synonym: the databases that record it).
        assembly (int | None): The assembly that serves :py:attr:`release` (or, for a history step,
            :py:attr:`new_release`, the event's new side).
        old_assembly (int | None): For a history step: the assembly that serves :py:attr:`old_release`, the event's
            old side (it differs from :py:attr:`assembly` where the event crosses from one assembly to the next);
            ``None`` otherwise.
        reason (str): Why the step was taken (or, for a step of :py:attr:`ExplainedPath.refused`, why it was not): a
            key of :py:data:`STEP_REASONS`.
        places (str | None): For a history step between two genes: where the event's later gene lies relative to the
            earlier one (a key of :py:data:`PLACE_RELATIONS`; ``places_apart``: Ensembl's history moves the gene to
            another place, which the walk follows); ``None`` for other steps.
    """

    kind: str
    source: str | None
    target: str
    key: int | None = None
    release: int | None = None
    old_release: int | None = None
    new_release: int | None = None
    weight: float | None = None
    splits: int = 0
    merges: int = 0
    databases: tuple[str, ...] = ()
    assembly: int | None = None
    old_assembly: int | None = None
    reason: str = ""
    places: str | None = None


@dataclass(frozen=True)
class ExplainedPath(_Result):
    """The paths of a conversion as one graph: every node and step once; candidates refer to steps by index.

    Attributes:
        nodes (tuple[PathNode, ...]): The nodes of every step and of every link through a shared identifier
            considered, ordered by first use.
        steps (tuple[PathStep, ...]): The steps of every candidate's path, each once, ordered by first use.
        shared_identifiers (tuple[SharedIdentifierCheck, ...]): Every link through a shared identifier the search
            considered, taken or refused, with its rule (empty where a kind of statement named a gene: the search
            asks a shared identifier only where every kind is silent); ordered by source and target.
        refused (tuple[PathStep, ...]): The history steps of Ensembl the search did not follow, in the direction of the
            walk, each with the rule that refused it as its :py:attr:`PathStep.reason` (a step between the
            mitochondrial genome and a nuclear sequence); ordered by source, target and key.
    """

    nodes: tuple[PathNode, ...]
    steps: tuple[PathStep, ...]
    shared_identifiers: tuple[SharedIdentifierCheck, ...] = ()
    refused: tuple[PathStep, ...] = ()


@dataclass(frozen=True)
class OtherReading(_Result):
    """Another graph node an identifier was read as, beside :py:attr:`ConversionResult.graph_id`.

    Attributes:
        graph_id (str): The node (as :py:attr:`ConversionResult.graph_id` names a node).
        match (str): How the identifier matched it (:py:data:`MATCH_STEPS`, :py:data:`MATCH_PREFIXES`).
        reason (str): Why it is reported: a key of :py:data:`READING_REASONS`.
        genes (tuple[str, ...]): The genes of the best answer that a conversion of this reading gives (the same
            target release and arguments), ascending; empty when it gives none, and for a reading of reason
            ``not_followed``, whose conversion was not finished.
        releases (tuple[int, ...]): For a meaning of other releases (reason ``other_release``, or ``not_followed``
            where such a meaning was not followed), the releases at which the string has this meaning, ascending;
            empty otherwise.
    """

    graph_id: str
    match: str
    reason: str
    genes: tuple[str, ...] = ()
    releases: tuple[int, ...] = ()


@dataclass(frozen=True)
class Note(_Result):
    """One thing a reader should weigh about an answer, in words (:py:attr:`ConversionResult.notes`).

    Attributes:
        code (str): A key of :py:data:`NOTE_CODES`.
        tone (str): The code's tone (:py:data:`NOTE_TONES`): ``warning`` (it changes how far the answer can be
            trusted) or ``fact``.
        text (str): A sentence for a reader; where it is made from the row's own values it names them, else it is the
            code's meaning.
        genes (tuple[str, ...]): The genes the note is about, where it names any (ascending).
        releases (tuple[int, ...]): The releases the note is about, where it names any (ascending).

    Raises:
        idtrack.errors.IntegrityError: For a code that is not one of :py:data:`NOTE_CODES`, or a tone that is not the
            code's.
    """

    code: str
    tone: str
    text: str
    genes: tuple[str, ...] = ()
    releases: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        """Check the code and its tone: one vocabulary in every output."""
        known = NOTE_CODES.get(self.code)
        if known is None:
            raise IntegrityError(f"A note has a code that is not one of NOTE_CODES: {self.code!r}.")
        if self.tone != known.tone:
            raise IntegrityError(
                f"The note {self.code!r} has the tone {self.tone!r}; its code's tone is {known.tone!r}."
            )

    @classmethod
    def of(cls, code: str, text: str | None = None, *, genes: Iterable[str] = (), releases: Iterable[int] = ()) -> Note:
        """Return a note of a code, with the code's tone, and its meaning as the text unless a text is given.

        Args:
            code: A key of :py:data:`NOTE_CODES`.
            text: The sentence; ``None``: the code's meaning.
            genes: The genes the note is about.
            releases: The releases the note is about.

        Returns:
            Note: The note.

        Raises:
            idtrack.errors.IntegrityError: For a code that is not one of :py:data:`NOTE_CODES`.
        """
        known = NOTE_CODES.get(code)
        if known is None:
            raise IntegrityError(f"A note has a code that is not one of NOTE_CODES: {code!r}.")
        return cls(
            code=code,
            tone=known.tone,
            text=known.meaning if text is None else text,
            genes=tuple(sorted(set(genes))),
            releases=tuple(sorted(set(releases))),
        )


@dataclass(frozen=True)
class EvidenceRow(_Result):
    """One row of the evidence of an answer: one kind of evidence by which one gene read names one gene of the target.

    A row holds what a program needs to find the same facts again in the graph: the objects that say so (transcripts,
    records of other databases, identifiers) and the stored events that carried them.

    Attributes:
        kind (str): A key of :py:data:`EVIDENCE_KINDS`.
        entry_gene (str): The gene read (``<id>.<version>``).
        gene (str): The gene of the target release that the row names (``<id>.<version>``).
        objects (tuple[str, ...]): What says so, ascending: the stable ids of the transcripts or translations (as the
            gene read holds them), the records of other databases as ``<database>:<accession>``, or the identifiers;
            empty for the kinds ``same_id`` and ``gene_record`` and for the kinds of place.
        events (tuple[tuple[str, str, int, int, float | None, int | None], ...]): The events of Ensembl's history
            that carried it, each as ``(earlier id, later id, old release, new release, score, fork)``: the ids with
            version, the score ``None`` where Ensembl gave none, the fork the number of the event's group in the
            graph where that group names more than one id, else ``None``; ordered by old release, earlier id and
            later id. For ``gene_record``: one walk from the gene read to the gene, the one with the fewest events.
        read_release (int): The release at which the gene read holds the objects.
        held_release (int): The release at which :py:attr:`gene` holds them: the target release.
        votes (bool): The row counts for its statement (``False`` for a branch of a part's fork, for a place that is
            not identical, for a gene that only overlaps, for a record of another database, and for a gene named only
            across the mitochondrial genome and a nuclear sequence: Ensembl gave the id of a gene of one to a gene of
            the other, and the two are not one gene). Rows of the kinds ``record_key`` and ``nearest_place`` name no
            gene by themselves, whatever this field.
        place (str | None): For the kinds of place: how near the two places are, a key of :py:data:`PLACE_CLASSES`;
            ``None`` otherwise.

    Raises:
        idtrack.errors.IntegrityError: For a kind that is not one of :py:data:`EVIDENCE_KINDS`, or a place that is not
            one of :py:data:`PLACE_CLASSES`.
    """

    kind: str
    entry_gene: str
    gene: str
    objects: tuple[str, ...]
    events: tuple[tuple[str, str, int, int, float | None, int | None], ...]
    read_release: int
    held_release: int
    votes: bool
    place: str | None = None

    def __post_init__(self) -> None:
        """Check the kind and the class of place: one vocabulary in every output."""
        if self.kind not in EVIDENCE_KINDS:
            raise IntegrityError(f"A row of evidence has a kind that is not one of EVIDENCE_KINDS: {self.kind!r}.")
        if self.place is not None and self.place not in PLACE_CLASSES:
            raise IntegrityError(f"A row of evidence has a place that is not one of PLACE_CLASSES: {self.place!r}.")

    @property
    def statement(self) -> str:
        """The statement the row belongs to, a key of :py:data:`STATEMENTS`."""
        return EVIDENCE_KINDS[self.kind].statement

    @property
    def origin(self) -> str:
        """The origin behind the row, a key of :py:data:`ORIGINS`."""
        return EVIDENCE_KINDS[self.kind].origin


@dataclass(frozen=True)
class ConversionResult(_Result):
    """One identifier converted to a target release and database (:py:meth:`idtrack.API.convert`).

    Attributes:
        query_id (str): The identifier as given.
        graph_id (str | None): The identifier of the graph the identifier was read as (``None``: not found). For an
            Ensembl transcript or translation id without version this is its version of the starting release. A
            synonym is written as it is (:py:attr:`match` says it is a synonym).
        match (str | None): How the identifier matched ``graph_id``: a step of :py:data:`MATCH_STEPS` after the
            prefixes of :py:data:`MATCH_PREFIXES` that apply (``"synonym:exact"``, ``"unicode:case"``); ``None`` when it
            is not in the graph.
        known_versions (tuple[str, ...]): For an Ensembl id, or a sequence accession, written with a version the
            graph does not hold: the versions that exist (the identifier is not answered with another version's gene).
        read_at (ReleaseRange | None): The release (a range of one release) or the range of releases at which the
            identifier was read; ``None`` where it was read at none (not found, or never active).
        read_at_given (ReleaseRange | None): What the caller gave as ``from_release``, as a range; ``None`` when no
            release was given (the identifier was read where the rule without a release reads it).
        read_at_fallback (bool): The release given was set aside because the graph does not hold the identifier
            there; it was read where the graph holds it (the note ``read_at_another_release`` says so).
        from_databases (tuple[str, ...]): For an external id, the databases through which it was read at that release
            (for a synonym: the databases that record it).
        to_release (int): The target release.
        final_database (str | None): The database the targets are ids of: the database asked, ``ensembl_gene`` when
            the genes reached have no id in it (``no_target``: the genes stand in), ``None`` without a candidate.
        candidates (tuple[Candidate, ...]): Every target reached: the answer's first and marked, then the others by
            the strongest kind of statement that names them.
        status (str): What came back, a key of :py:data:`STATUSES`.
        route (str | None): What the best answer rests on, a key of :py:data:`ROUTES`: the route of the strongest kind
            of evidence that counts and names a gene of the answer (:py:func:`route_of`); ``None`` without an answer,
            or where the conversion did not state it.
        change (str | None): What became of the identifier between :py:attr:`read_at` and :py:attr:`to_release`, a
            key of :py:data:`CHANGES`; ``None`` where the conversion did not state it.
        notes (tuple[Note, ...]): What a reader should weigh, in words: first the notes of
            :py:data:`STATUS_NOTE_CODES` that apply, in that order (why the result has no target in the database
            asked; that the identifier was read at another release than the one given; that a version written was not
            judged), then the others. Empty for a result with targets read as asked and nothing to weigh.
        tie (bool): The best answer holds several genes (the kind of statement that spoke first names several, or the
            readings of the string or the releases of a range read give several), or several ids of one gene in the
            database asked; nothing chooses among them.
        decided_by (str | None): The kind of statement that produced the answer, a key of :py:data:`DECIDED_BY`
            (``tie`` where the kind that spoke first names several genes, or the first exception makes a tie);
            ``None`` without an answer, where the answers of the releases of a range differ, or where the conversion
            did not state it.
        record_answer (tuple[str, ...] | None): What Ensembl's gene record alone gives: the genes of the target
            release (``<id>.<version>``, ascending) that the gene-level events reach from the gene or genes read,
            their own ids where listed there; empty where the record names none; ``None`` where no gene was read, or
            where the conversion did not state it. It stands beside every answer, so that an answer that departs from
            the record never does so silently.
        agreement (str | None): How many independent origins agree on the best answer, a key of
            :py:data:`AGREEMENTS`; ``None`` without an answer, or where the conversion did not state it.
        origins_for (tuple[str, ...]): The origins (:py:data:`ORIGINS`, in that order) of which a statement names a
            gene of the best answer.
        origins_against (tuple[str, ...]): The origins of which a statement speaks and names only other genes (an
            origin can be in both: the record for, the content against).
        assembly_relation (str | None): How the assembly of the release read relates to that of the target release, a
            key of :py:data:`ASSEMBLY_RELATIONS`; ``None`` where nothing was read or the conversion did not state it.
        fork (bool | None): An event among the evidence of the best answer belongs to a group that names more than one
            id (a split read forward, a merge read backward); ``None`` where the conversion did not state it.
        alternative_locus_genes (tuple[str, ...]): Copies on alternative loci and patches, LRG records, and the Y
            copies of pseudoautosomal genes (beside their gene on X), that the identifier also leads to beside genes
            of the reference sequence; not candidates.
        no_target (bool): Genes were reached, but none has an id in the requested database; the candidates are the
            genes (their :py:attr:`Candidate.target` is the gene itself; :py:attr:`target` is ``None``).
        no_target_genes (tuple[str, ...]): Genes reached without an id in the requested database while others have
            one; not candidates.
        answer_genes (tuple[str, ...]): The genes of the answer as Ensembl genes, best first: the decision, which the
            database asked for does not change. A gene of it without an id in that database has no candidate, and
            the note ``answer_gene_without_id`` names it.
        answer_read (tuple[str, ...]): For each gene of :py:attr:`answer_genes`, in its order, the gene read it rests
            on: the gene read whose decision names it (for a shared identifier, the gene read its path leaves).
            :py:attr:`genes_read` and :py:meth:`gene_read_of` read it.
        other_readings (tuple[OtherReading, ...]): The other readings of the string, each with its reason (a key of
            :py:data:`READING_REASONS`) and the genes it would answer: those read by the same step, whose candidates are
            part of the answer (``same_step``); those a rule of name resolution set aside
            (:py:meth:`idtrack.graph.TheGraph.readings`); its meanings at other releases only, with those releases
            (``other_release``: without a release given, every meaning the graph holds of the string,
            :py:func:`idtrack.dating.read_by_meanings`); and the forms a spreadsheet or a Greek letter made
            (``spreadsheet_date``, ``greek_letter``). Only ``same_step`` changes the answer; a reading beside the
            answer whose search needs more than its budget is listed without genes (``not_followed``).
        evidence (tuple[EvidenceRow, ...]): The evidence of every candidate, each row once: ordered by the position
            of its gene among the candidates, then the gene read, then the kind (:py:data:`EVIDENCE_KINDS`), the rows
            that count first. Without an answer, the rows that name a gene and count for nothing (a gene the record
            reaches only across the mitochondrial genome and a nuclear sequence), ordered by gene. Empty where the
            conversion did not state it.
        error (ErrorInfo | None): In a batch, the error that stopped this identifier's conversion.
        path (ExplainedPath | None): With ``explain``: the paths of the candidates (no step when there is no
            candidate) and the links through a shared identifier the search considered; ``None`` without ``explain``.
    """

    query_id: str
    graph_id: str | None
    match: str | None
    known_versions: tuple[str, ...]
    read_at: ReleaseRange | None
    read_at_given: ReleaseRange | None
    read_at_fallback: bool
    from_databases: tuple[str, ...]
    to_release: int
    final_database: str | None
    candidates: tuple[Candidate, ...]
    status: str
    route: str | None
    change: str | None
    notes: tuple[Note, ...]
    tie: bool
    decided_by: str | None
    record_answer: tuple[str, ...] | None
    agreement: str | None
    origins_for: tuple[str, ...]
    origins_against: tuple[str, ...]
    assembly_relation: str | None
    fork: bool | None
    alternative_locus_genes: tuple[str, ...]
    no_target: bool
    no_target_genes: tuple[str, ...]
    other_readings: tuple[OtherReading, ...] = ()
    answer_genes: tuple[str, ...] = ()
    answer_read: tuple[str, ...] = ()
    evidence: tuple[EvidenceRow, ...] = ()
    error: ErrorInfo | None = None
    path: ExplainedPath | None = None

    def __post_init__(self) -> None:
        """Check the words of the answer's decision: one vocabulary in every output."""
        for name, table in (
            ("decided_by", DECIDED_BY),
            ("agreement", AGREEMENTS),
            ("assembly_relation", ASSEMBLY_RELATIONS),
        ):
            word = getattr(self, name)
            if word is not None and word not in table:
                raise IntegrityError(f"A result's `{name}` is outside its vocabulary: {word!r}; known: {list(table)}.")
        for name in ("origins_for", "origins_against"):
            unknown = [origin for origin in getattr(self, name) if origin not in ORIGINS]
            if unknown:
                raise IntegrityError(f"A result's `{name}` holds what is no origin: {unknown}; known: {list(ORIGINS)}.")

    def view(self, strategy: str = "best") -> tuple[Candidate, ...]:
        """Return the candidates of a strategy: ``best`` (the best answer) or ``all`` (every candidate).

        Args:
            strategy: ``"best"`` or ``"all"``.

        Returns:
            tuple[Candidate, ...]: The candidates, in the order of :py:attr:`candidates` (the answer's first).

        Raises:
            idtrack.errors.InvalidArgumentError: For another strategy.
        """
        if check_strategy(strategy) == "best":
            return tuple(c for c in self.candidates if c.best)
        return self.candidates

    def targets(self, strategy: str = "best") -> tuple[str, ...]:
        """Return the target ids of a strategy, each once, in the candidates' order (``no_target``: the genes instead).

        Args:
            strategy: ``"best"`` or ``"all"``.

        Returns:
            tuple[str, ...]: The targets.
        """
        return tuple(dict.fromkeys(c.target for c in self.view(strategy)))

    @property
    def best(self) -> tuple[Candidate, ...]:
        """The candidates of the best answer (several in a tie)."""
        return self.view("best")

    @property
    def genes(self) -> tuple[str, ...]:
        """The genes of the best answer, each once, in the candidates' order (empty without an answer).

        The genes of the decision (:py:attr:`answer_genes`), those without an id in the database asked for included;
        for a result that states none, the genes of the best candidates.
        """
        found = dict.fromkeys(c.gene for c in self.best)
        decided = set(self.answer_genes)
        return (*self.answer_genes, *(gene for gene in found if gene not in decided))

    @property
    def genes_read(self) -> tuple[str, ...]:
        """The genes read the answer rests on, each once, in the order of the answer's genes (empty without one).

        The one set of genes read that the agreement, the check of a result (:py:meth:`idtrack.API.verify_evidence`)
        and the notes read the rows of, a gene of the answer without an id in the database asked for included
        (:py:attr:`answer_read`); for a result that states none, the genes read of the best candidates.
        """
        if self.answer_read:
            return tuple(dict.fromkeys(self.answer_read))
        return tuple(dict.fromkeys(c.entry_gene for c in self.best if c.entry_gene is not None))

    def gene_read_of(self, gene: str) -> str | None:
        """The gene read a gene of the answer rests on (:py:attr:`answer_read`); ``None`` for a gene outside it.

        Args:
            gene: A gene of the answer (:py:attr:`genes`).

        Returns:
            str | None: The gene read.
        """
        for answer, read in zip(self.answer_genes, self.answer_read):
            if answer == gene:
                return read
        return next((c.entry_gene for c in self.best if c.gene == gene), None)

    @property
    def gene(self) -> str | None:
        """The gene of the best answer when it is one gene; ``None`` without an answer or for a tie of genes."""
        genes = self.genes
        return genes[0] if len(genes) == 1 else None

    @property
    def target(self) -> str | None:
        """The id of the best answer in the database asked when it is one id; ``None`` without one.

        ``None`` without an answer, for ``no_target`` (the gene has no id there: a gene id never stands in) and for a
        tie of several ids.
        """
        if self.no_target:
            return None
        targets = self.targets("best")
        return targets[0] if len(targets) == 1 else None

    @property
    def answer_class(self) -> str | None:
        """The class of the answer (:py:func:`class_of`); ``None`` where the conversion did not state its parts."""
        return class_of(self.decided_by, self.agreement, self.assembly_relation, self.fork)

    def evidence_of(self, gene: str) -> tuple[EvidenceRow, ...]:
        """Return the rows of :py:attr:`evidence` that name a gene, in order.

        Args:
            gene: A gene of the target release (``<id>.<version>``), as :py:attr:`Candidate.gene` names it.

        Returns:
            tuple[EvidenceRow, ...]: Its rows; empty for a gene no row names.
        """
        return tuple(row for row in self.evidence if row.gene == gene)

    def note_codes(self) -> tuple[str, ...]:
        """Return the codes of :py:attr:`notes`, in order.

        Returns:
            tuple[str, ...]: The codes.
        """
        return tuple(note.code for note in self.notes)


class SymbolSource:
    """What gives a table's standard column ``symbol`` (:py:attr:`ConversionTable.symbols_from`): a function of the table.

    It is shared by copies, never copied (it holds the API that made the table and its graph), and left out of pickles
    as it is left out of JSON: a pickled source reads back as ``None``.

    Args:
        function: ``function(table, strategy)`` returns ``{gene: symbol}``.
    """

    __slots__ = ("function",)

    def __init__(self, function: Callable[[ConversionTable, str], dict[str, str]]) -> None:
        """Hold the function."""
        self.function = function

    def __call__(self, table: ConversionTable, strategy: str) -> dict[str, str]:
        """Return the symbols of a table's genes for a strategy."""
        return self.function(table, strategy)

    def __copy__(self) -> SymbolSource:
        """Return the source itself: a copy of a table shares it."""
        return self

    def __deepcopy__(self, copied: dict) -> SymbolSource:
        """Return the source itself: a deep copy of a table shares it, and the graph is not copied."""
        return self

    def __reduce__(self) -> tuple:
        """Pickle the source as nothing: a pickled table reads back without one."""
        return (type(None), ())


@dataclass(frozen=True)
class ConversionTable(_Result, Sequence):
    """The results of a batch (:py:meth:`idtrack.API.convert_many`): a sequence of :py:class:`ConversionResult`.

    It is a sequence of its results (``len``, indexing, iteration, ``in``); a slice is a table with the same
    provenance and the same source of symbols. Two tables are equal when their results are (the provenance, which holds
    the time of the call, is not compared).

    Attributes:
        results (tuple[ConversionResult, ...]): One result per item of the batch, in its order.
        provenance (Provenance | None): The call: the package's version, the graph and the options; ``None`` for a
            table made of results alone.
        symbols_from (SymbolSource | None): What gives the standard column ``symbol`` of the table's frame and files
            when no ``symbols`` are passed: set by the API that made the table (:py:func:`idtrack.output.authority_symbols`
            on its graph, which the table then holds), called only when a frame or a file is asked, not compared and not
            written by ``to_dict`` or ``to_json``. A table read back from JSON, or made of results alone, has none and
            leaves the column empty unless ``symbols`` are given. A copy or a deep copy of a table shares its source
            (the graph is not copied), and a pickled table reads back without one, its results equal.
    """

    results: tuple[ConversionResult, ...]
    provenance: Provenance | None = field(default=None, compare=False)
    symbols_from: SymbolSource | None = field(default=None, compare=False, repr=False, metadata={"written": False})

    def __len__(self) -> int:
        """Return the number of results."""
        return len(self.results)

    @overload
    def __getitem__(self, index: int) -> ConversionResult: ...  # noqa: D105, E704

    @overload
    def __getitem__(self, index: slice) -> ConversionTable: ...  # noqa: D105, E704

    def __getitem__(self, index: int | slice) -> ConversionResult | ConversionTable:
        """Return a result, or a table of a slice of the results with the same provenance."""
        if isinstance(index, slice):
            return ConversionTable(self.results[index], self.provenance, self.symbols_from)
        return self.results[index]

    def __iter__(self) -> Iterator[ConversionResult]:
        """Iterate over the results, in order."""
        return iter(self.results)

    def to_frame(self, symbols: Mapping[str, str] | None = None, strategy: str = "best") -> pd.DataFrame:
        """Return the standard columns as a pandas DataFrame (:py:func:`idtrack.output.to_frame`).

        ``symbols`` (gene to symbol) fills the column ``symbol``; ``None``: those of :py:attr:`symbols_from`, if any.
        """
        from idtrack import output

        return output.to_frame(self, symbols, strategy)

    def to_tsv(self, target: str | IO[str], symbols: Mapping[str, str] | None = None, strategy: str = "best") -> None:
        """Write the table as TSV with its provenance's comment lines (:py:func:`idtrack.output.to_tsv`).

        ``symbols`` as in :py:meth:`to_frame`.
        """
        from idtrack import output

        output.to_tsv(self, target, symbols, strategy)

    def to_json(self, target: str | IO[str]) -> None:
        """Write the table as JSON, every result whole, with its provenance (:py:func:`idtrack.output.to_json`)."""
        from idtrack import output

        output.to_json(self, target)

    def to_xlsx(self, target: str, symbols: Mapping[str, str] | None = None, strategy: str = "best") -> None:
        """Write the table as an xlsx workbook with a sheet of its provenance (:py:func:`idtrack.output.to_xlsx`).

        ``symbols`` as in :py:meth:`to_frame`.
        """
        from idtrack import output

        output.to_xlsx(self, target, symbols, strategy)

    def summary(self) -> dict[str, Any]:
        """Count the results by the vocabulary of every output: per status, route, change, decision and note code.

        Returns:
            dict[str, Any]: ``results`` (their number); ``status``, ``route``, ``change``, ``decided_by`` and
            ``agreement`` (each key of :py:data:`STATUSES`, :py:data:`ROUTES`, :py:data:`CHANGES`,
            :py:data:`DECIDED_BY`, :py:data:`AGREEMENTS` in its order, with ``0`` where none, and for all but the
            status ``none``: the results without one); ``notes`` (each code of :py:data:`NOTE_CODES` that a result
            carries, with the number of results that carry it, in the order of :py:data:`NOTE_CODES`). JSON data.
        """

        def count(values: list[str | None], vocabulary: Iterable[str], none: bool) -> dict[str, int]:
            counted = {key: 0 for key in vocabulary}
            if none:
                counted["none"] = 0
            for value in values:
                key = "none" if value is None else value
                if key not in counted:
                    raise IntegrityError(f"A result holds a value outside the vocabulary: {value!r}.")
                counted[key] += 1
            return counted

        carried = {code: 0 for code in NOTE_CODES}
        for result in self.results:
            for code in set(result.note_codes()):
                carried[code] += 1
        return {
            "results": len(self.results),
            "status": count([r.status for r in self.results], STATUSES, none=False),
            "route": count([r.route for r in self.results], ROUTES, none=True),
            "change": count([r.change for r in self.results], CHANGES, none=True),
            "decided_by": count([r.decided_by for r in self.results], DECIDED_BY, none=True),
            "agreement": count([r.agreement for r in self.results], AGREEMENTS, none=True),
            "notes": {code: n for code, n in carried.items() if n},
        }


@dataclass(frozen=True)
class Provenance(_Result):
    """What an output was made with: the package, the graph and the options that change an answer.

    Attributes:
        package_version (str): The version of IDTrack that made the output.
        graph_digest (str | None): The content digest of the graph (:py:attr:`GraphDescription.content_digest`), what
            a paper cites; ``None`` for a graph made in memory.
        organism (str): The graph's organism.
        first_release (int): The graph's first release.
        snapshot_release (int): The graph's last release.
        graph_format (int | None): The graph file's format version; ``None`` for a graph made in memory.
        options (dict[str, Any]): The options of the call that change an answer (``from_release``, ``to_release``,
            ``to_database``, ``from_database``, ``inference``, ...), as JSON data (a range of releases written as
            ``"74-75"``).
        command (str | None): The command line that made the output; ``None`` for a call from Python.
        written (str): When the output was made, in UTC (ISO 8601, ``2026-12-14T10:02:11Z``).
    """

    package_version: str
    graph_digest: str | None
    organism: str
    first_release: int
    snapshot_release: int
    graph_format: int | None
    options: dict[str, Any]
    command: str | None
    written: str


@dataclass(frozen=True)
class NameMatch(_Result):
    """A name of an external database attached to an Ensembl gene, and the releases at which it is.

    Attributes:
        name (str): The name as the link of the gene writes it at these releases.
        gene (str): The Ensembl gene with version.
        database (str): The database (for a synonym: the database that records it).
        synonym (bool): The name is one of the database's synonyms of the gene, not its name.
        releases (tuple[int, ...]): The releases at which the database attaches the name to the gene on the assembly
            that serves each, and the gene lies on the reference sequence, ascending.
    """

    name: str
    gene: str
    database: str
    synonym: bool
    releases: tuple[int, ...]


@dataclass(frozen=True)
class SourceInference(_Result):
    """The dating of one kind of identifier of a list (:py:attr:`ListDate.by_kind`; :py:func:`idtrack.dating.band_of`).

    An origin is a release, counted on the assembly that serves it (:py:mod:`idtrack.dating`, rules 1 and 2).

    Attributes:
        mode (str): The granularity of an origin: ``"release"``.
        band (tuple[Any, ...]): The releases the kind's identifiers cannot tell apart from the best one, best first,
            then by descending count; empty when none of them is found at any release.
        margin (int | None): The best release's count minus the count of the best release outside the band; ``None``
            when every release with a count is in the band.
        counts (tuple[tuple[Any, int], ...]): Every release with the number of distinct identifiers found there, by
            descending count, then release.
        identifiers (int): The distinct identifiers that count at one release at least.
        not_found (int): The distinct strings that count at no release: not in the graph, or read only as a synonym.
    """

    mode: str
    band: tuple[Any, ...]
    margin: int | None
    counts: tuple[tuple[Any, int], ...]
    identifiers: int
    not_found: int


@dataclass(frozen=True)
class AssemblyDescription(_Result):
    """One genome assembly of a loaded graph.

    Attributes:
        assembly (int): The assembly key of IDTrack's organism table.
        name (str | None): Ensembl's name of the assembly.
        releases (tuple[int, ...]): The releases at which the graph holds data of it.
        serves (tuple[int, ...]): The releases it serves (is the assembly whose annotation counts).
        external_databases (tuple[str, ...]): The external databases of the graph on it.
        synonym_databases (tuple[str, ...]): Those of :py:attr:`external_databases` that record synonyms (read under
            the database's name: ``from_database`` covers them).
    """

    assembly: int
    name: str | None
    releases: tuple[int, ...]
    serves: tuple[int, ...]
    external_databases: tuple[str, ...]
    synonym_databases: tuple[str, ...]


@dataclass(frozen=True)
class GraphDescription(_Result):
    """What a loaded graph holds (:py:meth:`idtrack.API.describe`), read from the graph without the network.

    Attributes:
        organism (str): The organism.
        primary_assembly (int): The assembly of the graph's snapshot release.
        snapshot_release (int): The last release of the graph.
        releases (tuple[int, ...]): Every release the graph covers.
        assemblies (tuple[AssemblyDescription, ...]): The assemblies, by the organism table's priority.
        serving_assembly (dict[str, int]): Release (as a string, a JSON key) to the assembly that serves it.
        external_databases (tuple[str, ...]): The external databases of the graph (any assembly), as
            :py:meth:`idtrack.API.external_databases` names them.
        synonym_databases (tuple[str, ...]): Those of :py:attr:`external_databases` that record synonyms.
        final_databases (tuple[str, ...]): The databases a conversion to the snapshot release can end in.
        forms (tuple[str, ...]): The Ensembl forms of the graph (``gene``, ``transcript``, ``translation``).
        format_version (int | None): The graph file's format version (``None`` for a graph made in memory).
        package_version (str | None): The IDTrack version that built the graph.
        package_commit (str | None): The git commit of IDTrack that built the graph, where it was known.
        content_digest (str | None): The digest of the graph's content.
        build_date (str | None): When the graph was built.
        counts (dict[str, int]): Counts of the build (nodes, edges, ...), as the graph file records them.
    """

    organism: str
    primary_assembly: int
    snapshot_release: int
    releases: tuple[int, ...]
    assemblies: tuple[AssemblyDescription, ...]
    serving_assembly: dict[str, int]
    external_databases: tuple[str, ...]
    synonym_databases: tuple[str, ...]
    final_databases: tuple[str, ...]
    forms: tuple[str, ...]
    format_version: int | None
    package_version: str | None
    package_commit: str | None
    content_digest: str | None
    build_date: str | None
    counts: dict[str, int] = field(default_factory=dict)


# The calendar's months in English, January first: the words of `ReleaseDate.text`, as Ensembl writes them.
_MONTH_NAMES: tuple[str, ...] = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


@dataclass(frozen=True)
class ReleaseDate(_Result):
    """The month in which Ensembl published a release (:py:func:`idtrack.releases.release_date`).

    Ensembl states a month and a year, never a day; so does a release date. It is the date of the release of
    Ensembl, the same for every organism and every graph, not the date a dataset was made.

    Attributes:
        release (int): The Ensembl release.
        year (int): The year Ensembl published it.
        month (int): The month, 1 to 12.
        sources (tuple[str, ...]): The statements of Ensembl that give this month, as codes of
            :py:data:`idtrack.releases.RELEASE_DATE_SOURCES`.
    """

    release: int
    year: int
    month: int
    sources: tuple[str, ...]

    @property
    def text(self) -> str:
        """The month and the year in words, as Ensembl writes them: ``May 2012``."""
        return f"{_MONTH_NAMES[self.month - 1]} {self.year}"

    @property
    def iso(self) -> str:
        """The month and the year as ISO 8601 writes a month: ``2012-05``."""
        return f"{self.year:04d}-{self.month:02d}"


@dataclass(frozen=True)
class GeneList(_Result):
    """A gene list as read from a file or a table: its identifiers, which column holds what, and how it was read.

    Every sequence of one entry per feature (:py:attr:`identifiers`, :py:attr:`symbols`, :py:attr:`ids`,
    :py:attr:`counts`) is in the order of the list's features and of the same length.

    Attributes:
        identifiers (tuple[str, ...]): The identifier of each feature as it is converted: its gene id where the list
            has a column of gene ids, else its symbol (or the one identifier of a plain list).
        symbols (tuple[str, ...] | None): Each feature's symbol, where the list has a column of names; ``None``
            otherwise.
        ids (tuple[str, ...] | None): Each feature's gene id, where the list has a column of Ensembl ids; ``None``
            otherwise.
        columns (tuple[str, ...]): The columns of the file as read (their header, or their positions ``"1"``, ``"2"``
            ...); empty for a plain list.
        source (str): What was read, in words: the file and the rule that decided each column (a reader can check
            what the reading decided).
        kind (str): The kind of file, a key of :py:data:`LIST_KINDS`.
        counts (tuple[float, ...] | None): Each feature's count, summed over cells, where the list was read from a
            matrix; ``None`` otherwise.
        set_apart (tuple[tuple[str, str], ...]): Rows of the file that are not genes and are not converted, each as
            ``(identifier, why)`` (a 10x feature of another type than ``Gene Expression``, with its type).

    Raises:
        idtrack.errors.IntegrityError: For a kind that is not one of :py:data:`LIST_KINDS`, or a sequence of features
            of another length than :py:attr:`identifiers`.
    """

    identifiers: tuple[str, ...]
    symbols: tuple[str, ...] | None
    ids: tuple[str, ...] | None
    columns: tuple[str, ...]
    source: str
    kind: str
    counts: tuple[float, ...] | None = None
    set_apart: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        """Check the kind and that every sequence of features is as long as the identifiers."""
        if self.kind not in LIST_KINDS:
            raise IntegrityError(f"A gene list has a kind that is not one of LIST_KINDS: {self.kind!r}.")
        for name in ("symbols", "ids", "counts"):
            values = getattr(self, name)
            if values is not None and len(values) != len(self.identifiers):
                raise IntegrityError(
                    f"A gene list's {name} hold {len(values)} entries for {len(self.identifiers)} identifiers."
                )

    def __len__(self) -> int:
        """Return the number of features."""
        return len(self.identifiers)


@dataclass(frozen=True)
class ListDate(_Result):
    """The dating of a gene list: the range of releases its identifiers cannot tell apart, and what it rests on.

    Attributes:
        range (ReleaseRange | None): The releases the list's identifiers fit alike; ``None`` when nothing of the list
            is found at any release, or none of the releases it fits was in use when it was written (``written``).
        assembly (str | None): The name of the assembly that serves the range; ``None`` when the range spans two
            assemblies or there is no range.
        datable (bool): The range is narrow enough to read the list at it: it spans one assembly and at most
            :py:data:`idtrack.dating.DATABLE_YEARS` years (else :py:attr:`sentence` says that it cannot tell when the
            list was written).
        years (tuple[int, int] | None): The years Ensembl published the range's first and last releases; ``None``
            without a range (or where the table of release dates states none).
        rests_on (str): Which kinds of identifier the dating rests on: ``"gene ids"``, ``"symbols"`` or
            ``"gene ids and symbols"``.
        found (int): The distinct identifiers found at the range.
        distinct (int): The distinct identifiers of the list (for a :py:class:`GeneList`, of its ids and its names
            together).
        margin (int | None): The count at the range minus the count of the best release outside it; ``None`` when
            every release of the graph is in the range.
        next_best (int | None): The best release outside the range; ``None`` likewise.
        by_kind (dict[str, SourceInference]): The dating of each kind of identifier apart, with its counts per
            release: ``"gene ids"`` for Ensembl ids (of genes, transcripts and translations, with or without a
            version), ``"symbols"`` for every other string (:py:data:`idtrack.dating.KINDS`).
        changes_if_read_today (int | None): The identifiers whose best answer read at the range differs from the
            answer read without a release; ``None`` where it was not counted.
        differ_within_range (int | None): The identifiers whose answers differ between releases of the range (each a
            tie with the note ``answers_differ_in_range`` when the list is read at the range); ``None`` where it was
            not counted.
        sentence (str): The dating in one sentence for a reader: "written at Ensembl 74 (December 2013) or 75
            (February 2014), GRCh37; by its gene ids, ... of ... identifiers found", or "cannot tell when it was
            written: ..." with the releases the list fits alike and why.
    """

    range: ReleaseRange | None
    assembly: str | None
    datable: bool
    years: tuple[int, int] | None
    rests_on: str
    found: int
    distinct: int
    margin: int | None
    next_best: int | None
    by_kind: dict[str, SourceInference]
    changes_if_read_today: int | None
    differ_within_range: int | None
    sentence: str


@dataclass(frozen=True)
class GeneVersion(_Result):
    """One version of a gene id over its releases (:py:class:`GeneLife`).

    Attributes:
        gene (str): The gene id with version.
        active (tuple[tuple[int, int], ...]): The inclusive release ranges in which the version exists, on the assembly
            that serves each release; a range of a version still listed at the graph's last release ends there.
        non_reference (tuple[tuple[int, int], ...]): The release ranges in which it lies outside the reference
            sequence (an alternative locus, a patch, an LRG record).
        places (tuple[GenePlace, ...]): Where it lies at its releases (on the assembly that serves each).
    """

    gene: str
    active: tuple[tuple[int, int], ...]
    non_reference: tuple[tuple[int, int], ...]
    places: tuple[GenePlace, ...]


@dataclass(frozen=True)
class GeneLife(_Result):
    """One gene id's life over the releases of a graph: every version, place, name and link, both ways.

    The links are the events of Ensembl's gene id history as the graph stores them, each a :py:class:`PathStep` from
    the event's earlier version (:py:attr:`PathStep.source`) to its later one (:py:attr:`PathStep.target`), with
    Ensembl's score, the other ids of its fork and merge groups counted (:py:attr:`PathStep.splits`,
    :py:attr:`PathStep.merges`), its reason and where the later gene lies relative to the earlier one.

    Attributes:
        gene (str): The gene id without version.
        organism (str): The graph's organism.
        active (tuple[tuple[int, int], ...]): The inclusive release ranges in which some version of the id is listed;
            a gap between two ranges is a release step at which Ensembl listed the id no longer and later again.
        retired (int | None): The first release of the graph that no longer lists the id, after its last range;
            ``None`` while the graph's last release lists it. The id's links of :py:attr:`after` at that release step,
            if any, name the ids it passed to.
        versions (tuple[GeneVersion, ...]): Every version the graph holds, ascending.
        names (tuple[NameMatch, ...]): Every name external databases attach to any of its versions (to the gene
            itself, not to its transcripts or translations), per database and releases, at the releases at which the
            version lies on the reference sequence (as :py:meth:`idtrack.API.names_of`); sorted by database, names
            before synonyms, then by first release.
        within (tuple[PathStep, ...]): Every event between two versions of the id itself, in the order of releases: a
            new version (``history``), or a scored re-mapping of a version to itself (``self_loop``).
        before (tuple[PathStep, ...]): Every link that enters one of its versions from another gene id (its
            predecessors), in the order of releases.
        after (tuple[PathStep, ...]): Every link that leaves one of its versions to another gene id (its successors),
            in the order of releases.
    """

    gene: str
    organism: str
    active: tuple[tuple[int, int], ...]
    retired: int | None
    versions: tuple[GeneVersion, ...]
    names: tuple[NameMatch, ...]
    within: tuple[PathStep, ...]
    before: tuple[PathStep, ...]
    after: tuple[PathStep, ...]


# The results below hold pandas and NumPy objects: frozen, compared by identity. A join's report and a crosswalk write
# their frames as lists of row objects (`to_dict`) and read them back with their dtypes (`from_dict`).


def _rows_of(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Return a frame's rows as JSON objects, the frame's columns in its order.

    An integer is written as a plain integer, a float as a plain float and a missing number as ``None`` (JSON's
    ``null``); every other cell as the string the TSV holds.
    """
    import numpy as np

    def cell(value: Any) -> Any:
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return None if math.isnan(value) else float(value)
        return "" if value is None else str(value)

    columns = [str(column) for column in frame.columns]
    return [dict(zip(columns, map(cell, values))) for values in frame.itertuples(index=False, name=None)]


def _frame_of(rows: list[dict[str, Any]], columns: Iterable[str], numbers: Mapping[str, str]) -> pd.DataFrame:
    """Return the frame of :py:func:`_rows_of`'s rows: the columns in order, the numbers of *numbers*, the rest text."""
    import pandas as pd

    columns = list(columns)
    frame = pd.DataFrame([[row[column] for column in columns] for row in rows], columns=columns)
    return frame.astype({column: numbers.get(column, "str") for column in columns})


@dataclass(frozen=True, eq=False)
class JoinReport:
    """Two gene lists joined: one row per feature of either side, the counts per class, the most counted of each.

    Attributes:
        table (pandas.DataFrame): One row per feature of either side: ``side``, ``position``, ``written_symbol``, the
            :py:data:`STANDARD_COLUMNS`, then :py:data:`idtrack.join.JOIN_COLUMNS`: the keys of exact matching, the
            ``partner`` (the other side's features on the same gene), ``counts``, what each method of
            :py:data:`JOIN_METHODS` does, ``report_class`` (a key of ``REPORT_CLASSES["join"]``) and ``rests_on``.
        summary (dict[str, Any]): Counts per class and per route, for each side, by features and by counts (JSON
            data); with every method of :py:data:`JOIN_METHODS` compared.
        top (dict[str, pandas.DataFrame]): Per class, its most counted features with their path in one line each.
        provenance (Provenance): The call.
    """

    table: pd.DataFrame
    summary: dict[str, Any]
    top: dict[str, pd.DataFrame]
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        """Return the report as plain JSON data (``json.dumps(..., allow_nan=False)`` writes it).

        Returns:
            dict[str, Any]: ``table`` (one object per row, the columns of :py:data:`idtrack.join.TABLE_COLUMNS` in
            order: integers and floats as numbers, a missing count ``null``, every other cell the string the TSV
            holds), ``summary`` as it is, ``top`` (per class of ``REPORT_CLASSES["join"]``, its rows in the columns of
            :py:data:`idtrack.join.TOP_COLUMNS`), ``provenance`` and ``methods_sentence`` (computed from the rest, and
            not read back).
        """
        return {
            "table": _rows_of(self.table),
            "summary": self.summary,
            "top": {name: _rows_of(frame) for name, frame in self.top.items()},
            "provenance": self.provenance.to_dict(),
            "methods_sentence": self.methods_sentence(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JoinReport:
        """Read a report back from :py:meth:`to_dict`'s data, its frames with the dtypes a join gives them.

        Args:
            data: The data.

        Returns:
            JoinReport: The report.
        """
        from idtrack.join import NUMBER_COLUMNS, TABLE_COLUMNS, TOP_COLUMNS

        return cls(
            table=_frame_of(data["table"], TABLE_COLUMNS, NUMBER_COLUMNS),
            summary=data["summary"],
            top={name: _frame_of(rows, TOP_COLUMNS, NUMBER_COLUMNS) for name, rows in data["top"].items()},
            provenance=Provenance.from_dict(data["provenance"]),
        )

    def methods_sentence(self) -> str:
        """Return the sentence a Methods section prints for the join (:py:func:`idtrack.report.methods_sentence`)."""
        from idtrack import report

        return report.methods_sentence(self)

    def to_html(self, target: str) -> None:
        """Write the one-page report (:py:func:`idtrack.report.write_join_html`)."""
        from idtrack import report

        report.write_join_html(self, target)

    def to_tsv(self, target: str | IO[str]) -> None:
        """Write the table with its provenance (:py:func:`idtrack.report.write_table`; ``.parquet``: Parquet)."""
        from idtrack import report

        report.write_table(self.table, self.provenance, target)


@dataclass(frozen=True, eq=False)
class Crosswalk:
    """Every gene id of one release with what became of it at another: a whole-release table.

    Attributes:
        table (pandas.DataFrame): One row per gene id of the earlier release (those not active at the later one,
            unless every id was asked), the columns of :py:data:`idtrack.crosswalk.CROSSWALK_COLUMNS`: its version and
            symbol, the releases, ``report_class`` (a key of ``REPORT_CLASSES["crosswalk"]``), the new ids and
            symbols, the conversion's words, the links, Ensembl's scores of the record's events (listed, never
            multiplied), the places and the path in one line.
        provenance (Provenance): The call.
    """

    table: pd.DataFrame
    provenance: Provenance

    def to_dict(self) -> dict[str, Any]:
        """Return the crosswalk as plain JSON data (``json.dumps(..., allow_nan=False)`` writes it).

        Returns:
            dict[str, Any]: ``table`` (one object per row, the columns of
            :py:data:`idtrack.crosswalk.CROSSWALK_COLUMNS` in order: the releases as integers, every other cell the
            string the TSV holds) and ``provenance``.
        """
        return {"table": _rows_of(self.table), "provenance": self.provenance.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Crosswalk:
        """Read a crosswalk back from :py:meth:`to_dict`'s data, its table with the dtypes a crosswalk gives it.

        Args:
            data: The data.

        Returns:
            Crosswalk: The crosswalk.
        """
        from idtrack.crosswalk import CROSSWALK_COLUMNS, NUMBER_COLUMNS

        return cls(
            table=_frame_of(data["table"], CROSSWALK_COLUMNS, NUMBER_COLUMNS),
            provenance=Provenance.from_dict(data["provenance"]),
        )

    def to_tsv(self, target: str | IO[str]) -> None:
        """Write the table as TSV with its provenance (:py:func:`idtrack.report.write_table`)."""
        from idtrack import report

        report.write_table(self.table, self.provenance, target)

    def to_parquet(self, target: str) -> None:
        """Write the table as Parquet with its provenance in the metadata (the extra ``parquet``).

        Args:
            target: The file, its name ending in ``.parquet``.

        Raises:
            idtrack.errors.InvalidArgumentError: If the name does not end in ``.parquet``.
        """
        from idtrack import report

        if not target.endswith(".parquet"):
            raise InvalidArgumentError(f"A Parquet file's name ends in .parquet, got {target!r}.", argument="target")
        report.write_table(self.table, self.provenance, target)


@dataclass(frozen=True, eq=False)
class VocabularyMap:
    """A dataset's features mapped onto a model's vocabulary: which feature feeds which token.

    Attributes:
        index (numpy.ndarray): For each feature, the position of the token it feeds, or ``-1``.
        plan (pandas.DataFrame): Per token, the features summed into it.
        measured (numpy.ndarray): For each token, whether it received a measured feature (bool).
        table (pandas.DataFrame): Per feature, the :py:data:`STANDARD_COLUMNS` and
            :py:data:`idtrack.vocabulary.VOCABULARY_COLUMNS`: its tokens, what exact matching would feed it, its weight,
            counts and ``report_class`` (a key of ``REPORT_CLASSES["vocab"]``).
        ties (str): The tie policy, a key of :py:data:`TIE_POLICIES`.
        provenance (Provenance): The call.

    Raises:
        idtrack.errors.IntegrityError: For a tie policy that is not one of :py:data:`TIE_POLICIES`.
    """

    index: np.ndarray
    plan: pd.DataFrame
    measured: np.ndarray
    table: pd.DataFrame
    ties: str
    provenance: Provenance

    def __post_init__(self) -> None:
        """Check the tie policy."""
        if self.ties not in TIE_POLICIES:
            raise IntegrityError(f"A vocabulary map has a tie policy that is not one of TIE_POLICIES: {self.ties!r}.")

    def report(self) -> dict[str, Any]:
        """Return the counts of the map (:py:func:`idtrack.vocabulary.summary`)."""
        from idtrack import vocabulary

        return vocabulary.summary(self)

    def apply(self, data: Any) -> tuple[Any, np.ndarray]:
        """Return a matrix in the vocabulary's order and the mask of measured tokens (:py:func:`idtrack.vocabulary.apply`)."""
        from idtrack import vocabulary

        return vocabulary.apply(self, data)


@dataclass(frozen=True, eq=False)
class VocabularyCard:
    """What a model's vocabulary is: its digest, its dating, what became of its tokens, tokens of one gene.

    Attributes:
        sha256 (str): The sha256 of the token list as given (one token per line, in order, UTF-8).
        size (int): The number of tokens.
        dated (ListDate): The vocabulary dated as a gene list.
        fates (dict[str, int]): The tokens per key of :py:data:`CHANGES`, read at their dated range and carried to the
            graph's snapshot release, and ``none`` for the tokens whose result states no change (no candidate, and not
            ``retired``).
        two_tokens (pandas.DataFrame): The genes that two or more tokens reach (tokens of status ``converted`` or
            ``no_target``): ``gene``, ``symbol``, ``tokens``, ``positions`` and ``cause`` (a key of
            :py:data:`idtrack.vocabulary.TWO_TOKEN_CAUSES`).
        provenance (Provenance): The call.
    """

    sha256: str
    size: int
    dated: ListDate
    fates: dict[str, int]
    two_tokens: pd.DataFrame
    provenance: Provenance


__all__ = [
    "AGREEMENTS",
    "ASSEMBLY_RELATIONS",
    "CHANGES",
    "DECIDED_BY",
    "EVIDENCE_KINDS",
    "JOIN_METHODS",
    "LIST_KINDS",
    "MATCH_PREFIXES",
    "MATCH_STEPS",
    "NOTE_CODES",
    "NOTE_TONES",
    "ORIGINS",
    "PLACE_CLASSES",
    "PLACE_RELATIONS",
    "READING_REASONS",
    "REPORT_CLASSES",
    "ROUTES",
    "SHARED_IDENTIFIER_RULES",
    "SHARED_IDENTIFIER_RULES_TAKEN",
    "STANDARD_COLUMNS",
    "STATEMENTS",
    "STATUSES",
    "STATUS_NOTE_CODES",
    "STEP_KINDS",
    "STEP_REASONS",
    "STEP_REASON_TITLES",
    "STRATEGIES",
    "TIE_POLICIES",
    "AssemblyDescription",
    "Candidate",
    "ConversionResult",
    "ConversionTable",
    "Crosswalk",
    "ErrorInfo",
    "EvidenceKind",
    "EvidenceRow",
    "ExplainedPath",
    "GeneLife",
    "GeneList",
    "GenePlace",
    "GeneVersion",
    "GraphDescription",
    "JoinReport",
    "ListDate",
    "NameMatch",
    "Note",
    "NoteCode",
    "OtherReading",
    "PathNode",
    "PathStep",
    "Provenance",
    "ReleaseDate",
    "SharedIdentifierCheck",
    "SourceInference",
    "SymbolSource",
    "VocabularyCard",
    "VocabularyMap",
    "check_strategy",
    "class_of",
    "route_of",
]
