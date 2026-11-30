"""The typed results of IDTrack's public calls, and the words every output of IDTrack uses.

Every result is plain data: strings, integers, floats (never NaN or infinity: a missing number is ``None``),
booleans, ``None``, tuples and nested results. ``to_dict()`` turns a result into ``dict``/``list``/scalars that
``json.dumps(..., allow_nan=False)`` writes, and ``from_dict()`` reads it back into an equal result. The results
that hold tables (:py:class:`JoinReport`, :py:class:`Crosswalk`, :py:class:`VocabularyMap`,
:py:class:`VocabularyCard`) hold pandas and NumPy objects and are written by their own methods instead.

**One vocabulary.** Every row IDTrack writes carries the same fields with the same words, each word defined once
here, with its meaning, as a table a program can read:

- :py:data:`STATUSES`: what came back (``converted``, ``tie``, ``no_target``, ``unresolved``, ``not_found``,
  ``unknown_version``, ``error``);
- :py:data:`ROUTES`: what the answer rests on (``same_id``, ``gene_record``, ``transcript_record``, ``inferred``);
- :py:data:`CHANGES`: what became of the identifier between the release it was read at and the target;
- :py:data:`NOTE_CODES` with :py:data:`NOTE_TONES`: what a reader should weigh, as :py:class:`Note` objects;
- :py:data:`REPORT_CLASSES`: the classes of the reports of joins, crosswalks and vocabularies;
- :py:data:`STEP_KINDS`, :py:data:`LINK_KINDS`, :py:data:`CRITERIA`, :py:data:`STANDARD_COLUMNS` and the other
  tables below.

**The results.**

- :py:class:`ConversionResult`: one identifier converted (:py:meth:`idtrack.API.convert`). Its
  :py:attr:`~ConversionResult.candidates` are every target the search reached, ranked, the best marked
  (:py:attr:`Candidate.best`); ``best`` and ``all`` are two views of the one search
  (:py:meth:`ConversionResult.view`). :py:attr:`~ConversionResult.decided_by` names the criterion that put the best
  answer before the runner-up, :py:attr:`~ConversionResult.status` says what came back and
  :py:attr:`~ConversionResult.notes` say, in words, what a reader should weigh.
- :py:class:`ConversionTable`: the results of a batch (:py:meth:`idtrack.API.convert_many`), with the
  :py:class:`Provenance` of the call.
- :py:class:`ExplainedPath`: the path of every candidate as data, one graph per conversion (nodes and steps),
  with every bridge the search considered and the rule that took or refused it (:py:class:`BridgeCheck`).
- :py:class:`GraphDescription`: what a loaded graph holds, without the network.
- :py:class:`NameMatch`: a name of an external database attached to a gene at releases.
- :py:class:`ReleaseDate`: the month Ensembl published a release (:py:mod:`idtrack.releases`).
- :py:class:`GeneList`, :py:class:`ListDate`: a gene list as read from a file, and the dating of a list.
- :py:class:`JoinReport`, :py:class:`Crosswalk`, :py:class:`VocabularyMap`, :py:class:`VocabularyCard`,
  :py:class:`GeneLife`: the results of joining two lists, of a whole-release table, of mapping onto a model's
  vocabulary, of describing a vocabulary and of one gene's life over the releases.

This module imports only :py:mod:`idtrack.errors` (and, to read a result back, :py:mod:`idtrack.releases` for
:py:class:`idtrack.releases.ReleaseRange`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
import types
import typing
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload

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
#: strongest to the weakest. The weakest link on a path decides its route (:py:func:`route_of`).
ROUTES: dict[str, str] = {
    "same_id": (
        "The identifier is the answer's gene id (a version of it), or a name of it at the release read: no link "
        "between two gene ids."
    ),
    "gene_record": "Every link between two gene ids is an event of Ensembl's gene id history.",
    "transcript_record": (
        "A link is Ensembl's own statement at another level: a recorded event of a transcript or translation id whose "
        "successor belongs to another gene, or a transcript or translation id that Ensembl kept under another gene."
    ),
    "inferred": (
        "A link is IDTrack's inference where Ensembl's record ends: a gene at the identical place, or an identifier "
        "two genes carried (a bridge)."
    ),
}

#: What became of an identifier between the release it was read at and the target release
#: (:py:attr:`ConversionResult.change`): change to meaning.
CHANGES: dict[str, str] = {
    "unchanged": "The same gene id (versions apart), and a name typed is still a name of it at the target release.",
    "renamed": (
        "The same gene; the name typed is no longer its name at the target release, and names no other gene there."
    ),
    "reassigned": (
        "The string typed names, by the organism's name authority, another gene at the target release than the answer."
    ),
    "replaced": "The answer is another gene id, reached by one chain of links without a split or a merge.",
    "split": "The entry gene's lineage leads to several genes at the target release (the answer is one of them, or a tie).",
    "merged": "The answer gene also receives other genes of the release read (a merge of Ensembl's on the path).",
    "retired": "No gene at the target release (the status is ``unresolved``).",
}

#: How much a :py:class:`Note` weighs: tone to meaning.
NOTE_TONES: dict[str, str] = {
    "warning": "It changes how far the answer can be trusted: read it before using the answer.",
    "fact": "It says what happened, and does not change how far the answer can be trusted.",
}


@dataclass(frozen=True)
class NoteCode:
    """The tone and the meaning of a code of :py:data:`NOTE_CODES`.

    Attributes:
        tone (str): A key of :py:data:`NOTE_TONES`.
        meaning (str): What a note of the code says, in general words (a note's own text gives the row's values).
    """

    tone: str
    meaning: str


#: What a reader should weigh about one answer (:py:attr:`Note.code`): code to its tone and meaning. The first codes
#: say why a result has no target, or answers another question than the one asked; the others describe the reading,
#: the path and the answer.
NOTE_CODES: dict[str, NoteCode] = {
    # why there is no target, or another question was answered
    "not_in_graph": NoteCode("fact", "The identifier is not an identifier of this graph at any release."),
    "unknown_version": NoteCode(
        "fact", "The identifier is an Ensembl id, or a sequence accession, with a version this graph does not hold."
    ),
    "not_an_id_of_database": NoteCode(
        "fact", "The identifier is an Ensembl id, not an id of the database named as its source."
    ),
    "never_active": NoteCode(
        "fact", "The identifier is never active on the assemblies that serve the releases of this graph."
    ),
    "no_gene_at_start": NoteCode("fact", "At the release it is read at, the identifier is attached to no gene."),
    "no_path_to_target": NoteCode(
        "fact", "Neither Ensembl's record nor an inferred link allowed leads to a gene at the target release."
    ),
    "no_id_in_final_database": NoteCode("fact", "The genes reached have no id in the database asked."),
    "error": NoteCode("warning", "The conversion of this identifier raised an error (see `error`)."),
    "read_at_another_release": NoteCode(
        "warning",
        "The graph does not hold the identifier at the release given (`read_at_given`); it was read where the graph "
        "holds it (`read_at`), so the answer is what the identifier meant there, which can be another gene than the "
        "one it meant at the release given.",
    ),
    "version_not_judged": NoteCode(
        "fact",
        "The version written after the accession was not judged: Ensembl's records hold only an edit counter of the "
        "records of its database, not a version of the sequence; the accession was read without it.",
    ),
    # how the identifier was read
    "match_synonym": NoteCode("warning", "The identifier was read as a synonym, not as the name or id itself."),
    "match_copy": NoteCode(
        "warning",
        "The item was read as the copy of another item of the batch (a name with a suffix that single-cell tools "
        "append to make names unique).",
    ),
    "match_case": NoteCode("warning", "The identifier matched only without letter case."),
    "match_separator": NoteCode("warning", "The identifier matched only with its separators taken as one."),
    "match_version_newer_than_graph": NoteCode(
        "warning",
        "The identifier's version is newer than any version the graph holds: it was read as the latest version held.",
    ),
    "match_unicode": NoteCode("fact", "The identifier was read after a Unicode normalisation."),
    "match_punctuation": NoteCode("fact", "The identifier was read with stray punctuation removed."),
    "match_par_y": NoteCode("fact", "A gene's copy on the Y chromosome's pseudoautosomal region was read as its gene."),
    "match_lrg": NoteCode("fact", "An LRG record was read as the gene it describes."),
    "bare_number": NoteCode(
        "warning",
        "The identifier is a bare number, read in every database whose ids are numbers, and the graph holds it only "
        "at an earlier release than the target: it was read as an id of a database of that time, which may not be the "
        "one meant.",
    ),
    "number_read": NoteCode(
        "fact",
        "The identifier is a bare number, read in every database whose ids are numbers; naming the database "
        "(`from_database`) reads it in one database only.",
    ),
    "other_release": NoteCode(
        "warning",
        "At other releases the same string is read otherwise and answers other genes than the best answer, part of "
        "it, or none: a list made at that time means those.",
    ),
    "other_release_same_gene": NoteCode(
        "fact",
        "At other releases the same string is read otherwise but answers the same genes as the best answer.",
    ),
    "other_reading": NoteCode(
        "warning",
        "The same string is also read as another identifier, with another answer (`other_readings` give each, with "
        "its reason: among them a name that is also a recorded synonym of another gene).",
    ),
    "also_read_same_step": NoteCode("fact", "The same string is also read as another identifier at the same step."),
    "spreadsheet_date": NoteCode(
        "warning",
        "The string is of a form a spreadsheet gives a symbol it read as a date; the symbols it can be are reported as "
        "other readings, never as the answer.",
    ),
    "greek_letter": NoteCode(
        "warning",
        "The string holds a Greek letter; read with the letter as its Latin initial, it names the genes reported as "
        "other readings, never as the answer.",
    ),
    "answers_differ_in_range": NoteCode(
        "warning",
        "The identifier was read at a range of releases and its answers differ inside the range: the answer is the "
        "tie of those answers, and the note names which release gives which gene.",
    ),
    # what the answer is made of
    "tie": NoteCode(
        "warning", "Several genes (or ids) that the evidence cannot rank; the note says what each rests on."
    ),
    "renamed": NoteCode(
        "fact", "The name typed is a former name of the answer gene, which carries another name today."
    ),
    "name_now_another_gene": NoteCode(
        "warning",
        "At the target release, the name typed is the organism's name authority's symbol of a gene outside the best "
        "answer, and no gene of the best answer carries it: the name was followed with its gene from the release it "
        "was read at, and at the target release the authority gives it to another gene.",
    ),
    "name_elsewhere": NoteCode(
        "warning",
        "The name is read through several databases at the release read, but the best answer through some of them "
        "only, and no gene of it has the name from a name authority or as Ensembl's display name: the databases left "
        "out give the name to other genes.",
    ),
    "replaced": NoteCode("fact", "The answer is another gene id than the one read, by one chain of links."),
    "split": NoteCode(
        "warning", "The gene read leads to several genes at the target release; the answer is one of them, or a tie."
    ),
    "merged": NoteCode("fact", "The answer gene also receives other genes of the release read (a merge of Ensembl's)."),
    "split_ranked": NoteCode(
        "fact",
        "The runner-up leaves the best answer's path where Ensembl's history branches (a split), and Ensembl's scores "
        "or the candidates' annotation decided between them, not which of them lies where the gene came from.",
    ),
    "own_continuation": NoteCode(
        "warning",
        "The best answer's path leaves the entry gene's stable id while the id itself lived on: a candidate ranked "
        "below follows the id to a later version.",
    ),
    "unscored": NoteCode(
        "warning",
        "The best answer's path holds steps of Ensembl's history between two different gene ids to which Ensembl gave "
        "no score.",
    ),
    "lowest_score": NoteCode(
        "fact", "The lowest of Ensembl's mapping scores on the best answer's path, stated exactly."
    ),
    "places_apart": NoteCode(
        "warning",
        "A step of Ensembl's history on the best answer's path joins two genes that do not lie at one place: the "
        "path follows Ensembl's record, which moved the gene.",
    ),
    "gene_at_old_place": NoteCode(
        "warning",
        "Every recorded successor lies elsewhere, and a gene lies at the identical place of the gene read: that gene "
        "is listed as another candidate.",
    ),
    "history_places_unknown": NoteCode(
        "fact",
        "A step of Ensembl's history on the best answer's path joins genes whose places cannot be compared (never on "
        "one assembly at one time, and nothing tells them apart); the path follows Ensembl's record.",
    ),
    "transcript_record": NoteCode(
        "warning",
        "Ensembl's record of the gene ends; the link to the answer is Ensembl's record of one of its transcripts or "
        "translations, which continues under another gene.",
    ),
    "same_coordinates": NoteCode(
        "warning",
        "Ensembl's record of the gene ends; the answer lies at exactly the same place (IDTrack's inferred link).",
    ),
    "bridge": NoteCode(
        "warning",
        "The best answer is reached through a bridge: where Ensembl's record gives the gene no successor, the path "
        "passes to another gene that carried the same identifier, where their places overlap or cannot be compared. "
        "That is IDTrack's inference, not Ensembl's record.",
    ),
    "bridge_beside": NoteCode(
        "warning",
        "A bridge on the best answer's path joins two genes that both exist at one release: the gene it enters lived "
        "beside the gene it leaves rather than after it.",
    ),
    "bridge_rival": NoteCode(
        "warning",
        "The bridge taken enters the gene nearest in releases, while another gene, reached by a bridge through other "
        "identifiers, ranks below by the bridge's gap alone.",
    ),
    "places_unknown": NoteCode(
        "warning",
        "A bridge of the best answer's path joins genes whose places cannot be compared, so it was taken without a "
        "check of places.",
    ),
    "outside_reference": NoteCode(
        "warning",
        "Every gene of the best answer lies outside the reference sequence at the target release (on a haplotype, a "
        "patch or an alternative locus).",
    ),
    "listed_as_copy": NoteCode(
        "fact",
        "The best answer is also listed among the copies the result sets apart (`alternative_locus_genes`): code that "
        "drops the genes of that list would drop it.",
    ),
    # the ids in the database asked
    "final_other_release": NoteCode(
        "warning",
        "The id in the database asked is attached, at the target release, to a transcript or translation the gene had "
        "at another release, not to the gene itself.",
    ),
    "one_gene": NoteCode(
        "fact",
        "The targets are every id the best gene carries in the database asked: IDTrack converts at the level of the "
        "gene.",
    ),
    "projected_symbols": NoteCode(
        "fact",
        "The database asked is a symbol database that is not the organism's name authority: it holds another "
        "authority's symbols as Ensembl projects them onto the organism's genes.",
    ),
    "cross_reference": NoteCode(
        "fact",
        "The answer is read through, or answers in, a database of accessions: its ids reach the graph as Ensembl's "
        "cross-references, so an id answers the gene Ensembl gives it.",
    ),
    "target_at_other_releases": NoteCode(
        "fact",
        "No gene of the answer has an id in the database asked at the target release, but the database gives the "
        "gene ids at other releases.",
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
    "bridge_near": (
        "The history reaches no gene at the target release: the walk leaves the gene through an id it carries."
    ),
    "bridge_far": "The walk enters another gene that carries the same id.",
    "final": "The gene carries the id in the final database at the target release.",
    "final_other_release": (
        "The id is attached at the target release to a transcript or translation the gene had at another release."
    ),
    "mitochondrial_genome": (
        "Refused: Ensembl's history gives the id of a gene of the mitochondrial genome to a gene of a nuclear sequence, "
        "or the reverse; that is no lineage, and the walk does not follow it."
    ),
}

#: Where two genes lie relative to each other (:py:attr:`BridgeCheck.places` and :py:attr:`PathStep.places`), from
#: the places the graph holds (:py:meth:`idtrack.TheGraph.places`). Two places are compared base by base on one
#: assembly and on its reference sequence (they overlap when they share a base on one sequence region and one strand),
#: and across an assembly change where Ensembl's mapping of the two assemblies carries the earlier place onto the later
#: assembly; a copy on a patch or haplotype is compared by the reference region its assembly exception replaces; across
#: assemblies otherwise, two genes that lie on chromosomes or the mitochondrial genome only, on sequences of different
#: names, lie apart (:py:func:`idtrack.graph.genes.relation`).
PLACE_RELATIONS: dict[str, str] = {
    "same_place": (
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

#: Why a bridge between two genes was taken or refused (:py:attr:`BridgeCheck.through`). A bridge is evidence that one
#: gene became the other only when the id leaves one gene for the other at the same place.
BRIDGE_RULES: dict[str, str] = {
    "same_place": (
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
    "synonym": "Refused: a synonym is no bridge (it names other genes too often to stand for one).",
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

#: The rules of :py:data:`BRIDGE_RULES` under which a bridge is taken.
BRIDGE_RULES_TAKEN: frozenset[str] = frozenset({"same_place", "never_shared", "outside_reference"})

#: The criteria that order candidates, in the order in which they decide (:py:attr:`ConversionResult.decided_by`):
#: being the queried gene id's own version; the confidence of the final hop; the tier of the weakest link
#: (:py:data:`ROUTES`); the bridges and their gap; the identifier being an entry gene's display name; the databases that
#: support the identifier on the entry gene; then, between successors of one entry gene: steps without a score of
#: Ensembl's, a successor that moved away from the old place, Ensembl's mapping score, the target being the identifier
#: itself, and the gene's annotation. ``decided_by`` names the first that differs between the best answer and the
#: runner-up; a criterion on which every candidate is equal never decides.
CRITERIA: tuple[str, ...] = (
    "own_version",
    "final_confidence",
    "tier",
    "bridges",
    "bridge_gap",
    "display_name",
    "entry_support",
    "unscored",
    "moved",
    "score",
    "same_as_query",
    "annotation",
)

#: The kinds of the steps of an explained path (:py:attr:`PathStep.kind`): kind to meaning.
STEP_KINDS: dict[str, str] = {
    "identity": "The gene is its own answer: it exists at the target release.",
    "entry": "From the identifier to the gene it stands for at the release it is read at.",
    "history": "An event of Ensembl's gene id history.",
    "self_loop": "A scored re-mapping of a gene to itself in Ensembl's history.",
    "transcript_history": (
        "A recorded event of a transcript id of the gene whose successor belongs to another gene (Ensembl's record at "
        "the transcript level)."
    ),
    "translation_history": (
        "A recorded event of a translation id of the gene whose successor belongs to another gene (Ensembl's record "
        "at the translation level)."
    ),
    "kept_transcript": "A transcript id of the gene that Ensembl keeps under another gene at a later release.",
    "kept_translation": "A translation id of the gene that Ensembl keeps under another gene at a later release.",
    "same_coordinates": (
        "IDTrack's inferred link where Ensembl's record ends: a gene that begins next at exactly the same place."
    ),
    "bridge_near": (
        "The first side of a bridge (IDTrack's inferred link): the path leaves the gene through an identifier it "
        "carries."
    ),
    "bridge_far": "The second side of a bridge: the path enters another gene that carries the same identifier.",
    "final": "From the gene to its id in the database asked.",
    "final_other_release": (
        "From the gene to its id in the database asked, attached at the target release to a transcript or translation "
        "the gene had at another release."
    ),
}

#: The kinds of the links between two different gene ids on a path (:py:attr:`Candidate.links`), each with the route
#: it gives (a key of :py:data:`ROUTES`). A bridge is one link made of the steps ``bridge_near`` and ``bridge_far``.
LINK_KINDS: dict[str, str] = {
    "history": "gene_record",
    "transcript_history": "transcript_record",
    "translation_history": "transcript_record",
    "kept_transcript": "transcript_record",
    "kept_translation": "transcript_record",
    "same_coordinates": "inferred",
    "bridge": "inferred",
}


def route_of(links: Iterable[str]) -> str:
    """Return the route of a path from the kinds of its links between two gene ids: the weakest link decides.

    Args:
        links: Keys of :py:data:`LINK_KINDS`, in any order.

    Returns:
        str: A key of :py:data:`ROUTES`: ``same_id`` without a link.

    Raises:
        idtrack.errors.IntegrityError: For a kind that is not a key of :py:data:`LINK_KINDS`.
    """
    order = list(ROUTES)
    weakest = 0
    for link in links:
        if link not in LINK_KINDS:
            raise IntegrityError(f"A path holds a link of an unknown kind: {link!r}; known: {list(LINK_KINDS)}.")
        weakest = max(weakest, order.index(LINK_KINDS[link]))
    return order[weakest]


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
        "Stray punctuation was removed before matching: quotes around the identifier, and the punctuation that ends a "
        "sentence, a clause or an item of a list at its end (a semicolon, comma, full stop, colon, exclamation or "
        "question mark)."
    ),
    "par_y": (
        "GENCODE's form of the Y copy of a pseudoautosomal gene (<id>_PAR_Y) was read as the gene's id; the Y copy is "
        "reported apart."
    ),
    "lrg": "An LRG record's id, answered with the gene the record describes.",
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
        "kept": "The same gene on both sides, joined by every route.",
        "lost_by_id": "Exact matching by gene id has no row for it: its gene id without version is not on the other side.",
        "lost_by_symbol": "Exact matching by symbol has no row for it: its symbol is not on the other side.",
        "restored": (
            "Lost by exact matching, joined through identifier history (with its route: by a recorded link, at another "
            "level of Ensembl's record, or by an inferred link)."
        ),
        "another_gene_by_symbol": (
            "Exact matching by symbol puts two different genes in one row (joined to another gene); where two genes "
            "exchanged a name, the two are swapped."
        ),
        "merged": "Several features of one side reach one gene.",
        "tie": "The feature's identifier gives several genes the evidence cannot rank.",
        "unresolved": "The identifier is in the graph, but no link leads from it to a gene at the target release.",
        "not_found": "The string is no identifier of the graph at any release.",
    },
    "crosswalk": {
        "same": "The gene id is active at both releases.",
        "replaced": "One successor gene, not active at the earlier release.",
        "merged_into_present": "The successor gene was already active at the earlier release.",
        "split": "Several successor genes.",
        "restored_by_transcript": "The successor is reached by Ensembl's record of a transcript or translation.",
        "inferred": "The successor is reached by IDTrack's inferred link (identical place, or a bridge).",
        "retired": "No gene at the later release.",
        "tie": "Several successors the evidence cannot rank.",
    },
    "vocab": {
        "fed": "The feature feeds the vocabulary's token of its own identifier.",
        "fed_after_history": "The feature feeds a token only through identifier history.",
        "dropped": "The feature feeds no token.",
        "zero_filled": (
            "A token of the vocabulary that the data measure under an identifier exact matching does not reach: exact "
            "matching would fill it with zeros."
        ),
        "another_token": "Exact matching would feed the feature to another gene's token.",  # noqa: S105
        "tie": "The feature's identifier gives several genes the evidence cannot rank; how it feeds is the tie policy's.",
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
    "candidates": "The number of (gene, target) pairs the search reached.",
    "notes": "The codes of the notes (:py:data:`NOTE_CODES`), joined by ``;``.",
    "note": "The text of the first warning (or, without a warning, of the first fact).",
}


def check_strategy(strategy: Any) -> str:
    """Return a ``strategy`` argument, checked: one of :py:data:`STRATEGIES`.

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
        return {f.name: _plain(getattr(self, f.name)) for f in dataclasses.fields(self)}  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Any:
        """Read a result back from :py:meth:`to_dict`'s data.

        Args:
            data: The data.

        Returns:
            The result, equal to the one that wrote the data.
        """
        scope = _scope()
        hints = _hints(cls)
        # Every subclass is a dataclass, which the type of this mixin cannot say (as in `to_dict`).
        fields = dataclasses.fields(cls)  # type: ignore[arg-type]
        return cls(**{f.name: _read(hints[f.name], data[f.name], scope) for f in fields})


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

    The fields after :py:attr:`best` are the ranking record of the candidate: what the engine compared.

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
        display_name (bool): The identifier is the display name of an entry gene at the starting release
            (``gene.display_xref_id``: Ensembl's own name of the gene there, whatever database it came from). Among
            the genes that carry a name at one release such a gene ranks first, before :py:attr:`entry_support`
            (:py:mod:`idtrack.engine.ranking`; ``decided_by`` is ``"display_name"`` where it decided). It holds for the
            string as typed: where the string has letters of both cases, only a display name that its
            database spelt so; a string in one letter case carries no evidence of case and is read without it. Where
            the history merges several entry genes into :py:attr:`gene`, this and :py:attr:`display_rank` and
            :py:attr:`entry_support` are the best over all of them, whichever one :py:attr:`entry_gene` names (the
            path shown starts from one).
        display_rank (int): How the identifier is the display name of an entry gene, as the ranking compares it: 0 the
            display name (for a string in one letter case in an organism whose symbols are written in mixed case, the
            display name of a name authority, read without letter case); 1 for such a string, the display name of
            another source; 2 not its display name (:py:attr:`display_name` is ``False`` only then).
        entry_support (int): The number of databases that attach the identifier to an entry gene at the starting
            release (1 for an Ensembl id). For an identifier of digits only, databases of other numbers (an NCBI gene
            id and a Havana number spelt alike) are not counted against each other: their genes tie.
        own_version (bool): The gene is the queried gene id's own version at the target release (an id that exists
            at the target release is its own answer).
        final_confidence (int | None): 0: the target is attached to the gene at the target release; 1: attached to a
            transcript or translation that belonged to the gene at another release; ``None``: no gene has an id in
            the requested database and the gene itself is the target.
        bridges (int): The bridges through external ids (or shared transcripts) on the path; 0 is Ensembl's history
            alone.
        bridge_gap (int): The releases between leaving a gene and entering the next, summed over the bridges.
        score (float): The product of Ensembl's mapping scores along the history of the path (1.0 without a scored
            event).
        unscored_steps (int): The history steps of the path between two different ids that Ensembl gave no score
            (it writes 0 where it measured nothing); a path with such a step ranks below every path whose scores are
            measured, before :py:attr:`score` compares them.
        same_as_query (bool): The target is the identifier itself (or the gene id it was read as).
        external_steps (int): Cross-reference edges on the path.
        history_steps (int): History edges on the path.
        annotation (tuple[int, ...] | None): ``(-external ids, -transcripts, -translations)`` of the gene at the
            target release, where the engine compared it (between successors of one entry gene that are equal in
            everything else); ``None`` where it did not.
        path (tuple[int, ...]): With ``explain``: the indices of :py:attr:`ExplainedPath.steps` from the identifier
            to :py:attr:`gene`, in order; empty otherwise.
        final_path (tuple[int, ...]): With ``explain``: the indices of the steps from :py:attr:`gene` to
            :py:attr:`target` (empty when the gene is the target).
        route (str | None): What the candidate rests on, a key of :py:data:`ROUTES` (:py:func:`route_of` of
            :py:attr:`links`); ``None`` where the engine did not state it.
        links (tuple[str, ...]): The kinds of the links between two different gene ids on the candidate's path, in
            order (keys of :py:data:`LINK_KINDS`); empty for a gene reached without such a link, or where the
            engine did not state them (then :py:attr:`route` is ``None``).
        place_at_start (GenePlace | None): Where :py:attr:`entry_gene` lies at the release read; ``None`` where the
            graph holds no place or it was not asked.
        place_at_target (GenePlace | None): Where :py:attr:`gene` lies at the target release; ``None`` likewise.
    """

    gene: str
    target: str
    best: bool
    entry_gene: str
    entry_databases: tuple[str, ...]
    authority: bool
    display_name: bool
    display_rank: int
    entry_support: int
    own_version: bool
    final_confidence: int | None
    bridges: int
    bridge_gap: int
    score: float
    unscored_steps: int
    same_as_query: bool
    external_steps: int
    history_steps: int
    annotation: tuple[int, ...] | None
    path: tuple[int, ...] = ()
    final_path: tuple[int, ...] = ()
    route: str | None = None
    links: tuple[str, ...] = ()
    place_at_start: GenePlace | None = None
    place_at_target: GenePlace | None = None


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
class BridgeCheck(_Result):
    """A bridge the search considered from one gene to another, and the rule that took or refused it.

    The search considers bridges only where Ensembl's history leads to no gene at the target release, from every gene
    the history reached, and only those it can place in time (the far side holds at a release between the near side's
    and the target release); every such pair of genes is listed once.

    Attributes:
        source (str): The gene the walk would leave.
        target (str): The gene the walk would enter.
        places (str): Where the two genes lie relative to each other: a key of :py:data:`PLACE_RELATIONS` (the nodes
            of the path hold both places).
        taken (bool): The rules allow at least one of the ids in :py:attr:`through` as a bridge (whether a path then
            uses it depends on the releases and on the other candidates).
        through (tuple[tuple[str, str], ...]): Every id the two genes carried in common, as ``(node, rule)`` with a
            key of :py:data:`BRIDGE_RULES`; the node is an external id or a transcript.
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
            scored re-mapping of a gene to itself), ``bridge_near`` and ``bridge_far`` (the two sides of a bridge
            through an id two genes carry), ``final`` (from the gene to its id in the final database), and the kinds
            of Ensembl's record at another level and of an inferred link at the same place.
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
        splits (int): For a history step: the other ids that the event's earlier id passed to at
            :py:attr:`old_release` (a split), whatever the direction of the walk.
        merges (int): For a history step: the other ids that passed to the event's later id at
            :py:attr:`new_release` (a merge), whatever the direction of the walk.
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
        nodes (tuple[PathNode, ...]): The nodes of every step and of every bridge considered, ordered by first use.
        steps (tuple[PathStep, ...]): The steps of every candidate's path, each once, ordered by first use.
        bridges (tuple[BridgeCheck, ...]): Every bridge the search considered, taken or refused, with its rule (empty
            when Ensembl's history alone reached the target release); ordered by source and target.
        refused (tuple[PathStep, ...]): The history steps of Ensembl the search did not follow, in the direction of the
            walk, each with the rule that refused it as its :py:attr:`PathStep.reason` (a step between the
            mitochondrial genome and a nuclear sequence); ordered by source, target and key.
    """

    nodes: tuple[PathNode, ...]
    steps: tuple[PathStep, ...]
    bridges: tuple[BridgeCheck, ...] = ()
    refused: tuple[PathStep, ...] = ()


@dataclass(frozen=True)
class OtherReading(_Result):
    """Another graph node an identifier was read as, beside :py:attr:`ConversionResult.graph_id`.

    Attributes:
        graph_id (str): The node (as :py:attr:`ConversionResult.graph_id` names a node).
        match (str): How the identifier matched it (:py:data:`MATCH_STEPS`, :py:data:`MATCH_PREFIXES`).
        reason (str): Why it is reported: a key of :py:data:`READING_REASONS`.
        genes (tuple[str, ...]): The genes of the best answer that a conversion of this reading gives (the same
            target release and arguments), ascending; empty when it gives none.
        releases (tuple[int, ...]): For a reading of reason ``other_release``, the releases at which the string has
            this meaning, ascending; empty otherwise.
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
        candidates (tuple[Candidate, ...]): Every target reached, ranked, the best first and marked.
        status (str): What came back, a key of :py:data:`STATUSES`.
        route (str | None): What the best answer rests on, a key of :py:data:`ROUTES` (the weakest link on its path);
            ``None`` without an answer, or where the conversion did not state it.
        change (str | None): What became of the identifier between :py:attr:`read_at` and :py:attr:`to_release`, a
            key of :py:data:`CHANGES`; ``None`` where the conversion did not state it.
        notes (tuple[Note, ...]): What a reader should weigh, in words: first the notes of
            :py:data:`STATUS_NOTE_CODES` that apply, in that order (why the result has no target in the database
            asked; that the identifier was read at another release than the one given; that a version written was not
            judged), then the others. Empty for a result with targets read as asked and nothing to weigh.
        tie (bool): The best answer is shared by several genes or targets equal in all evidence.
        decided_by (str | None): The criterion (:py:data:`CRITERIA`) that put the best answer before the runner-up;
            ``None`` without a runner-up.
        alternative_locus_genes (tuple[str, ...]): Copies on alternative loci and patches, LRG records, and the Y
            copies of pseudoautosomal genes (beside their gene on X), that the identifier also leads to beside genes
            of the reference sequence; not candidates.
        no_target (bool): Genes were reached, but none has an id in the requested database; the candidates are the
            genes (their :py:attr:`Candidate.target` is the gene itself; :py:attr:`target` is ``None``).
        no_target_genes (tuple[str, ...]): Genes reached without an id in the requested database while others have
            one; not candidates.
        other_readings (tuple[OtherReading, ...]): The other nodes the identifier was read as: those a rule of name
            resolution put after :py:attr:`graph_id`, with what they would answer, those read by the same step,
            whose candidates are part of a tie, and those the string has at other releases only, with those releases
            (:py:meth:`idtrack.graph.TheGraph.readings`).
        error (ErrorInfo | None): In a batch, the error that stopped this identifier's conversion.
        path (ExplainedPath | None): With ``explain``: the paths of the candidates (no step when there is no
            candidate) and the bridges the search considered; ``None`` without ``explain``.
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
    alternative_locus_genes: tuple[str, ...]
    no_target: bool
    no_target_genes: tuple[str, ...]
    other_readings: tuple[OtherReading, ...] = ()
    error: ErrorInfo | None = None
    path: ExplainedPath | None = None

    def view(self, strategy: str = "best") -> tuple[Candidate, ...]:
        """Return the candidates of a strategy: ``best`` (the best answer) or ``all`` (every candidate, ranked).

        Args:
            strategy: ``"best"`` or ``"all"``.

        Returns:
            tuple[Candidate, ...]: The candidates, in rank order.

        Raises:
            idtrack.errors.InvalidArgumentError: For another strategy.
        """
        if check_strategy(strategy) == "best":
            return tuple(c for c in self.candidates if c.best)
        return self.candidates

    def targets(self, strategy: str = "best") -> tuple[str, ...]:
        """Return the target ids of a strategy, each once, in rank order (for ``no_target``: the genes standing in).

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
        """The genes of the best answer, each once, in rank order (empty without an answer)."""
        return tuple(dict.fromkeys(c.gene for c in self.best))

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

    def note_codes(self) -> tuple[str, ...]:
        """Return the codes of :py:attr:`notes`, in order.

        Returns:
            tuple[str, ...]: The codes.
        """
        return tuple(note.code for note in self.notes)


@dataclass(frozen=True)
class ConversionTable(_Result, Sequence):
    """The results of a batch (:py:meth:`idtrack.API.convert_many`): a sequence of :py:class:`ConversionResult`.

    It is a sequence of its results (``len``, indexing, iteration, ``in``); a slice is a table with the same
    provenance. Two tables are equal when their results are (the provenance, which holds the time of the call, is not
    compared).

    Attributes:
        results (tuple[ConversionResult, ...]): One result per item of the batch, in its order.
        provenance (Provenance | None): The call: the package's version, the graph and the options; ``None`` for a
            table made of results alone.
    """

    results: tuple[ConversionResult, ...]
    provenance: Provenance | None = field(default=None, compare=False)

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
            return ConversionTable(self.results[index], self.provenance)
        return self.results[index]

    def __iter__(self) -> Iterator[ConversionResult]:
        """Iterate over the results, in order."""
        return iter(self.results)

    def summary(self) -> dict[str, Any]:
        """Count the results by the vocabulary of every output: per status, route, change and note code.

        Returns:
            dict[str, Any]: ``results`` (their number); ``status``, ``route`` and ``change`` (each key of
            :py:data:`STATUSES`, :py:data:`ROUTES`, :py:data:`CHANGES` in its order, with ``0`` where none, and for
            route and change ``none``: the results without one); ``notes`` (each code of :py:data:`NOTE_CODES` that a
            result carries, with the number of results that carry it, in the order of :py:data:`NOTE_CODES`). JSON
            data.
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
    """Where a list of identifiers comes from (:py:meth:`idtrack.API.source_inference`).

    An origin is ``[database, assembly, release]``, ``release``, ``assembly`` or ``[assembly, release]`` by the mode.

    Attributes:
        mode (str): The granularity of an origin.
        band (tuple[Any, ...]): The origins the list cannot tell apart from the best one, best first.
        margin (int | None): The best origin's count minus the count of the best origin outside the band; ``None``
            when every origin is in the band.
        counts (tuple[tuple[Any, int], ...]): Every origin with the number of distinct identifiers found there, by
            descending count, then origin.
        identifiers (int): The distinct identifiers that count at one origin at least.
        not_found (int): The distinct strings that count at no origin: refused as identifiers (missing values), not in
            the graph, or read only as a synonym.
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
            is found at any release.
        assembly (str | None): The name of the assembly that serves the range; ``None`` when the range spans two
            assemblies or there is no range.
        datable (bool): The range is narrow enough to read the list at it: it spans one assembly and few enough years
            (else :py:attr:`sentence` says the list is too short to date).
        years (tuple[int, int] | None): The years Ensembl published the range's first and last releases; ``None``
            without a range (or where the table of release dates states none).
        rests_on (str): Which kinds of identifier the dating rests on: ``"gene ids"``, ``"symbols"`` or
            ``"gene ids and symbols"``.
        found (int): The distinct identifiers found at the range.
        distinct (int): The distinct identifiers of the list.
        margin (int | None): The count at the range minus the count of the best release outside it; ``None`` when
            every release of the graph is in the range.
        next_best (int | None): The best release outside the range; ``None`` likewise.
        by_kind (dict[str, SourceInference]): The dating of each kind of identifier apart (``"gene ids"``,
            ``"symbols"``), with its counts per release.
        changes_if_read_today (int | None): The identifiers whose best answer read at the range differs from the
            answer read without a release; ``None`` where it was not counted.
        differ_within_range (int | None): The identifiers whose answers differ between releases of the range (each a
            tie with the note ``answers_differ_in_range`` when the list is read at the range); ``None`` where it was
            not counted.
        sentence (str): The dating in one sentence for a reader (for example "written at Ensembl 74 or 75 (December
            2013 or February 2014), GRCh37", or "too short to date: ..." with the releases the list fits alike).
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
        active (tuple[tuple[int, int], ...]): The inclusive release ranges in which the version exists.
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

    Attributes:
        gene (str): The gene id without version.
        organism (str): The graph's organism.
        versions (tuple[GeneVersion, ...]): Every version the graph holds, ascending.
        names (tuple[NameMatch, ...]): Every name external databases attach to any of its versions, per database and
            releases.
        before (tuple[PathStep, ...]): Every link that enters one of its versions from another gene id (its
            predecessors), in the order of releases.
        after (tuple[PathStep, ...]): Every link that leaves one of its versions to another gene id (its successors),
            in the order of releases.
    """

    gene: str
    organism: str
    versions: tuple[GeneVersion, ...]
    names: tuple[NameMatch, ...]
    before: tuple[PathStep, ...]
    after: tuple[PathStep, ...]


# The results below hold pandas and NumPy objects: frozen, compared by identity, not written by `to_dict`.


@dataclass(frozen=True, eq=False)
class JoinReport:
    """Two gene lists joined: one row per feature of either side, the counts per class, the most counted of each.

    Attributes:
        table (pandas.DataFrame): One row per feature of either side: ``side``, ``feature``, ``symbol``, the
            :py:data:`STANDARD_COLUMNS`, ``partner`` (the other side's features on the same gene), ``counts``,
            ``by_id`` and ``by_symbol`` (what exact matching does) and ``class`` (a key of
            ``REPORT_CLASSES["join"]``).
        summary (dict[str, Any]): Counts per class and per route, for each side, by features and by counts (JSON
            data); with every method of :py:data:`JOIN_METHODS` compared.
        top (dict[str, pandas.DataFrame]): Per class, its most counted features with their path in one line each.
        provenance (Provenance): The call.
    """

    table: pd.DataFrame
    summary: dict[str, Any]
    top: dict[str, pd.DataFrame]
    provenance: Provenance


@dataclass(frozen=True, eq=False)
class Crosswalk:
    """Every gene id of one release with what became of it at another: a whole-release table.

    Attributes:
        table (pandas.DataFrame): One row per gene id of the earlier release (those not active at the later one,
            unless every id was asked): its version, symbol, the releases, its class (a key of
            ``REPORT_CLASSES["crosswalk"]``), the new ids and symbols, the route, the links, Ensembl's score along the
            path, the places and the path in one line.
        provenance (Provenance): The call.
    """

    table: pd.DataFrame
    provenance: Provenance


@dataclass(frozen=True, eq=False)
class VocabularyMap:
    """A dataset's features mapped onto a model's vocabulary: which feature feeds which token.

    Attributes:
        index (numpy.ndarray): For each feature, the position of the token it feeds, or ``-1``.
        plan (pandas.DataFrame): Per token, the features summed into it.
        measured (numpy.ndarray): For each token, whether it received a measured feature (bool).
        table (pandas.DataFrame): Per feature, the :py:data:`STANDARD_COLUMNS`, its ``token``, its ``class`` (a key of
            ``REPORT_CLASSES["vocab"]``) and what exact matching would have done.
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


@dataclass(frozen=True, eq=False)
class VocabularyCard:
    """What a model's vocabulary is: its digest, its dating, what became of its tokens, tokens of one gene.

    Attributes:
        sha256 (str): The sha256 of the token list as given (one token per line, in order, UTF-8).
        size (int): The number of tokens.
        dated (ListDate): The vocabulary dated as a gene list.
        fates (dict[str, int]): The tokens per key of :py:data:`CHANGES` at the graph's snapshot release.
        two_tokens (pandas.DataFrame): Tokens that reach one gene, by cause (an assembly, a patch copy, a name and
            an id).
        provenance (Provenance): The call.
    """

    sha256: str
    size: int
    dated: ListDate
    fates: dict[str, int]
    two_tokens: pd.DataFrame
    provenance: Provenance


__all__ = [
    "BRIDGE_RULES",
    "BRIDGE_RULES_TAKEN",
    "CHANGES",
    "CRITERIA",
    "JOIN_METHODS",
    "LINK_KINDS",
    "LIST_KINDS",
    "MATCH_PREFIXES",
    "MATCH_STEPS",
    "NOTE_CODES",
    "NOTE_TONES",
    "PLACE_RELATIONS",
    "READING_REASONS",
    "REPORT_CLASSES",
    "ROUTES",
    "STANDARD_COLUMNS",
    "STATUSES",
    "STATUS_NOTE_CODES",
    "STEP_KINDS",
    "STEP_REASONS",
    "STRATEGIES",
    "TIE_POLICIES",
    "AssemblyDescription",
    "BridgeCheck",
    "Candidate",
    "ConversionResult",
    "ConversionTable",
    "Crosswalk",
    "ErrorInfo",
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
    "SourceInference",
    "VocabularyCard",
    "VocabularyMap",
    "check_strategy",
    "route_of",
]
