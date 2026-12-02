"""The rules that decide an answer from the statements about one gene read: rules G, A, B, C, D, F and J of the engine.

A pure function of the rows of evidence of each statement (:py:mod:`idtrack.engine.record`,
:py:mod:`idtrack.engine.content`, :py:mod:`idtrack.engine.place`), the two releases and the choices of
:py:mod:`idtrack.engine.defaults`; it reads no graph. What a kind of statement names is computed by one function,
:py:func:`named`, which the decision, the agreement (:py:mod:`idtrack.engine.evidence`), the notes
(:py:mod:`idtrack.notes`) and the check of a result all call.

- **G, the release read.** Asked for the release it is read at, a gene id is its own answer.
- **A, first to speak.** The answer comes from the first kind of statement that names a gene, in the order record,
  content, place (identical only, where the places are compared). The record names the gene read's own id where it is
  listed at the target release, else every gene its events reach; the content the genes that hold the most of the
  gene read's transcripts; the records of other databases (``record_key``) name no gene.
- **B, a tie of the record's genes.** Where that kind names several genes, the answer is a tie of them. Each carries,
  as rows of evidence that do not decide, whether it lies at the gene read's nearest place and how many of the gene
  read's transcripts it holds; Ensembl's score orders the listing and chooses nothing.
- **C, dissent.** A kind below the one that spoke first that names only other genes changes nothing: the answer is
  ``contested`` (:py:func:`idtrack.engine.evidence.agreement`) and the note ``contested`` names the kind and its genes.
- **D, the first exception and two notes.** The id read is listed at the target, a release was given, and one other
  gene holds strictly more of its transcripts of the release read (:py:func:`first_exception`): in the relations of
  :py:data:`idtrack.engine.defaults.FIRST_EXCEPTION_RELATIONS` the answer is a tie of the id and that gene, the id
  first, elsewhere the id stands; the note ``id_kept_content_moved`` says so in every relation. Where the record's one
  gene is another id, it stands, and in those relations the note ``record_contradicted`` says what the content names.
  Another gene at the gene read's identical place is listed beside the record's gene (``gene_at_old_place``).
- **F, parts.** A gene that only overlaps or contains the place is never the answer by that fact (its rows never vote).
- **J, silence.** Where no kind names a gene, there is no decision; the last kind, a shared identifier, is asked by the
  caller.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass

from idtrack import ids
from idtrack.engine import defaults
from idtrack.results import EVIDENCE_KINDS, EvidenceRow

#: The kinds of statement rule A reads, in its order.
ORDER: tuple[str, ...] = ("record", "content", "place")


def named(rows: Iterable[EvidenceRow], assembly_relation: str | None) -> dict[str, tuple[str, ...]]:
    """Return, per kind of statement, the genes it names, from its rows of evidence alone.

    The record names the gene read's own id where a voting ``same_id`` row holds it, else every gene of its voting rows;
    the content the genes of the most transcripts among its voting rows (one transcript, one vote); the place the genes
    of its voting rows of identical place, where :py:data:`idtrack.engine.defaults.IDENTICAL_PLACE_DECIDES` holds and
    the relation of the assemblies is one of :py:data:`idtrack.engine.defaults.PLACE_RELATIONS`; a shared identifier
    the genes of its rows. The records of other databases (``record_key``) name no gene. The one reading of the rows
    that the decision, the agreement, the notes and the check of a result share.

    Args:
        rows: The rows of evidence about one or more genes read.
        assembly_relation: How the assemblies of the release read and the target relate.

    Returns:
        dict[str, tuple[str, ...]]: Kind of statement to the genes it names, ascending; absent where it is silent.
    """
    votes: dict[str, dict[str, int]] = {}
    same_id: set[str] = set()
    for row in rows:
        statement = EVIDENCE_KINDS[row.kind].statement
        if not row.votes or row.kind in ("record_key", "nearest_place"):
            continue  # the records of other databases name no gene; the nearest place selects among genes named
        if statement == "place" and not (
            defaults.IDENTICAL_PLACE_DECIDES and assembly_relation in defaults.PLACE_RELATIONS
        ):
            continue
        if row.kind == "same_id":
            same_id.add(row.gene)
        held = votes.setdefault(statement, {})
        held[row.gene] = held.get(row.gene, 0) + (max(1, len(row.objects)) if statement == "content" else 1)
    found: dict[str, tuple[str, ...]] = {}
    for statement, held in votes.items():
        if statement == "record" and same_id:
            found[statement] = tuple(sorted(same_id))
        elif statement == "content":
            most = max(held.values())
            found[statement] = tuple(sorted(gene for gene, n in held.items() if n == most))
        else:
            found[statement] = tuple(sorted(held))
    return found


def first_exception(
    rows: Iterable[EvidenceRow], gene_read: str, release_given: bool, assembly_relation: str | None
) -> tuple[str, str, str] | None:
    """The first exception and its kin, from the rows about one gene read: the record names one gene, another holds more.

    With a release given, where the record names one gene and one other gene holds strictly more of the transcripts the
    gene read had at the release read: ``("id_kept_content_moved", kept, moved)`` where the record's gene is the id read
    itself (in every relation), ``("record_contradicted", kept, moved)`` where it is another id, in the relations of
    :py:data:`idtrack.engine.defaults.FIRST_EXCEPTION_RELATIONS`. The decision and the notes call it alike.

    Args:
        rows: The rows of evidence about the gene read.
        gene_read: The gene read.
        release_given: The release read was given (by the caller, or by the dating of a list) and the identifier
            read there (rule I), not chosen by the engine.
        assembly_relation: How the assemblies of the release read and the target relate.

    Returns:
        tuple | None: ``(note code, the record's gene, the gene that holds more)``; ``None`` where neither holds.
    """
    rows = list(rows)
    said = named(rows, assembly_relation)
    record = said.get("record", ())
    if not release_given or len(record) != 1:
        return None
    (kept,) = record
    votes: dict[str, int] = {}
    for row in rows:
        if row.votes and EVIDENCE_KINDS[row.kind].statement == "content":
            votes[row.gene] = votes.get(row.gene, 0) + max(1, len(row.objects))
    held = votes.get(kept, 0)
    others = [gene for gene in said.get("content", ()) if gene != kept and votes[gene] > held]
    if len(others) != 1:
        return None
    (moved,) = others
    if ids.split(kept)[0] == ids.split(gene_read)[0]:
        return ("id_kept_content_moved", kept, moved)
    if assembly_relation in defaults.FIRST_EXCEPTION_RELATIONS:
        return ("record_contradicted", kept, moved)
    return None


@dataclass(frozen=True)
class Statements:
    """Every statement about one gene read, at a target release, as rows of evidence.

    Attributes:
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        assembly_relation: How the assemblies of the release read and the target relate, a key of
            :py:data:`idtrack.results.ASSEMBLY_RELATIONS` (``None`` where a graph names no assembly of a release).
        release_given: The release read was given (by the caller, or by the dating of a list) and the identifier
            read there (rule I), not chosen by the engine.
        record: The record's rows (``same_id``, ``gene_record``).
        preferred: The record's genes reached through the highest-scored branch of every fork on their way.
        content: The content's rows.
        content_votes: Per gene, the transcripts of the gene read that vote for it.
        place: The rows of identical place (``same_coordinates``).
        nearest: The rows of nearest place (``nearest_place``) of the genes any kind names.
        keys: The rows of the records of other databases (``record_key``), on the genes another kind names.
        transcripts: The number of transcripts the gene read holds at the release read.
        parts: The rows of the genes that only overlap or contain the gene read's place (``part``, rule F): candidates
            that never vote.
    """

    gene: str
    read_release: int
    target: int
    assembly_relation: str | None
    release_given: bool
    record: tuple[EvidenceRow, ...]
    preferred: frozenset[str]
    content: tuple[EvidenceRow, ...]
    content_votes: dict[str, int]
    place: tuple[EvidenceRow, ...]
    nearest: tuple[EvidenceRow, ...]
    keys: tuple[EvidenceRow, ...]
    transcripts: int = 0
    parts: tuple[EvidenceRow, ...] = ()

    def without(self, genes: set[str]) -> Statements:
        """The same statements without the rows and votes of some genes (copies set apart)."""
        return dataclasses.replace(
            self,
            record=tuple(r for r in self.record if r.gene not in genes),
            preferred=frozenset(self.preferred - genes),
            content=tuple(r for r in self.content if r.gene not in genes),
            content_votes={g: n for g, n in self.content_votes.items() if g not in genes},
            place=tuple(r for r in self.place if r.gene not in genes),
            nearest=tuple(r for r in self.nearest if r.gene not in genes),
            keys=tuple(r for r in self.keys if r.gene not in genes),
            parts=tuple(r for r in self.parts if r.gene not in genes),
        )

    @property
    def rows(self) -> tuple[EvidenceRow, ...]:
        """Every row about the gene read."""
        return (*self.record, *self.content, *self.place, *self.nearest, *self.parts, *self.keys)


@dataclass(frozen=True)
class Decision:
    """The answer the statements about one gene read give.

    Attributes:
        genes: The genes of the answer, ascending (several: a tie).
        decided_by: A key of :py:data:`idtrack.results.DECIDED_BY`.
        first: The kind of statement that spoke first (rule A).
        listed: Genes at the gene read's identical place listed beside the record's gene (rule D), ascending.
        ahead: Genes of a tie listed before the others: the id read where the first exception makes a tie.
    """

    genes: tuple[str, ...]
    decided_by: str
    first: str
    listed: tuple[str, ...] = ()
    ahead: tuple[str, ...] = ()


def decide(statements: Statements) -> Decision | None:
    """Decide the answer of one gene read from its statements; ``None`` where every kind is silent.

    Args:
        statements: The statements.

    Returns:
        Decision | None: The decision.
    """
    rows = statements.rows
    if statements.read_release == statements.target:
        own = tuple(sorted({row.gene for row in statements.record if row.kind == "same_id" and row.votes}))
        if own:
            return Decision(own, "same_release", "record")
    said = named(rows, statements.assembly_relation)
    first = next((statement for statement in ORDER if said.get(statement)), None)
    if first is None:
        return None
    genes = said[first]
    if len(genes) > 1:
        return Decision(genes, "tie", first)  # rule B: nothing separates the genes a kind names
    if first != "record":
        return Decision(genes, first, first)
    listed = tuple(gene for gene in said.get("place", ()) if gene not in genes)
    found = first_exception(rows, statements.gene, statements.release_given, statements.assembly_relation)
    if (
        found is not None
        and found[0] == "id_kept_content_moved"
        and statements.assembly_relation in defaults.FIRST_EXCEPTION_RELATIONS
    ):
        _, kept, moved = found
        return Decision(tuple(sorted((kept, moved))), "tie", first, listed, (kept,))
    return Decision(genes, "record", first, listed)


__all__ = ["ORDER", "Decision", "Statements", "decide", "first_exception", "named"]
