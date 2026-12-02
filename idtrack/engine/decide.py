"""The rules that decide an answer from the statements about one gene read: rules A to F and J of the engine.

A pure function of the rows of evidence of each statement (:py:mod:`idtrack.engine.record`,
:py:mod:`idtrack.engine.content`, :py:mod:`idtrack.engine.place`, :py:mod:`idtrack.engine.keys`), the two releases and
the choices of :py:mod:`idtrack.engine.defaults`; it reads no graph.

- **A, first to speak.** The answer comes from the first kind of statement that names a gene, in the order record,
  content, place (identical only), and the keys only where :py:data:`idtrack.engine.defaults.KEYS_ARE_A_KIND` says
  so (not in this version: the keys are rows of evidence that name no gene). The record names the gene read's own id
  where it is listed at the target release, else every gene its events reach.
- **B, a tie of the record's genes.** Where that kind names several genes, the answer is a tie of them. Each carries,
  as rows of evidence that do not decide, whether it lies at the gene read's nearest place and how many of the gene
  read's transcripts it holds; Ensembl's score orders the listing and chooses nothing. The nearest place, the content
  and the keys separate only where :py:data:`idtrack.engine.defaults.NEAREST_PLACE_SEPARATES`,
  :py:data:`idtrack.engine.defaults.CONTENT_SEPARATES` and :py:data:`idtrack.engine.defaults.KEYS_SEPARATE` say so
  (none of them in this version).
- **C, dissent.** A kind below the deciding one that names only other genes changes nothing: the answer is
  ``contested`` and the note names the kind and its genes.
- **D, three stated exceptions**, each in force only where its constant of :py:mod:`idtrack.engine.defaults` says so,
  and each always visible. The first: the id read is listed at the target, a release was given, and one other gene
  holds strictly more of its transcripts of the release read: within one assembly a tie of the id and that gene, the
  id first (:py:data:`idtrack.engine.defaults.FIRST_EXCEPTION`), elsewhere the id stands; the note
  ``id_kept_content_moved`` always. Where the record's one gene is another id, it stands
  (:py:data:`idtrack.engine.defaults.CONTENT_AGAINST_RETIRED_RECORD`), and the note ``record_contradicted`` says what
  the content names (within one assembly, a release given). The second: the content
  and a second origin against the record. Another gene at the old identical place is listed beside the record's gene
  (``gene_at_old_place``), and the third exception: that gene, named by the keys too, the content silent, against the
  record.
- **E, the score.** Ensembl's score orders the listing inside a tie and chooses nothing
  (:py:data:`idtrack.engine.defaults.FORK_SCORE_CHOOSES`).
- **F, parts.** A gene that only overlaps or contains the place is never the answer by that fact (its rows never vote).
- **J, silence.** Where no kind names a gene, there is no decision; the last kind, a shared identifier, is asked by the
  caller.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from idtrack import ids
from idtrack.engine import defaults
from idtrack.results import PLACE_CLASSES, EvidenceRow

#: The kinds of statement rule A reads, in its order.
ORDER: tuple[str, ...] = ("record", "content", "place", "keys")


@dataclass(frozen=True)
class Statements:
    """Every statement about one gene read, at a target release, as rows of evidence.

    Attributes:
        gene: The gene read.
        read_release: The release read.
        target: The target release.
        assembly_relation: How the assemblies of the release read and the target relate, a key of
            :py:data:`idtrack.results.ASSEMBLY_RELATIONS` (``None`` where a graph names no assembly of a release).
        release_given: The release read was given or dated (rule I), not chosen by the engine.
        record: The record's rows (``same_id``, ``gene_record``).
        preferred: The record's genes reached through the highest-scored branch of every fork on their way.
        content: The content's rows.
        content_votes: Per gene, the transcripts of the gene read that vote for it.
        place: The rows of identical place (``same_coordinates``).
        nearest: The rows of nearest place (``nearest_place``) of the genes any kind names.
        keys: The keys' rows (``record_key``).
        key_votes: Per gene, the keys that name it.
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
    key_votes: dict[str, int]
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
            key_votes={g: n for g, n in self.key_votes.items() if g not in genes},
            parts=tuple(r for r in self.parts if r.gene not in genes),
        )

    def named(self, statement: str) -> tuple[str, ...]:
        """The genes a kind of statement names, ascending (the content and the keys: those of the most votes)."""
        if statement == "record":
            # the gene read's own id, where it is listed at the target release, is the record's answer; the branches
            # that left it are candidates of the record, and only the content standing against it (rule D) departs
            own = {row.gene for row in self.record if row.kind == "same_id" and row.votes}
            return tuple(sorted(own or {row.gene for row in self.record if row.votes}))
        if statement == "content":
            return _most(self.content_votes)
        if statement == "place":
            if not defaults.IDENTICAL_PLACE_DECIDES or not self.places_compared:
                return ()
            return tuple(sorted({row.gene for row in self.place if row.votes}))
        if not defaults.KEYS_ARE_A_KIND:
            return ()
        return _most(self.key_votes)

    @property
    def places_compared(self) -> bool:
        """The places of the two releases can be compared (:py:data:`idtrack.engine.defaults.PLACE_RELATIONS`)."""
        return self.assembly_relation in defaults.PLACE_RELATIONS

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
        rules: ``(note code, genes)`` of the rules B, C and D that applied, in order.
        listed: Genes listed beside the answer by a rule (D3), ascending.
        ahead: Genes of a tie listed before the others: the nearest place's gene where the content selects another;
            the id read where the first exception makes a tie.
    """

    genes: tuple[str, ...]
    decided_by: str
    first: str
    rules: tuple[tuple[str, tuple[str, ...]], ...]
    listed: tuple[str, ...] = ()
    ahead: tuple[str, ...] = ()


def _most(votes: dict[str, int], among: set[str] | None = None) -> tuple[str, ...]:
    """The genes of the most votes (above none), ascending, among some genes or all."""
    held = {gene: n for gene, n in votes.items() if n > 0 and (among is None or gene in among)}
    if not held:
        return ()
    most = max(held.values())
    return tuple(sorted(gene for gene, n in held.items() if n == most))


def _nearest(statements: Statements, among: set[str]) -> tuple[str, ...]:
    """The genes among some of the nearest class of place to the gene read, ascending."""
    classes = list(PLACE_CLASSES)
    found = {row.gene: classes.index(str(row.place)) for row in statements.nearest if row.gene in among and row.place}
    if not found:
        return ()
    nearest = min(found.values())
    return tuple(sorted(gene for gene, rank in found.items() if rank == nearest))


def decide(statements: Statements) -> Decision | None:
    """Decide the answer of one gene read from its statements (rules A to F); ``None`` where every kind is silent.

    Args:
        statements: The statements.

    Returns:
        Decision | None: The decision.
    """
    if statements.read_release == statements.target:
        own = tuple(sorted({row.gene for row in statements.record if row.kind == "same_id" and row.votes}))
        if own:
            return Decision(own, "same_release", "record", ())
    named = {statement: statements.named(statement) for statement in ORDER}
    first = next((statement for statement in ORDER if named[statement]), None)
    if first is None:
        return None
    notes: list[tuple[str, tuple[str, ...]]] = []
    genes, decided_by = named[first], first
    below = ORDER[ORDER.index(first) + 1 :]
    ahead: tuple[str, ...] = ()
    if len(genes) > 1:
        genes, decided_by, ahead = _separate(statements, set(genes), below)
        if decided_by != "tie":
            notes.append(("fork_separated", genes))
    elif first == "record":
        genes, decided_by, ahead = _against_record(statements, genes, named, notes)
    listed, third = _d3(statements, named, genes, notes) if first == "record" else ((), ())
    if defaults.D3_ANSWERS and third:
        genes, decided_by, ahead = third, "place", ()
        listed = tuple(gene for gene in listed if gene not in third)
    for statement in ORDER[ORDER.index(decided_by) + 1 :] if decided_by in ORDER else below:
        if named[statement] and not set(named[statement]) & set(genes):
            notes.append(("contested", named[statement]))
            break  # one note names the first kind that dissents; the rows hold every one
    return Decision(tuple(sorted(genes)), decided_by if len(genes) == 1 else "tie", first, tuple(notes), listed, ahead)


def _separate(
    statements: Statements, among: set[str], below: tuple[str, ...]
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """Rule B: several genes a kind named are a tie; a kind below separates them only where its constant says so.

    The nearest place (:py:data:`idtrack.engine.defaults.NEAREST_PLACE_SEPARATES`, where the places can be compared),
    the content (:py:data:`idtrack.engine.defaults.CONTENT_SEPARATES`), where both separate and differ a tie of the two
    with the place's gene first, then the keys (:py:data:`idtrack.engine.defaults.KEYS_SEPARATE`). Returns the genes,
    the kind that decided (``"tie"`` where none did) and the genes listed first in a tie.
    """
    by_content = _most(statements.content_votes, among) if "content" in below else ()
    by_place = (
        _nearest(statements, among)
        if defaults.NEAREST_PLACE_SEPARATES and statements.places_compared and ("place" in below or "content" in below)
        else ()
    )
    one_content = by_content if len(by_content) == 1 and defaults.CONTENT_SEPARATES else ()
    one_place = by_place if len(by_place) == 1 else ()
    if one_content and one_place and one_content != one_place:
        if defaults.WHERE_CONTENT_AND_PLACE_DIFFER == "content":
            return one_content, "content", ()
        if defaults.WHERE_CONTENT_AND_PLACE_DIFFER == "place":
            return one_place, "place", ()
        return tuple(sorted({*one_content, *one_place})), "tie", one_place
    if one_place:
        return one_place, "place", ()
    if one_content:
        return one_content, "content", ()
    by_keys = _most(statements.key_votes, among) if defaults.KEYS_SEPARATE else ()
    if len(by_keys) == 1:
        return by_keys, "keys", ()
    if defaults.FORK_SCORE_CHOOSES:
        chosen = statements.preferred & among
        if len(chosen) == 1:
            return tuple(chosen), "record", ()
    return tuple(sorted(among)), "tie", ()


def _against_record(
    statements: Statements,
    genes: tuple[str, ...],
    named: dict[str, tuple[str, ...]],
    notes: list[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, ...], str, tuple[str, ...]]:
    """The exceptions to the record's one gene: where the content (and a second origin) stand against it.

    The first exception: the gene read's own id is listed at the target, a release was given, and one other gene holds
    strictly more of its transcripts of the release read; in the relations of
    :py:data:`idtrack.engine.defaults.FIRST_EXCEPTION_RELATIONS` the answer is what
    :py:data:`idtrack.engine.defaults.FIRST_EXCEPTION` says (a tie of the id and that gene, the id first), elsewhere the
    id stands; the note says so always. Where the record's one gene is another id, it stands and the note
    ``record_contradicted`` says so (within one assembly, a release given). The second exception: the content and a
    second origin against the record (:py:data:`idtrack.engine.defaults.D2_ANSWERS`).
    """
    (kept,) = genes
    votes = statements.content_votes
    held = votes.get(kept, 0)
    others = [gene for gene in _most(votes) if gene != kept and votes[gene] > held]
    own = ids.split(kept)[0] == ids.split(statements.gene)[0]
    if others and statements.release_given and len(others) == 1:
        (moved,) = others
        if own:
            notes.append(("id_kept_content_moved", (moved, kept)))
            if statements.assembly_relation in defaults.FIRST_EXCEPTION_RELATIONS:
                if defaults.FIRST_EXCEPTION == "tie":
                    return (kept, moved), "tie", (kept,)
                if defaults.FIRST_EXCEPTION == "content":
                    return (moved,), "content", ()
        else:
            if statements.assembly_relation == "same":
                notes.append(("record_contradicted", (moved, kept)))
            if defaults.CONTENT_AGAINST_RETIRED_RECORD == "tie":
                return (kept, moved), "tie", (kept,)
            if defaults.CONTENT_AGAINST_RETIRED_RECORD == "content":
                return (moved,), "content", ()
    content = named["content"]
    if len(content) == 1 and content[0] != kept:
        second = next((s for s in ("place", "keys") if content[0] in named[s]), None)
        if second is not None:
            if not any(code == "record_contradicted" for code, _ in notes):
                notes.append(("record_contradicted", (content[0], kept)))
            if defaults.D2_ANSWERS:
                return content, second, ()
    return genes, "record", ()


def _d3(
    statements: Statements,
    named: dict[str, tuple[str, ...]],
    genes: tuple[str, ...],
    notes: list[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The genes at the gene read's identical place that the record does not name, and the third exception's.

    The record's gene stands and carries what the place says: another gene at the old identical place is listed beside
    the answer (``gene_at_old_place``; the place, an origin against, makes the answer ``contested``). The third
    exception's genes are those of them the keys name too, the content silent.
    """
    at_old = set(named["place"]) - set(genes)
    if not at_old:
        return (), ()
    notes.append(("gene_at_old_place", tuple(sorted(at_old))))
    third = () if named["content"] else tuple(sorted(at_old & set(named["keys"])))
    return tuple(sorted(at_old)), third


__all__ = ["ORDER", "Decision", "Statements", "decide"]
