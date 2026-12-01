"""The rules that decide an answer from the statements about one gene read: rules A to F and J of the engine.

A pure function of the rows of evidence of each statement (:py:mod:`idtrack.engine.record`,
:py:mod:`idtrack.engine.content`, :py:mod:`idtrack.engine.place`, :py:mod:`idtrack.engine.keys`), the two releases and
the choices of :py:mod:`idtrack.engine.defaults`; it reads no graph.

- **A, first to speak.** The answer comes from the first kind of statement that names a gene, in the order record,
  content, place (identical only), keys. The record names the gene read's own id where it is listed at the target
  release, else every gene its events reach.
- **B, separation.** Where that kind names several genes, the kinds below it separate them, in order: the content (the
  genes among them that hold the most of the gene read's transcripts), the nearest place (the genes among them of the
  nearest class of :py:data:`idtrack.results.PLACE_CLASSES`), the keys (the genes among them the most keys name); the
  first that names exactly one of them decides. Where the content names one and the nearest place another, the two are
  a tie (:py:data:`idtrack.engine.defaults.WHERE_CONTENT_AND_PLACE_DIFFER`). Where none separates, the answer is a
  tie of
  those genes.
- **C, dissent.** A kind below the deciding one that names only other genes changes nothing: the answer is
  ``contested`` and the note names the kind and its genes.
- **D, three stated exceptions**, each in force only where its constant of :py:mod:`idtrack.engine.defaults` says so,
  and each always visible: D1 (content against the record within one assembly, a release given: the note
  ``id_kept_content_moved`` or ``record_contradicted`` always), D2 (content and a second origin against the record), D3
  (place and keys together against the record, content silent: listed with ``gene_at_old_place``).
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
        same_assembly: One assembly serves both releases.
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
    same_assembly: bool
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
            if not defaults.IDENTICAL_PLACE_DECIDES:
                return ()
            return tuple(sorted({row.gene for row in self.place if row.votes}))
        return _most(self.key_votes)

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
    """

    genes: tuple[str, ...]
    decided_by: str
    first: str
    rules: tuple[tuple[str, tuple[str, ...]], ...]
    listed: tuple[str, ...] = ()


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
    if len(genes) > 1:
        genes, decided_by = _separate(statements, set(genes), below)
        if decided_by != "tie":
            notes.append(("fork_separated", genes))
    elif first == "record":
        genes, decided_by = _against_record(statements, genes, named, notes)
    listed = _d3(statements, named, genes, notes) if first == "record" else ()
    if defaults.D3_ANSWERS and listed:
        genes, decided_by, listed = listed, "place", ()
    for statement in ORDER[ORDER.index(decided_by) + 1 :] if decided_by in ORDER else below:
        if named[statement] and not set(named[statement]) & set(genes):
            notes.append(("contested", named[statement]))
            break  # one note names the first kind that dissents; the rows hold every one
    return Decision(tuple(sorted(genes)), decided_by if len(genes) == 1 else "tie", first, tuple(notes), listed)


def _separate(statements: Statements, among: set[str], below: tuple[str, ...]) -> tuple[tuple[str, ...], str]:
    """Rule B: separate several genes a kind named by the kinds below it, in order; a tie where none separates."""
    by_content = _most(statements.content_votes, among) if "content" in below else ()
    by_place = _nearest(statements, among) if "place" in below or "content" in below else ()
    one_content = by_content if len(by_content) == 1 else ()
    one_place = by_place if len(by_place) == 1 else ()
    if one_content and one_place and one_content != one_place:
        if defaults.WHERE_CONTENT_AND_PLACE_DIFFER == "content":
            return one_content, "content"
        return tuple(sorted({*one_content, *one_place})), "tie"
    if one_content:
        return one_content, "content"
    if one_place:
        return one_place, "place"
    by_keys = _most(statements.key_votes, among)
    if len(by_keys) == 1:
        return by_keys, "keys"
    if defaults.FORK_SCORE_CHOOSES:
        chosen = statements.preferred & among
        if len(chosen) == 1:
            return tuple(chosen), "record"
    return tuple(sorted(among)), "tie"


def _against_record(
    statements: Statements,
    genes: tuple[str, ...],
    named: dict[str, tuple[str, ...]],
    notes: list[tuple[str, tuple[str, ...]]],
) -> tuple[tuple[str, ...], str]:
    """Rules D1 and D2: where the record names one gene, the content (and a second origin) may stand against it."""
    (kept,) = genes
    votes = statements.content_votes
    held = votes.get(kept, 0)
    others = [gene for gene in _most(votes) if gene != kept and votes[gene] > held]
    if others and statements.same_assembly and statements.release_given and len(others) == 1:
        (moved,) = others
        own = ids.split(kept)[0] == ids.split(statements.gene)[0]
        notes.append(("id_kept_content_moved" if own else "record_contradicted", (moved, kept)))
        if defaults.D1_ANSWERS:
            return (moved,), "content"
    content = named["content"]
    if len(content) == 1 and content[0] != kept:
        second = next((s for s in ("place", "keys") if content[0] in named[s]), None)
        if second is not None:
            if not any(code == "record_contradicted" for code, _ in notes):
                notes.append(("record_contradicted", (content[0], kept)))
            if defaults.D2_ANSWERS:
                return content, second
    return genes, "record"


def _d3(
    statements: Statements,
    named: dict[str, tuple[str, ...]],
    genes: tuple[str, ...],
    notes: list[tuple[str, tuple[str, ...]]],
) -> tuple[str, ...]:
    """Rule D3: genes the identical place and the keys name together, the content silent, the record naming others."""
    if named["content"]:
        return ()
    together = set(named["place"]) & set(named["keys"]) - set(genes)
    if together:
        notes.append(("gene_at_old_place", tuple(sorted(together))))
    return tuple(sorted(together))


__all__ = ["ORDER", "Decision", "Statements", "decide"]
