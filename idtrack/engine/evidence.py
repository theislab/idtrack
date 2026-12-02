"""What every answer carries beside its genes: its rows of evidence in order, and how many independent origins agree.

**Agreement.** A kind of statement **speaks** where it names a gene (the record its genes, the content and the keys the
genes of the most votes, the place the genes at the identical place, a shared identifier the genes it reaches); it is
**for** the answer where it names a gene of the best answer, **against** where it speaks and names none of them. An
origin (:py:data:`idtrack.results.ORIGINS`: Ensembl's mapping behind the record and the content, the coordinates behind
the place, the attachment of another database's record behind the keys and a shared identifier) is for where one of its
statements is for, against where one of its statements is against; the mapping can be both. The agreement is
``contested`` where an origin is against, ``corroborated`` where two or three are for and none against, ``single``
where one is for.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from idtrack import ids
from idtrack.engine import defaults
from idtrack.graph import genes
from idtrack.results import EVIDENCE_KINDS, ORIGINS, EvidenceRow, class_of, route_of

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph
    from idtrack.results import ConversionResult

#: The origin behind each kind of statement.
ORIGIN_OF: dict[str, str] = {kind.statement: kind.origin for kind in EVIDENCE_KINDS.values()}


def agreement(
    named: Mapping[str, Iterable[str]], best: Iterable[str]
) -> tuple[str | None, tuple[str, ...], tuple[str, ...]]:
    """Return the agreement of the origins on an answer, and the origins for and against it.

    Args:
        named: Per kind of statement (a key of :py:data:`idtrack.results.STATEMENTS`), the genes it names about the
            genes read the answer rests on.
        best: The genes of the best answer.

    Returns:
        tuple: A key of :py:data:`idtrack.results.AGREEMENTS` (``None`` without an answer, or where no statement for it
        speaks: the answer is the release's own table), the origins for and the origins against, each in the order of
        :py:data:`idtrack.results.ORIGINS`.
    """
    best = set(best)
    supporting: set[str] = set()
    opposing: set[str] = set()
    for statement, named_genes in named.items():
        genes_named = set(named_genes)
        if not genes_named:
            continue
        origin = ORIGIN_OF[statement]
        (supporting if genes_named & best else opposing).add(origin)
    origins_for = tuple(o for o in ORIGINS if o in supporting)
    origins_against = tuple(o for o in ORIGINS if o in opposing)
    if not best or not origins_for:
        return None, origins_for, origins_against
    if origins_against:
        return "contested", origins_for, origins_against
    return ("corroborated" if len(origins_for) > 1 else "single"), origins_for, origins_against


def named_by_rows(rows: Iterable[EvidenceRow]) -> dict[str, set[str]]:
    """Return, per kind of statement, the genes it names, from its rows of evidence alone.

    The record names the gene read's own id where a ``same_id`` row holds it, else every gene of its voting rows; the
    content and the keys the genes of the most objects among their voting rows (one transcript, one key: one vote); the
    place the genes of its voting rows of identical place; a shared identifier the genes of its rows.

    Args:
        rows: The rows of evidence about the genes read an answer rests on.

    Returns:
        dict[str, set[str]]: Statement to the genes it names (absent where it is silent).
    """
    votes: dict[str, dict[str, int]] = {}
    same_id: set[str] = set()
    for row in rows:
        statement = EVIDENCE_KINDS[row.kind].statement
        if statement == "keys" and not defaults.KEYS_IN_AGREEMENT:
            continue  # the keys count in no agreement
        if not row.votes and not (statement == "keys" and defaults.KEYS_IN_AGREEMENT):
            continue
        if row.kind == "same_id":
            same_id.add(row.gene)
        if row.kind == "nearest_place":
            continue  # it selects among genes named; the identical place speaks through its own rows
        held = votes.setdefault(statement, {})
        held[row.gene] = held.get(row.gene, 0) + max(1, len(row.objects))
    named: dict[str, set[str]] = {}
    for statement, held in votes.items():
        if statement == "record" and same_id:
            named[statement] = same_id
        elif statement in ("content", "keys"):
            most = max(held.values())
            named[statement] = {gene for gene, n in held.items() if n == most}
        else:
            named[statement] = set(held)
    return named


def links_of(rows: Iterable[EvidenceRow], gene: str) -> tuple[str, ...]:
    """The kinds of the voting rows that name a gene, each once, the strongest first (:py:attr:`Candidate.links`)."""
    kinds = {row.kind for row in rows if row.gene == gene and row.votes}
    return tuple(kind for kind in EVIDENCE_KINDS if kind in kinds)


def route(rows: Iterable[EvidenceRow], genes: Iterable[str]) -> str | None:
    """The route of an answer: that of the strongest kind of evidence naming one of its genes (rule A)."""
    rows = list(rows)
    return route_of([kind for gene in genes for kind in links_of(rows, gene)])


def forked(rows: Iterable[EvidenceRow], genes: Iterable[str]) -> bool:
    """Whether an event of the rows of an answer's genes belongs to a group that names more than one id."""
    genes = set(genes)
    return any(event[5] is not None for row in rows if row.gene in genes for event in row.events)


def _event_found(graph: TheGraph, event: tuple, form: str | None) -> bool:
    """Whether an event of a row is a stored event, with its score and group, of a gene or of a part at its level.

    ``form`` is ``None`` for a gene, ``"transcript"`` or ``"translation"`` for a part.
    """
    old, new, old_release, new_release, score, group = event
    stored = graph.part_events(old, form=form) if form else graph.gene_events(old)
    for found in stored:
        if (found.new, found.old_release, found.new_release) != (new, old_release, new_release):
            continue
        same_score = (found.score is None and score is None) or (
            found.score is not None and score is not None and abs(found.score - score) < 1e-12
        )
        groups = {found.fork if found.fork_size > 1 else None, found.merge if found.merge_size > 1 else None}
        if same_score and group in groups:
            return True
    return False


def _chained(events: tuple, start: str, end: str, reverse: bool) -> bool:
    """Whether events lead one after the other from one gene version to another (in the direction of the walk)."""
    at = start
    for old, new, *_ in sorted(events, key=lambda e: e[2], reverse=reverse):
        if (old if not reverse else new) != at:
            return False
        at = new if not reverse else old
    return at == end


def _apart(graph: TheGraph, entry: str, read: int, gene: str, held: int) -> bool:
    """Tell whether a gene read and a gene named lie one on the mitochondrial genome, one on a nuclear sequence."""
    if read <= held:
        return genes.joins_mitochondrial_and_nuclear(graph, entry, read, gene, held)
    return genes.joins_mitochondrial_and_nuclear(graph, gene, held, entry, read)


def _check_row(graph: TheGraph, row: EvidenceRow) -> str | None:
    """Find one row of evidence again in the graph's stored tables; ``None`` where it is found, else what is not."""
    read, held, entry = row.read_release, row.held_release, row.entry_gene
    if entry is None:
        return None  # a row of an identifier's own database: checked by that database's records
    if not graph.is_active(entry, read):
        return "the gene read is not listed at the release read"
    reverse = read > held
    if row.kind == "same_id":
        listed = graph.versions_at(ids.split(entry)[0], held)
        if row.gene not in listed:
            return "the gene is no version of the id read listed at the target"
        if row.votes and _apart(graph, entry, read, row.gene, held):
            return "it votes across the mitochondrial genome and a nuclear sequence"
        return None
    if row.kind == "gene_record":
        if not all(_event_found(graph, event, None) for event in row.events):
            return "an event is no stored event of the gene history"
        if not _chained(row.events, entry, row.gene, reverse):
            return "the events do not lead to the gene"
        crossing = any(genes.joins_mitochondrial_and_nuclear(graph, e[0], e[2], e[1], e[3]) for e in row.events)
        if row.votes == crossing:
            return (
                "it votes across the mitochondrial genome and a nuclear sequence"
                if crossing
                else ("it does not vote, and no step joins the mitochondrial genome and a nuclear sequence")
            )
        return None
    if row.kind in ("kept_transcript", "transcript_record", "kept_translation", "translation_record"):
        form = "transcript" if "transcript" in row.kind else "translation"
        parts = {ids.split(part)[0] for part in graph.parts_of(entry, read, form)}
        if not set(row.objects) <= parts:
            return f"an object is no {form} the gene read holds at the release read"
        if not all(_event_found(graph, event, form) for event in row.events):
            return "an event is no stored event of a part"
        if row.votes and _apart(graph, entry, read, row.gene, held):
            return "it votes across the mitochondrial genome and a nuclear sequence"
        if row.kind.startswith("kept_"):
            for part in row.objects:
                if row.gene not in {h.gene for h in graph.holders_of_part(part, held)}:
                    return f"{part} is not held by the gene at the target release"
        else:
            ends = {(e[0] if reverse else e[1]) for e in row.events}
            if not any(row.gene in {h.gene for h in graph.holders_of_part(ids.split(end)[0], held)} for end in ends):
                return "no part the events end on is held by the gene at the target release"
        return None
    if row.kind in ("same_coordinates", "nearest_place", "part"):
        found = graph.place_class(entry, read, row.gene, held)
        return None if found == row.place else f"the class of place is {found}, not {row.place}"
    if row.kind == "record_key":
        records = {f"{key.database}:{key.accession}" for key in graph.keys_of(entry, read, own=False)}
        return None if set(row.objects) <= records else "a record is not the gene read's at the release read"
    return None


def verify(graph: TheGraph, result: ConversionResult) -> tuple[str, ...]:
    """Find every row of evidence of a result again in the graph's stored tables, and its class from the rows.

    Each row is checked by the look-ups of its kind (:py:class:`idtrack.TheGraph`), not by the engine: the gene read
    is listed at the release read; ``same_id``: the gene is a version of the id read listed at the target release;
    ``gene_record``: each event is a stored event of Ensembl's gene history with its score and group, and the events
    lead from the gene read to the gene one after the other, and the row does not vote exactly where one of them joins
    the mitochondrial genome and a nuclear sequence (a ``same_id`` or a row of content that votes never joins the two);
    the kinds of content: each object is a part the gene read holds at the release read, held by the gene at the target
    release by its own id, or reached by stored part events;
    the kinds of place: the class of place of the two genes; ``record_key``: each record is the gene read's own at the
    release read. The agreement and the fork are computed again from the rows (:py:func:`named_by_rows`,
    :py:func:`agreement`, :py:func:`forked`) and the class from them (:py:func:`idtrack.results.class_of`).

    Args:
        graph: The graph the result was made on.
        result: A result of :py:meth:`idtrack.API.convert`.

    Returns:
        tuple[str, ...]: One sentence per row or field not found again; empty where everything is.
    """
    problems = []
    for row in result.evidence:
        problem = _check_row(graph, row)
        if problem:
            problems.append(f"{row.kind} {row.entry_gene} -> {row.gene}: {problem}")
    best = set(result.genes)
    if result.agreement is not None:
        read = {c.entry_gene for c in result.best}
        rows = [row for row in result.evidence if row.entry_gene in read]
        found = agreement(named_by_rows(rows), best)
        if (result.agreement, result.origins_for, result.origins_against) != found:
            problems.append(f"the agreement is not the rows': {found}")
    if result.fork is not None and result.fork != forked(result.evidence, best):
        problems.append("the fork is not the rows'")
    if result.answer_class != class_of(result.decided_by, result.agreement, result.assembly_relation, result.fork):
        problems.append("the class is not a function of its parts")
    return tuple(problems)


__all__ = ["ORIGIN_OF", "agreement", "forked", "links_of", "named_by_rows", "route", "verify"]
