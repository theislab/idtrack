"""What every answer carries beside its genes: its rows of evidence in order, and how many independent origins agree.

**Agreement.** A kind of statement **speaks** where it names a gene (:py:func:`idtrack.engine.decide.named`, the one
reading of the rows: the record its genes, the content the genes of the most votes, the place the genes at the
identical place, a shared identifier the genes it reaches; the records of other databases name none); it is **for** the
answer where it names a gene of the best answer, **against** where it speaks and names none of them. An origin
(:py:data:`idtrack.results.ORIGINS`: Ensembl's mapping behind the record and the content, the coordinates behind the
place, the attachment of another database's record behind a shared identifier) is for where one of its statements is
for, against where one of its statements is against; the mapping can be both. The agreement is
``contested`` where an origin is against, ``corroborated`` where two or three are for and none against, ``single``
where one is for.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from idtrack import ids
from idtrack.engine import decide, record
from idtrack.errors import UnknownReleaseError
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
        if not set(row.objects) <= records:
            return "a record is not the gene read's at the release read"
        held_there = {f"{key.database}:{key.accession}" for key in graph.keys_of(row.gene, held, own=False)}
        return None if set(row.objects) <= held_there else "a record is not the gene's at the release held"
    if row.kind == "shared_identifier":
        if row.gene not in graph.versions_at(ids.split(row.gene)[0], held):
            return "the gene is not listed at the release held"
        carried = [_carriers(graph, name) for name in row.objects]
        if any(found is None for found in carried):
            return "an identifier is no node of the graph"
        carriers = [pair for pairs in carried for pair in pairs or ()]
        if not any(_joined(graph, entry, read, gene, release) for gene, release in carriers):
            return "no identifier is carried by the gene read or a gene its record leads to"
        if not any(_joined(graph, gene, release, row.gene, held) for gene, release in carriers):
            return "no identifier is carried by the gene or a gene whose record leads to it"
        return None
    return f"no check is known for the kind {row.kind}"


def _carriers(graph: TheGraph, name: str) -> set[tuple[str, int]] | None:
    """The genes that carry an identifier, with each release they do (``None``: no node of the graph)."""
    nodes = [node for node in (name, ids.SYNONYM_PREFIX + name) if node in graph]
    if not nodes:
        return None
    return {(gene, release) for node in nodes for release in graph.releases for gene in graph._genes_at(node, release)}


def _joined(graph: TheGraph, one: str, release: int, other: str, other_release: int) -> bool:
    """Whether two gene versions are one, or Ensembl's gene record leads from one at its release to the other.

    The record leads to the other version where its walk reaches it at a release of that version's life between the two
    releases: at the other's release, or, for a version that Ensembl retired and listed again, at the first release of
    an earlier part of its life (the last, walking back), which the record reached before the retirement.
    """
    if ids.split(one)[0] == ids.split(other)[0]:
        return True
    if other in record.walk(graph, one, release, other_release).genes:
        return True
    forward = release <= other_release
    low, high = min(release, other_release), max(release, other_release)
    for first, last in graph.active_ranges(other):
        start, end = max(first, low), min(last, high)
        if start > end:
            continue
        at = int(start if forward else end)
        if at != other_release and other in record.walk(graph, one, release, at).genes:
            return True
    return False


def _statements(result: ConversionResult, entry: str, rows: list[EvidenceRow]) -> decide.Statements:
    """The statements about one gene read, rebuilt from a result's rows (what the decision reads of them)."""
    of: dict[str, list[EvidenceRow]] = {"record": [], "content": [], "place": [], "nearest": [], "part": [], "keys": []}
    for row in rows:
        if row.kind == "nearest_place":
            of["nearest"].append(row)
        elif row.kind == "part":
            of["part"].append(row)
        elif EVIDENCE_KINDS[row.kind].statement in of:
            of[EVIDENCE_KINDS[row.kind].statement].append(row)
    votes: dict[str, int] = {}
    for row in of["content"]:
        if row.votes:
            votes[row.gene] = votes.get(row.gene, 0) + max(1, len(row.objects))
    return decide.Statements(
        gene=entry,
        read_release=rows[0].read_release if rows else result.to_release,
        target=result.to_release,
        assembly_relation=result.assembly_relation,
        release_given=result.read_at_given is not None and not result.read_at_fallback,
        record=tuple(of["record"]),
        preferred=frozenset(),
        content=tuple(of["content"]),
        content_votes=votes,
        place=tuple(of["place"]),
        nearest=tuple(of["nearest"]),
        keys=tuple(of["keys"]),
        parts=tuple(of["part"]),
    )


def _decided_again(result: ConversionResult, read: list[str]) -> tuple[set[str], str | None]:
    """The answer's genes and ``decided_by`` that :py:func:`idtrack.engine.decide.decide` gives on the result's rows.

    Each gene read the best answer rests on is decided again from its rows; the genes are those of every such
    decision, and a tie where they are several. Where every kind is silent for all of them, the answer is the genes the
    rows of a shared identifier name.
    """
    decisions = []
    for entry in read:
        rows = [row for row in result.evidence if row.entry_gene == entry and row.kind != "shared_identifier"]
        found = decide.decide(_statements(result, entry, rows))
        if found is not None:
            decisions.append(found)
    if not decisions:
        shared = {row.gene for row in result.evidence if row.kind == "shared_identifier" and row.entry_gene in read}
        if not shared:
            return set(), None
        return shared, "shared_identifier" if len(shared) == 1 else "tie"
    genes = {gene for found in decisions for gene in found.genes}
    if len(genes) > 1:
        return genes, "tie"
    return genes, decisions[0].decided_by


def verify(graph: TheGraph, result: ConversionResult) -> tuple[str, ...]:
    """Find every row of evidence of a result again in the graph's stored tables, and the answer again from the rows.

    Each row is checked by the look-ups of its kind (:py:class:`idtrack.TheGraph`), not by the engine: the gene read
    is listed at the release read; ``same_id``: the gene is a version of the id read listed at the target release;
    ``gene_record``: each event is a stored event of Ensembl's gene history with its score and group, and the events
    lead from the gene read to the gene one after the other, and the row does not vote exactly where one of them joins
    the mitochondrial genome and a nuclear sequence (a ``same_id`` or a row of content that votes never joins the two);
    the kinds of content: each object is a part the gene read holds at the release read, held by the gene at the target
    release by its own id, or reached by stored part events; the kinds of place: the class of place of the two genes;
    ``record_key``: each record is the gene read's at the release read and the gene's at the release held;
    ``shared_identifier``: the gene is listed at the release held, each identifier is a node of the graph, and an
    identifier is carried by the gene read or a gene its record leads to, and one by the gene or a gene whose record
    leads to it.

    Then the answer is computed again from the rows: the statements of each gene read the answer rests on
    (:py:attr:`idtrack.results.ConversionResult.genes_read`) are rebuilt from its rows and decided again by
    :py:func:`idtrack.engine.decide.decide` (a pure function), and the answer's genes and ``decided_by`` must be those
    decisions'; the relation of the assemblies is read again from the graph; the agreement and the fork are computed
    again from the rows (:py:func:`idtrack.engine.decide.named`, :py:func:`agreement`, :py:func:`forked`), and the
    class from what was computed again (:py:func:`idtrack.results.class_of`). A result that says ``contested``
    carries the note ``contested``, and the other way round.

    Not checked again, because no row holds it: which genes read lead where a string is read as several genes
    (Ensembl's display name and the support of the databases); the candidates beside the answer and their order; the
    genes set apart as copies (``alternative_locus_genes``), whose rows are no part of the evidence; the targets in the
    database asked for; the votes of a row of content that does not vote because its transcript has several holders or
    its holder lies apart; the notes' sentences, beyond the note ``contested``.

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
    read = list(result.genes_read)  # the one set of genes read the agreement and the notes read too
    relation = result.assembly_relation
    if result.read_at is not None and result.decided_by is not None:
        try:
            relation = graph.assembly_relation(result.read_at.first, result.to_release)
        except UnknownReleaseError:
            relation = None  # a graph made in memory that names no assembly of a release
        if relation != result.assembly_relation:
            problems.append(f"the relation of the assemblies is not the graph's: {relation}")
    decided = result.decided_by
    if result.decided_by is not None:
        genes, decided = _decided_again(result, read)
        if genes != best or decided != result.decided_by:
            problems.append(f"the answer is not the rows' decision: {sorted(genes)} by {decided}")
    agreed = (result.agreement, result.origins_for, result.origins_against)
    if result.agreement is not None:
        rows = [row for row in result.evidence if row.entry_gene in set(read)]
        agreed = agreement(decide.named(rows, result.assembly_relation), best)
        if (result.agreement, result.origins_for, result.origins_against) != agreed:
            problems.append(f"the agreement is not the rows': {agreed}")
    fork = result.fork
    if result.fork is not None:
        fork = forked(result.evidence, best)
        if result.fork != fork:
            problems.append("the fork is not the rows'")
    if result.decided_by is not None and result.answer_class != class_of(decided, agreed[0], relation, fork):
        problems.append("the class is not the one computed again from the rows")
    if (result.agreement == "contested") != ("contested" in result.note_codes()):
        problems.append("the note contested is given exactly where the answer is contested, and it is not here")
    return tuple(problems)


__all__ = ["ORIGIN_OF", "agreement", "forked", "links_of", "route", "verify"]
