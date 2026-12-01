"""The words of an answer: what became of the identifier (``change``) and what a reader should weigh (``notes``).

Every rule here reads one result of a conversion (:py:class:`idtrack.results.ConversionResult`, with the path of
every candidate) and the graph's public look-ups (who carries a name at a release, which ids a gene carries in a
database), and nothing else: a sentence says only what the row's own fields and those look-ups show. Each rule is a
general rule stated by what the fields mean, never a list of identifiers.

- :py:func:`change_of` gives :py:attr:`~idtrack.results.ConversionResult.change`, one word of
  :py:data:`idtrack.results.CHANGES` per row, from the best answer's candidates, their paths and the names (the rule
  is stated in its docstring and in the documentation's page of notes).
- :py:func:`notes_of` gives :py:attr:`~idtrack.results.ConversionResult.notes`: first the notes of the status
  (:py:data:`idtrack.results.STATUS_NOTE_CODES`, in that order), then the warnings, then the facts, each tone in the
  order of :py:data:`RULES`. Every code of :py:data:`idtrack.results.NOTE_CODES` has its sentence here: a rule reads
  the result's fields (its candidates and their paths, the rows of evidence, ``decided_by``, ``record_answer``,
  ``agreement``, the two readings); the codes whose facts no field of a result holds, and another part of a
  conversion establishes, have a function that makes their note from those facts (:py:func:`range_note`,
  :py:func:`meanings_note`, :py:func:`alias_only_note`, :py:func:`content_elsewhere_note`,
  :py:func:`authority_undated_note`, :py:func:`replaced_by_database_note`, :py:func:`withdrawn_by_database_note`,
  :py:func:`last_attached_note`).

The rules read the best answer: the candidates marked best and the steps of their paths. A conversion builds the path of
every candidate for its notes and leaves it out of the result where ``explain`` was not asked
(:py:meth:`idtrack.API.convert`).
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from idtrack import ids, organisms
from idtrack.results import (
    CHANGES,
    EVIDENCE_KINDS,
    STATEMENTS,
    STATUS_NOTE_CODES,
    Candidate,
    ConversionResult,
    EvidenceRow,
    Note,
    PathNode,
    PathStep,
)

if TYPE_CHECKING:
    from idtrack.engine.track import Track
    from idtrack.graph.graph import TheGraph

#: The dash between the first and the last release of a run of releases (``52–60``).
RANGE_DASH = "\N{EN DASH}"
#: The arrow between the old and the new release of an event of Ensembl's history (``75→76``).
ARROW = "\N{RIGHTWARDS ARROW}"
#: The most genes or ids a sentence names one by one; more are counted.
SHOWN = 4

_HISTORY = frozenset({"history", "self_loop"})
#: The names of Ensembl's own namespaces among the databases of a candidate or a conversion (no external database).
_ENSEMBL_NAMESPACES = frozenset({*ids.ENSEMBL_TYPE.values(), *ids.BASE_ENSEMBL_TYPE.values()})
_SPLITS = frozenset({"split", "split_and_merge"})
_NUMBER = re.compile(r"^([0-9]+)(?:\.([0-9]+))?$")
#: The prefixes of :py:attr:`ConversionResult.match` that say how a string was cleaned before it was read, with their
#: note codes.
_MATCH_PREFIX_CODES = {
    "unicode": "match_unicode",
    "punctuation": "match_punctuation",
    "par_y": "match_par_y",
    "lrg": "match_lrg",
}
#: How a string matched, by the last step of :py:attr:`ConversionResult.match`, in words
#: (:py:data:`idtrack.results.MATCH_STEPS` says each in full).
_MATCH_WORDS = {
    "exact": "exactly",
    "case": "only when letter case is ignored",
    "separator": "only when '-', '_' and '.' are taken as one character",
    "version": "with the version written after it",
    "version_newer_than_graph": "as the latest version the graph holds",
    "version_not_judged": "without its version",
}
#: The order of the words of :py:data:`idtrack.results.CHANGES` from the one a reader must see first: one word per row,
#: the first that holds (:py:func:`change_of`).
CHANGE_ORDER: tuple[str, ...] = ("reassigned", "split", "merged", "replaced", "renamed", "unchanged")


# --------------------------------------------------------------------------------------------- the graph's look-ups


class Facts:
    """What the rules read beside a result: the organism's name authority, who carries a name, a gene's ids.

    One per graph (:py:meth:`idtrack.API.convert` keeps one): the look-ups that do not depend on a result are made once
    and kept, those of one name or gene are made per result.

    Args:
        graph: The graph.
        engine: The engine over it (for the databases a conversion to a release can end in and a gene's ids there).
    """

    def __init__(self, graph: TheGraph, engine: Track) -> None:
        """Hold the graph and the engine; nothing is looked up yet."""
        self.graph = graph
        self.engine = engine
        self.organism = str(graph.organism or "")
        self.symbol_databases: tuple[str, ...] = tuple(organisms.SYMBOL_DATABASES.get(self.organism, ()))
        self._finals: dict[int, tuple[str, ...]] = {}
        self._symbols: dict[tuple[str, int], tuple[str, ...]] = {}
        self._labels: frozenset[str] | None = None
        self._forms: dict[str, str] | None = None
        self._mappings: frozenset[tuple[int, int]] | None = None

    @property
    def mappings(self) -> frozenset[tuple[int, int]]:
        """The pairs of assemblies (earlier, later) whose mapping of Ensembl's the graph carried places by."""
        if self._mappings is None:
            record = self.graph.record
            held = record.assembly_mappings.values() if record is not None else ()
            self._mappings = frozenset((int(m["from"]), int(m["to"])) for m in held)
        return self._mappings

    def finals(self, release: int) -> tuple[str, ...]:
        """The databases a conversion to a release can end in (:py:meth:`idtrack.API.final_databases`)."""
        found = self._finals.get(release)
        if found is None:
            found = self._finals[release] = tuple(self.engine.final_databases(release))
        return found

    def authority_at(self, release: int) -> str | None:
        """The organism's name authority at a release: the first of its symbol databases a conversion can end in there."""
        finals = self.finals(release)
        return next((database for database in self.symbol_databases if database in finals), None)

    @property
    def labels(self) -> frozenset[str]:
        """Return the label databases, whose ids are names or symbols, not accessions (empty: the graph says none)."""
        if self._labels is None:
            self._labels = frozenset(self.graph.label_databases)
        return self._labels

    def kind(self, database: str) -> str | None:
        """Return ``"label"`` or ``"accession"`` for an external database.

        ``None`` for an Ensembl namespace, or where the graph states no labels.
        """
        if not self.labels or database in _ENSEMBL_NAMESPACES:
            return None
        return "label" if database in self.labels else "accession"

    @property
    def forms(self) -> dict[str, str]:
        """Each external database's form (``gene``, ``transcript``, ``translation``) by its public name."""
        if self._forms is None:
            forms = self.graph.external_database_connection_form
            found: dict[str, str] = {}
            for database in sorted(forms, key=lambda d: (ids.is_synonym_database(str(d)), str(d))):
                found.setdefault(ids.public_name(str(database)), str(forms[database]))
            self._forms = found
        return self._forms

    def assembly_name(self, assembly: int) -> str:
        """Ensembl's name of an assembly of the organism (``assembly <key>`` where the table gives none)."""
        try:
            name = organisms.assembly_name(self.organism, assembly)
        except Exception:  # noqa: BLE001 - an organism or assembly outside the table (a graph made in memory)
            name = None
        return name or f"assembly {assembly}"

    def named(self, name: str) -> list[Any]:
        """The graph's :py:meth:`~idtrack.graph.TheGraph.genes_named` of a name in any letter case (empty if refused)."""
        if not name or name.casefold().startswith(ids.SYNONYM_PREFIX.casefold()):
            return []
        return self.graph.genes_named(name, fold_case=True)

    def holders(self, name: str, database: str, release: int) -> dict[str, tuple[int, str]]:
        """The genes to which a database gives a name (not as a synonym, in any letter case) at a release.

        Returns:
            dict[str, tuple[int, str]]: Per gene (with version), the first release from which a version of its stable
            id holds the name in the database without a break, and the name as the database spells it at the release.
        """
        typed = name.casefold()
        held: dict[str, set[int]] = {}
        at: dict[str, tuple[str, str]] = {}
        for match in self.named(name):
            if match.database != database or match.synonym or match.name.casefold() != typed:
                continue
            stable = ids.split(match.gene)[0]
            held.setdefault(stable, set()).update(match.releases)
            if release in match.releases:
                at[stable] = (match.gene, match.name)
        releases = [int(r) for r in self.graph.releases]
        found: dict[str, tuple[int, str]] = {}
        for stable, (gene, spelt) in at.items():
            first = release
            for earlier in reversed([r for r in releases if r < release]):
                if earlier not in held[stable]:
                    break
                first = earlier
            found[gene] = (first, spelt)
        return found

    def carries(self, gene: str, name: str, release: int) -> bool:
        """Whether a gene carries a name (not as a synonym, in any letter case) in a label database at a release."""
        return gene in self.graph.genes_carrying(name, release, self.labels, reference_only=False)

    def ids_in(self, gene: str, database: str, release: int) -> list[str]:
        """The ids of a database that a gene carries at a release, as a conversion's last step gives them."""
        try:
            return list(self.engine.gene_to_database(gene, database, release)[0])
        except Exception:  # noqa: BLE001 - a gene not active there, or a database not of the release: no id
            return []

    def symbols(self, gene: str, release: int) -> tuple[str, ...]:
        """The name authority's symbols of a gene at a release, as a conversion's last step gives them (kept)."""
        key = (gene, release)
        found = self._symbols.get(key)
        if found is None:
            authority = self.authority_at(release)
            found = self._symbols[key] = () if authority is None else tuple(self.ids_in(gene, authority, release))
        return found

    def held_at(self, gene: str, database: str) -> list[int]:
        """The releases at which a database gives any version of a gene's stable id an id, not as a synonym."""
        found: set[int] = set()
        for version in self.graph.versions_of(ids.split(gene)[0]) or (gene,):
            for match in self.graph.names_of(version):
                if match.database == database and not match.synonym:
                    found.update(match.releases)
        return sorted(found)

    def held_in(self, gene: str, release: int) -> list[str]:
        """The databases a conversion to a release can end in that give any version of a gene an id there."""
        found: set[str] = set()
        for version in self.graph.versions_of(ids.split(gene)[0]) or (gene,):
            found.update(m.database for m in self.graph.names_of(version, release) if not m.synonym)
        return [database for database in self.finals(release) if database in found]


# --------------------------------------------------------------------------------------------- words


def _list(items: Sequence[str]) -> str:
    """Return items as words: ``A, B and C``."""
    items = list(items)
    if len(items) <= 1:
        return items[0] if items else ""
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _some(items: Sequence[str], most: int = SHOWN) -> str:
    """Return at most *most* items as words, and the count of the others."""
    items = list(dict.fromkeys(items))
    if len(items) <= most:
        return _list(items)
    return f"{', '.join(items[:most])} and {len(items) - most} more"


def _plural(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else (many or one + 's')}"


def ranges(releases: Iterable[int]) -> str:
    """Return releases as runs, a run's ends joined by :py:data:`RANGE_DASH`: ``52–60, 70``.

    Args:
        releases: The releases.

    Returns:
        str: The runs.
    """
    runs: list[list[int]] = []
    for release in sorted(set(releases)):
        if runs and release == runs[-1][1] + 1:
            runs[-1][1] = release
        else:
            runs.append([release, release])
    return ", ".join(str(a) if a == b else f"{a}{RANGE_DASH}{b}" for a, b in runs)


def _runs(releases: Sequence[int], most: int = 3) -> str:
    """Return releases as at most *most* runs; more runs as their span and their number."""
    text = ranges(releases)
    count = text.count(",") + 1
    if count <= most:
        return text
    ordered = sorted(releases)
    return f"{ordered[0]} to {ordered[-1]} ({count} runs)"


def _active(active: Iterable[tuple[int, int | None]]) -> str:
    return ", ".join(f"{a} on" if b is None else str(a) if a == b else f"{a}{RANGE_DASH}{b}" for a, b in active)


def _shared(left: Iterable[tuple[int, int | None]], right: Iterable[tuple[int, int | None]]) -> tuple | None:
    """Return the first and last release at which two lives hold (``None`` last: both still active), or ``None``."""
    first: int | None = None
    last: int | None = None
    still = False
    right = list(right)
    for a0, a1 in left:
        for b0, b1 in right:
            low = max(a0, b0)
            high = min(math.inf if a1 is None else a1, math.inf if b1 is None else b1)
            if low > high:
                continue
            first = low if first is None else min(first, low)
            if math.isinf(high):
                still = True
            else:
                last = int(high) if last is None else max(last, int(high))
    if first is None:
        return None
    return first, None if still else last


def _stable(identifier: str | None) -> str | None:
    """Return an Ensembl id without its version; any other identifier as it is."""
    if identifier is None:
        return None
    return ids.split(identifier)[0] if ids.is_versioned_name(identifier) else identifier


def _event(step: PathStep) -> str:
    """The releases of a history step in Ensembl's direction (``75→76``)."""
    none = "?"
    old = none if step.old_release is None else step.old_release
    new = none if step.new_release is None else step.new_release
    return f"{old}{ARROW}{new}"


def _sentence(text: str) -> str:
    """Return a text as one sentence ending in one full stop (its first word, a word or an identifier, as written)."""
    text = text.strip()
    return text if text.endswith(".") else text + "."


# --------------------------------------------------------------------------------------------- one row


@dataclass
class _Row:
    """One result and what the rules work out from it once."""

    result: ConversionResult
    facts: Facts
    text: str
    asked: str | None
    inference: bool
    source: str | None = None
    bests: list[Candidate] = field(default_factory=list)
    steps: list[PathStep] = field(default_factory=list)
    nodes: dict[str, PathNode] = field(default_factory=dict)
    explained: bool = False
    kept: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        r = self.result
        self.bests = [c for c in r.candidates if c.best]
        path = r.path
        if path is not None:
            self.nodes = {node.id: node for node in path.nodes}
        seen: set[int] = set()
        for candidate in _distinct(self.bests):
            for index in (*candidate.path, *candidate.final_path):
                if index not in seen and path is not None and 0 <= index < len(path.steps):
                    seen.add(index)
                    self.steps.append(path.steps[index])
        self.explained = path is not None and bool(self.steps)

    @property
    def read(self) -> int | None:
        """The one release the identifier was read at (``None``: none, or a range of several)."""
        read_at = self.result.read_at
        return None if read_at is None else read_at.release

    @property
    def to(self) -> int:
        return self.result.to_release

    @property
    def query(self) -> str:
        """The identifier as read (white space, invisible characters and stray punctuation removed)."""
        return self.text

    @property
    def name(self) -> str:
        """The graph's identifier the string was read as (its node, a synonym without the graph's prefix)."""
        return self.result.graph_id or self.text

    @property
    def backward(self) -> bool:
        """Whether the walk goes back in releases (to a target release before the release read)."""
        return self.read is not None and self.to < self.read

    @property
    def genes(self) -> list[str]:
        return list(dict.fromkeys(c.gene for c in self.bests))

    def steps_of(self, candidate: Candidate) -> list[PathStep]:
        path = self.result.path
        if path is None:
            return []
        return [path.steps[i] for i in (*candidate.path, *candidate.final_path) if 0 <= i < len(path.steps)]

    def earlier_later(self, step: PathStep) -> tuple[str | None, str]:
        """A history step's earlier and later ids, in Ensembl's direction whatever the walk's."""
        return (step.target, step.source or "") if self.backward else (step.source, step.target)

    def label(self, gene: str, release: int | None = None) -> str:
        """Return a gene as a reader meets it: its id with version and its name authority's symbol where it has one.

        The symbol is the one at the release given (default: the target release): ``ENSG00000018408.16 (WWTR1)``.
        """
        symbols = self.facts.symbols(gene, self.to if release is None else release)
        return f"{gene} ({'/'.join(symbols[:2])})" if symbols else gene

    def labels(self, genes: Iterable[str], release: int | None = None) -> str:
        """Genes as :py:meth:`label` writes them, at most :py:data:`SHOWN` and the count of the others."""
        genes = list(dict.fromkeys(genes))
        shown = [self.label(g, release) for g in genes[:SHOWN]]
        return _some(shown + genes[SHOWN:])

    def rank(self, gene: str) -> int | None:
        """The rank of a gene's first candidate (by stable id; ``None``: not a candidate)."""
        stable = _stable(gene)
        for i, candidate in enumerate(self.result.candidates):
            if _stable(candidate.gene) == stable:
                return i + 1
        return None


def _once(rule: Callable[[_Row], Any]) -> Callable[[_Row], Any]:
    """Make a rule that a row's change and several notes read compute once per row."""

    def kept(row: _Row) -> Any:
        if rule.__name__ not in row.kept:
            row.kept[rule.__name__] = rule(row)
        return row.kept[rule.__name__]

    kept.__name__ = rule.__name__
    kept.__doc__ = rule.__doc__
    return kept


def _distinct(candidates: Iterable[Candidate]) -> list[Candidate]:
    """The candidates of distinct paths to their gene, the first of each (a gene's targets share one path)."""
    seen: set[tuple[int, ...]] = set()
    out = []
    for candidate in candidates:
        if candidate.path not in seen:
            seen.add(candidate.path)
            out.append(candidate)
    return out


def _shared_links(row: _Row, candidate: Candidate) -> list[tuple[str, str, str]]:
    """The links through a shared identifier on a candidate's path, in the walk's order.

    Each is two steps of kind ``shared_identifier``: one leaves a gene through an identifier
    (``shared_identifier_out``), the next enters another gene from it (``shared_identifier_in``).

    Returns:
        list[tuple[str, str, str]]: ``(gene left, identifier, gene entered)`` per link.
    """
    steps = row.steps_of(candidate)
    out = []
    for i, leave in enumerate(steps):
        if leave.kind != "shared_identifier" or leave.reason != "shared_identifier_out" or leave.source is None:
            continue
        enter = next(
            (x for x in steps[i + 1 :] if x.kind == "shared_identifier" and x.reason == "shared_identifier_in"), None
        )
        if enter is not None:
            out.append((leave.source, leave.target, enter.target))
    return out


def _best_shared(row: _Row) -> list[tuple[str, str]]:
    """The pairs of genes that the links through a shared identifier of the best answer's paths join, each once."""
    out: list[tuple[str, str]] = []
    for candidate in _distinct(row.bests):
        for source, _, target in _shared_links(row, candidate):
            if (source, target) not in out:
                out.append((source, target))
    return out


def _note(code: str, text: str, genes: Iterable[str] = (), releases: Iterable[int | None] = ()) -> Note:
    return Note.of(code, _sentence(text), genes=genes, releases=[r for r in releases if r is not None])


# --------------------------------------------------------------------------------------------- change


def _is_name(row: _Row) -> bool:
    """Whether the identifier was read as a name: not an Ensembl id, and attached by a label database."""
    r = row.result
    if r.graph_id is None or ids.STABLE_ID.match(_stable(r.graph_id) or ""):
        return False
    return any(row.facts.kind(d) == "label" for c in row.bests for d in c.entry_databases)


@_once
def _reassigned(row: _Row) -> tuple[str, dict[str, tuple[int, str]]] | None:
    """The authority and the genes to which it gives the string at the target release, none of them the answer's."""
    r = row.result
    if not row.bests or r.graph_id is None or not row.query:
        return None
    if ids.STABLE_ID.match(_stable(r.graph_id) or ""):
        return None  # an Ensembl id is no name a name authority gives
    authority = row.facts.authority_at(row.to)
    if authority is None:
        return None
    best = {_stable(c.gene) for c in row.bests}
    carrying = row.facts.graph.genes_carrying(row.name, row.to, (authority,))
    if not carrying or any(_stable(g) in best for g in carrying):
        return None
    holders = row.facts.holders(row.name, authority, row.to)
    return (authority, holders) if holders else None


@_once
def _split_genes(row: _Row) -> dict[str, list[str]]:
    """Per entry gene of the best answer that Ensembl's record leads to several genes at the target release, those genes.

    The genes of the record's rows of evidence (``same_id``, ``gene_record``), in the order of the candidates: what
    Ensembl's record splits, not the genes other kinds of statement name.
    """
    entries = {c.entry_gene for c in row.bests}
    by_entry: dict[str, list[str]] = {}
    for found in row.result.evidence:
        if found.kind not in ("same_id", "gene_record") or found.entry_gene not in entries:
            continue
        genes = by_entry.setdefault(found.entry_gene, [])
        if found.gene not in genes:
            genes.append(found.gene)
    return {
        entry: genes for entry, genes in by_entry.items() if entry in entries and len({_stable(g) for g in genes}) > 1
    }


@_once
def _merges(row: _Row) -> list[tuple[PathStep, list[str]]]:
    """The events of Ensembl's history on the best answer's paths at which other genes pass into its lineage.

    Walking forward, the other ids that pass into the event's later id (a merge); walking back, the other ids the
    event's earlier id passes to (a split read backward is a merge): each with those ids (real gene versions).
    """
    graph = row.facts.graph
    found: list[tuple[PathStep, list[str]]] = []
    for step in row.steps:
        if step.kind != "history" or not (step.splits if row.backward else step.merges):
            continue
        earlier, later = row.earlier_later(step)
        if earlier is None:
            continue
        if row.backward:
            others = [
                e.node
                for e in graph.history_edges(earlier)
                if e.old_release == step.old_release
                and e.node not in (earlier, later)
                and math.isfinite(e.new_release)
                and graph.version(e.node) not in ids.SENTINEL_VERSIONS
            ]
        else:
            others = [
                e.node
                for e in graph.history_edges(later, reverse=True)
                if e.new_release == step.new_release
                and e.node not in (earlier, later)
                and graph.version(e.node) not in ids.SENTINEL_VERSIONS
            ]
        others = [o for o in dict.fromkeys(others) if _stable(o) != _stable(later if not row.backward else earlier)]
        if others:
            found.append((step, others))
    return found


_CONTENT_KINDS = frozenset({"kept_transcript", "transcript_record", "kept_translation", "translation_record"})


def _reached_by(row: _Row, candidate: Candidate) -> str:
    """How the best answer's candidate is reached from its gene read, from the kinds of evidence that name it."""
    links = set(candidate.links)
    entry = candidate.entry_gene
    if links & {"same_id", "gene_record"} or not links:
        return f"reached from {entry} through Ensembl's history"
    if links & _CONTENT_KINDS:
        return f"the gene that holds at {row.to} the transcripts {entry} had at {row.read}"
    if "same_coordinates" in links:
        return f"the gene at the identical place of {entry}"
    return f"the gene that holds as its own the records of other databases that were {entry}'s own"


@_once
def _replaced(row: _Row) -> list[Candidate]:
    """The best candidates whose gene is another stable id than the gene the identifier was read as."""
    return [c for c in _distinct(row.bests) if _stable(c.gene) != _stable(c.entry_gene)]


@_once
def _renamed(row: _Row) -> list[Candidate]:
    """The best candidates of the same gene that no longer carry the name read, at the target release."""
    r = row.result
    if not _is_name(row) or "synonym" in str(r.match or "").split(":"):
        return []
    return [
        c
        for c in _distinct(row.bests)
        if _stable(c.gene) == _stable(c.entry_gene) and not row.facts.carries(c.gene, row.name, row.to)
    ]


def _changes(row: _Row) -> list[str]:
    """Every word of :py:data:`idtrack.results.CHANGES` that holds for a row with candidates, in :py:data:`CHANGE_ORDER`.

    The one place where ``change`` is derived: from the best answer's candidates, their paths and the names. Once the
    engine states the kinds of every link (:py:attr:`idtrack.results.Candidate.links`) and the rows of evidence, the
    rule reads those instead, here alone.
    """
    held = []
    if _reassigned(row) is not None:
        held.append("reassigned")
    if _split_genes(row):
        held.append("split")
    if _merges(row):
        held.append("merged")
    if _replaced(row):
        held.append("replaced")
    if _renamed(row) and "reassigned" not in held:
        held.append("renamed")
    return held or ["unchanged"]


def _change(row: _Row) -> str | None:
    """The word of :py:func:`change_of` for a row."""
    result = row.result
    if not result.candidates:
        if result.status == "unresolved" and "no_path_to_target" in result.note_codes():
            return "retired"
        return None
    held = _changes(row)
    return next(word for word in CHANGE_ORDER if word in held and word in CHANGES)


def change_of(
    result: ConversionResult, facts: Facts, *, text: str | None = None, asked: str | None = None
) -> str | None:
    """Return what became of an identifier between the release it was read at and the target release.

    One word of :py:data:`idtrack.results.CHANGES`, the first that holds in :py:data:`CHANGE_ORDER`:

    - ``reassigned``: the organism's name authority gives the string read, at the target release, to a gene outside
      the best answer and to no gene of it (an Ensembl id is never one: no authority gives it as a symbol);
    - ``split``: Ensembl's record leads a gene the identifier was read as to genes of several stable ids at the target
      release (among every candidate reached from it without an inferred link);
    - ``merged``: on the best answer's path, Ensembl's history passes other genes into its lineage (walking forward, a
      merge into the later id; walking back, the other successors of a split);
    - ``replaced``: the best answer is another stable id than the gene the identifier was read as;
    - ``renamed``: the identifier was read as a name (an id of a label database, not as a synonym), the best answer is
      the same gene, and at the target release the gene no longer carries the name in any label database (and the
      authority gives it to no other gene: that is ``reassigned``);
    - ``unchanged``: none of these.

    A result without candidates has ``retired`` where an entry gene was read and no link leads to a gene at the target
    release (the note ``no_path_to_target``), and ``None`` otherwise (nothing read, an error, or nothing to retire).

    Args:
        result: The result, with its path (the rule of ``merged`` reads the path's steps).
        facts: The graph's look-ups.
        text: The identifier as read (default: the result's ``query_id`` without surrounding white space).
        asked: The database asked for.

    Returns:
        str | None: The word.
    """
    return _change(_Row(result, facts, (text if text is not None else result.query_id).strip(), asked, True))


# --------------------------------------------------------------------------------------------- the status notes


def status_note(code: str, row: _Row) -> Note:
    """Return the note of a code of :py:data:`idtrack.results.STATUS_NOTE_CODES` for a row, with its values."""
    r = row.result
    q = row.query or r.query_id
    graph = row.facts.graph
    releases = [int(x) for x in graph.releases]
    span = f"{releases[0]}{RANGE_DASH}{releases[-1]}" if releases else ""
    if code == "not_in_graph":
        return _note(code, f"{q} is not an identifier of this graph at any release ({span})")
    if code == "unknown_version":
        return _note(
            code,
            f"{q} is written with a version this graph does not hold; it holds {_some(list(r.known_versions))}",
        )
    if code == "not_an_id_of_database":
        return _note(code, f"{q} is an Ensembl id, not an id of {row.source or 'the database named'}")
    if code == "never_active":
        return _note(code, f"{r.graph_id or q} is in the graph but never active on the assemblies that serve {span}")
    if code == "no_gene_at_start":
        return _note(code, f"At release {row.read}, {r.graph_id or q} is attached to no gene", releases=[row.read])
    if code == "no_path_to_target":
        how = (
            "neither Ensembl's record nor an inferred link leads from it to a gene there"
            if row.inference
            else "Ensembl's record leads from it to no gene there (inferred links were not allowed)"
        )
        return _note(
            code, f"{r.graph_id or q}, read at {row.read}, has no gene at {row.to}: {how}", releases=[row.read, row.to]
        )
    if code == "no_id_in_final_database":
        genes = row.genes
        database = row.asked or "the database asked"
        return _note(
            code,
            f"{_some(genes)} {'has' if len(genes) == 1 else 'have'} no id in {database} at {row.to}"
            + ("; the gene stands in" if len(genes) == 1 else "; the genes stand in"),
            genes=genes,
            releases=[row.to],
        )
    if code == "error":
        error = r.error
        what = f"{error.type}: {error.message}" if error is not None else "an error"
        return _note(code, f"The conversion of {r.query_id!r} raised {what}")
    if code == "read_at_another_release":
        given = r.read_at_given
        return _note(
            code,
            f"The graph does not hold {q} at release {given}; it was read at {r.read_at}, where it does, so the answer is "
            "what it meant there",
            releases=[row.read, None if given is None else given.release],
        )
    if code == "version_not_judged":
        version = ids.NUMBERED_SUFFIX.match(q)
        written = version.group(3) if version else "written"
        return _note(
            code,
            f"The version {written} after {r.graph_id or q} was not judged: Ensembl's records hold only an edit counter "
            "of that database's entries, so the accession was read without it",
        )
    raise ValueError(f"{code!r} is not a code of STATUS_NOTE_CODES")  # pragma: no cover - the callers' codes


# --------------------------------------------------------------------------------------------- the rules


#: How a gene of the target release lies against the gene read's place, by its class (rows ``nearest_place``).
_PLACE_WORDS = {
    "identical": "it lies at the old gene's identical place",
    "half": "it covers at least half of the old gene's place",
    "overlap": "it overlaps the old gene's place",
}


def _tie(row: _Row) -> list[Note]:
    """One note per gene of a tie: what put it in the best answer."""
    r = row.result
    if r.status != "tie":
        return []
    genes = row.genes
    notes = []
    for gene in genes:
        mine = [c for c in row.bests if c.gene == gene]
        first = mine[0]
        targets = list(dict.fromkeys(c.target for c in mine if c.target != gene))
        if len(genes) == 1:
            notes.append(
                _note(
                    "tie",
                    f"{gene} carries {len(targets)} ids in {r.final_database} at {row.to} ({_some(targets)}), equal in "
                    "every evidence: all are returned",
                    genes=[gene],
                )
            )
            continue
        if _stable(first.entry_gene) == _stable(gene):
            if r.graph_id is not None and _stable(r.graph_id) == _stable(gene):
                how = f"it is the id read, {r.graph_id}"
            else:
                databases = _list(list(first.entry_databases)) or "a database"
                how = (
                    f"{databases} give{'s' if len(first.entry_databases) == 1 else ''} {row.query} to it at {row.read}"
                )
        elif _shared_links(row, first):
            through = _list(list(dict.fromkeys(i for _, i, _ in _shared_links(row, first))))
            how = f"it is reached from {first.entry_gene} through the shared identifier {through}"
        else:
            how = f"it is {_reached_by(row, first)}"
        shown = f"{gene} ({_some(targets)})" if targets else row.label(gene)
        shown_evidence = []
        place_of = {
            e.place for e in r.evidence_of(gene) if e.kind == "nearest_place" and e.entry_gene == first.entry_gene
        }
        for found in ("identical", "half", "overlap"):
            if found in place_of:
                shown_evidence.append(_PLACE_WORDS[found])
                break
        if first.content:
            shown_evidence.append(
                f"it holds {first.content[0]} of the {first.content[1]} transcripts of release {row.read}"
            )
        weighed = (
            f"{'; '.join(shown_evidence)}, which decides nothing (Ensembl's record names every gene of the tie)"
            if shown_evidence
            else "no evidence ranks it below the others"
        )
        notes.append(
            _note(
                "tie",
                f"{shown}, one of the {len(genes)} genes of the tie: {how}; {weighed}",
                genes=[gene],
                releases=[row.read],
            )
        )
    return notes


def _name_now_another_gene(row: _Row) -> list[Note]:
    """At the target release the name authority gives the string to a gene outside the best answer."""
    found = _reassigned(row)
    if found is None:
        return []
    authority, holders = found
    r = row.result
    q = row.name
    spelt = list(dict.fromkeys(name for _, name in holders.values()))
    case_only = row.query not in spelt
    written = f" (written {_list(spelt)})" if case_only else ""

    def holder(gene: str) -> str:
        rank = row.rank(gene)
        where = f"rank {rank}" if rank is not None else "not a candidate"
        return f"{gene} ({where}, holding it since {holders[gene][0]})"

    if authority == r.final_database:
        own = {gene: [c.target for c in row.bests if c.gene == gene] for gene in row.genes}
    else:
        own = {gene: row.facts.ids_in(gene, authority, row.to) for gene in row.genes[:SHOWN]}
    carried = _list([f"{gene} carries {_list(names) if names else 'none'}" for gene, names in own.items()])
    match = str(r.match or "").split(":")
    at_own = row.read == row.to
    synonym_first = at_own and case_only and all(row.rank(g) is None for g in holders) and "synonym" in match
    if synonym_first:
        text = (
            f"{row.query} was read as a synonym of {_list(row.genes)}; at {row.to}, {authority} gives {_list(spelt)} to "
            f"{_list([holder(g) for g in holders])}, which the reading never reached: an exact synonym is read before a "
            "symbol in another letter case"
        )
    elif at_own:
        text = (
            f"At {row.to}, {authority} gives {q}{written} to {_list([holder(g) for g in holders])}, outside the best "
            f"answer ({carried}); the candidates' evidence at that release (Ensembl's display name, then the databases "
            "that give the name) put the best answer first"
        )
    else:
        text = (
            f"{q} was read at {row.read} and followed with its gene to {row.to}; at {row.to}, {authority} gives "
            f"{q}{written} to {_list([holder(g) for g in holders])} instead ({carried})"
        )
    return [_note("name_now_another_gene", text, genes=list(holders), releases=[row.read, row.to])]


def _split(row: _Row) -> list[Note]:
    found = _split_genes(row)
    if not found:
        return []
    notes = []
    for entry, genes in found.items():
        best = [g for g in genes if g in row.genes]
        answer = (
            f"the answer is {best[0]}"
            if len(best) == 1
            else (
                "the answer is the tie of all of them"
                if len(best) == len(genes)
                else f"the answer is a tie of {len(best)} of them"
            )
        )
        notes.append(
            _note(
                "split",
                f"Ensembl's record leads {row.label(entry, row.read)}, read at {row.read}, to "
                f"{_plural(len(genes), 'gene')} at {row.to} ({row.labels(genes)}); " + answer,
                genes=genes,
                releases=[row.read, row.to],
            )
        )
    return notes


def _merged(row: _Row) -> list[Note]:
    found = _merges(row)
    if not found:
        return []
    others = list(dict.fromkeys(gene for _, genes in found for gene in genes))
    events = list(dict.fromkeys(_event(step) for step, _ in found))
    # the gene of the lineage at each event: walking forward, the event's later id; walking back, its earlier id
    into: list[str] = list(dict.fromkeys(str(step.target) for step, _ in found))
    at = f"{'at' if len(events) == 1 else 'at the events'} {_some(events, 3)}"
    if row.backward:
        text = (
            f"Walking back, {_some(into)} also passed to {_plural(len(others), 'other gene')} ({_some(others)}) "
            f"{at}: the answer is their ancestor too"
        )
    else:
        text = f"{_plural(len(others), 'other gene')} ({_some(others)}) also passed into {_some(into)} {at}"
    return [
        _note(
            "merged",
            text,
            genes=[*into, *others],
            releases=[r for s, _ in found for r in (s.old_release, s.new_release)],
        )
    ]


def _replaced_note(row: _Row) -> list[Note]:
    by_entry: dict[str, list[Candidate]] = {}
    for candidate in _replaced(row):
        by_entry.setdefault(candidate.entry_gene, []).append(candidate)
    notes = []
    for entry, candidates in by_entry.items():
        genes = list(dict.fromkeys(c.gene for c in candidates))
        shared = list(dict.fromkeys(i for c in candidates for _, i, _ in _shared_links(row, c)))
        if shared:
            how = f"through the shared identifier {_some(shared)} (IDTrack's inference)"
        else:
            events = list(
                dict.fromkeys(
                    _event(s)
                    for c in candidates
                    for s in row.steps_of(c)
                    if s.kind == "history" and _stable(s.source) != _stable(s.target)
                )
            )
            kinds = {k for c in candidates for k in c.links}
            if events or kinds & {"same_id", "gene_record"} or not kinds:
                how = f"by Ensembl's history ({_some(events, 3)})" if events else "by Ensembl's history"
            elif kinds & _CONTENT_KINDS:
                how = f"as the holder at {row.to} of the transcripts it had at {row.read}"
            elif "same_coordinates" in kinds:
                how = "at its identical place (IDTrack's inference)"
            else:
                how = "by the records of other databases that were its own (IDTrack's inference)"
        notes.append(
            _note(
                "replaced",
                f"{row.label(entry, row.read)}, read at {row.read}, is replaced at {row.to} by "
                f"{'another gene id' if len(genes) == 1 else 'other gene ids'}, {row.labels(genes)}, reached {how}",
                genes=[entry, *genes],
                releases=[row.read, row.to],
            )
        )
    return notes


def _renamed_note(row: _Row) -> list[Note]:
    if _reassigned(row) is not None:
        return []
    notes = []
    renamed = _renamed(row)
    authority = row.facts.authority_at(row.to) if renamed else None
    for candidate in renamed:
        now = row.facts.ids_in(candidate.gene, authority, row.to) if authority is not None else []
        if now:
            named = f"{authority} names it {_list(now)}"
        else:
            others = list(
                dict.fromkeys(
                    m.name
                    for m in row.facts.graph.names_of(candidate.gene, row.to)
                    if not m.synonym and m.database in row.facts.labels
                )
            )
            named = f"it is named {_some(others)} there" if others else "it carries no name there"
        notes.append(
            _note(
                "renamed",
                f"{row.name} named {candidate.entry_gene} at {row.read}; at {row.to} the gene no longer carries it and "
                f"{named}",
                genes=[candidate.gene],
                releases=[row.read, row.to],
            )
        )
    return notes


def _shared_identifier(row: _Row) -> list[Note]:
    r = row.result
    if r.no_target:
        return []
    shared = list(dict.fromkeys(i for c in _distinct(row.bests) for _, i, _ in _shared_links(row, c)))
    if not shared:
        return []
    later = "predecessor" if row.backward else "successor"
    return [
        _note(
            "shared_identifier",
            f"The best answer is reached through the shared identifier {_some(shared)}: where Ensembl's record gives the "
            f"gene no {later} and no other kind of statement speaks, the path passes to another gene that carried the "
            "same identifier, where their places overlap or cannot be compared; that is IDTrack's inference, not "
            "Ensembl's record",
        )
    ]


def _shared_identifier_beside(row: _Row) -> list[Note]:
    if not row.explained or row.result.no_target:
        return []
    beside: list[str] = []
    genes: list[str] = []
    for source, target in _best_shared(row):
        left, right = row.nodes.get(source), row.nodes.get(target)
        if left is None or right is None:
            continue
        both = _shared(left.active, right.active)
        if both is None:
            continue
        at = (
            f"from {both[0]} on"
            if both[1] is None
            else f"at {both[0]}" if both[0] == both[1] else f"at {both[0]}{RANGE_DASH}{both[1]}"
        )
        text = f"{source} (releases {_active(left.active)}) and {target} (releases {_active(right.active)}) both exist {at}"
        if text not in beside:
            beside.append(text)
            genes += [source, target]
    if not beside:
        return []
    return [
        _note(
            "shared_identifier_beside",
            f"{'; '.join(beside[:3])}{f'; and {len(beside) - 3} more' if len(beside) > 3 else ''}: the link through a "
            "shared identifier joins two genes that lived side by side, so the gene it enters is a plausible successor "
            "at that place, not one Ensembl's record proves",
            genes=genes,
        )
    ]


def _name_elsewhere(row: _Row) -> list[Note]:
    r = row.result
    match = str(r.match or "")
    if not row.bests or r.no_target or not match or "synonym" in match.split(":"):
        return []
    if any(c.authority or c.display_name for c in row.bests):
        return []
    reached = list(dict.fromkeys(d for c in row.bests for d in c.entry_databases))
    if not reached:
        return []
    left = [d for d in r.from_databases if d not in reached]
    if not left:
        return []
    below = [(c, i + 1) for i, c in enumerate(r.candidates) if not c.best and any(d in left for d in c.entry_databases)]
    copies = len(r.alternative_locus_genes)
    where = []
    if below:
        where.append(
            f"{_plural(len({c.gene for c, _ in below}), 'gene')} ranked below (rank {ranges([k for _, k in below])})"
        )
    if copies:
        where.append(f"the {_plural(copies, 'copy', 'copies')} outside the reference sequence set apart")
    gives = "gives" if len(left) == 1 else "give"
    return [
        _note(
            "name_elsewhere",
            f"At {row.read}, {row.query} is read through {_some(list(r.from_databases))}, but the best answer only "
            f"through {_list(reached)}, and no gene of it has the name from a name authority or as Ensembl's display "
            f"name: {_some(left)} {gives} the name to other genes" + (f" ({_list(where)})" if where else ""),
            releases=[row.read],
        )
    ]


def _places_apart(row: _Row) -> list[Note]:
    if not row.explained:
        return []
    apart = [s for s in row.steps if s.kind in _HISTORY and s.places == "places_apart"]
    if not apart:
        return []
    first = apart[0]
    earlier, later = row.earlier_later(first)
    one_id = earlier is not None and _stable(earlier) == _stable(later)
    joined = (
        f"moves {_stable(later)} to another place"
        if one_id
        else f"joins {earlier} and {later}, which do not lie at one place"
    )
    more = f" ({_plural(len(apart), 'such step')} on the path)" if len(apart) > 1 else ""
    return [
        _note(
            "places_apart",
            f"At {_event(first)} Ensembl's history {joined}{more}; the path follows Ensembl's record",
            releases=[first.old_release, first.new_release],
        )
    ]


def _per_path(counts: list[int], one: str, many: str) -> str:
    """A count of things on the best answer's path, per path where a tie holds several."""
    if len(counts) == 1:
        return f"{_plural(counts[0], one, many)} on the best answer's path"
    if len(set(counts)) == 1:
        return f"{_plural(counts[0], one, many)} on each of the {len(counts)} tied answers' paths"
    return f"{min(counts)} to {max(counts)} {many} on the {len(counts)} tied answers' paths"


def _mapping_words(row: _Row, pairs: list[tuple[int, int]]) -> str:
    """Say per pair of assemblies (earlier, later) whether the graph holds Ensembl's mapping of the two."""
    name = row.facts.assembly_name
    held = [p for p in pairs if p in row.facts.mappings]
    none = [p for p in pairs if p not in row.facts.mappings]
    words = []
    if none:
        words.append(
            "Ensembl publishes no mapping of "
            + _list([f"{name(a)} onto {name(b)}" for a, b in none])
            + ", so only the names of chromosomes tell genes apart across it"
        )
    if held:
        words.append(
            "Ensembl's mapping of "
            + _list([f"{name(a)} onto {name(b)}" for a, b in held])
            + " carries none of the earlier gene's bases"
        )
    return "; ".join(words)


def _assemblies(step: PathStep) -> tuple[int, int] | None:
    a, b = step.old_assembly, step.assembly
    if a is None or b is None or a == b:
        return None
    return (int(a), int(b))


def _link_assemblies(row: _Row, source: str, target: str) -> tuple[int, int] | None:
    """A link's two assemblies in Ensembl's order: the earlier gene's last place's, then the later gene's first."""

    def ends(node: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
        held = [
            (int(run[0]), int(run[1]), int(place.assembly))
            for place in (row.nodes[node].places if node in row.nodes else ())
            for run in place.releases
        ]
        if not held:
            return None
        return min((a, k) for a, _, k in held), max((b, k) for _, b, k in held)

    one, other = ends(source), ends(target)
    if one is None or other is None:
        return None
    earlier, later = (one, other) if one[0] <= other[0] else (other, one)
    pair = (earlier[1][1], later[0][1])
    return pair if pair[0] != pair[1] else None


def _places_unknown(row: _Row) -> list[Note]:
    r = row.result
    if not row.explained or r.path is None:
        return []
    records = r.path.shared_identifiers

    def unknown(candidate: Candidate) -> list[tuple[str, str]]:
        return [
            (source, target)
            for source, _, target in _shared_links(row, candidate)
            if any(
                b.taken and (b.source, b.target) == (source, target) and b.places == "other_assemblies" for b in records
            )
        ]

    per_path = [unknown(c) for c in _distinct(row.bests)]
    counts = [len(found) for found in per_path]
    if not any(counts):
        return []
    pairs = list(
        dict.fromkeys(
            p for found in per_path for source, target in found if (p := _link_assemblies(row, source, target))
        )
    )
    mapping = _mapping_words(row, pairs)
    return [
        _note(
            "places_unknown",
            f"{_per_path(counts, 'link through a shared identifier', 'links through a shared identifier')} "
            f"join{'s' if counts == [1] else ''} genes that never lie on one "
            "assembly at one time, and nothing tells them apart (a sequence of one name, or a scaffold): taken without "
            "comparing places" + (f"; {mapping}" if mapping else ""),
        )
    ]


def _history_places_unknown(row: _Row) -> list[Note]:
    if not row.explained:
        return []

    def unknown(candidate: Candidate) -> list[PathStep]:
        return [
            s
            for s in row.steps_of(candidate)
            if s.kind in _HISTORY and s.places == "other_assemblies" and _assemblies(s) is not None
        ]

    per_path = [unknown(c) for c in _distinct(row.bests)]
    counts = [len(found) for found in per_path]
    if not any(counts):
        return []
    first = next(found[0] for found in per_path if found)
    pairs = list(dict.fromkeys(p for found in per_path for s in found if (p := _assemblies(s)) is not None))
    mapping = _mapping_words(row, pairs)
    lead = (
        f"Ensembl's step at {_event(first)} joins"
        if counts == [1]
        else f"{_per_path(counts, "step of Ensembl's history", "steps of Ensembl's history")}, the first at {_event(first)}, join"
    )
    return [
        _note(
            "history_places_unknown",
            lead
            + " genes that never lie on one assembly at one time, and nothing tells them apart (a sequence of one name, "
            "or a scaffold)" + (f"; {mapping}" if mapping else "") + "; the path follows Ensembl's record",
            releases=[first.old_release, first.new_release],
        )
    ]


def _outside_reference(row: _Row) -> list[Note]:
    r = row.result
    if not row.bests or r.no_target:
        return []
    graph = row.facts.graph
    genes = row.genes
    outside = [g for g in genes if graph.is_non_reference(g, row.to)]
    if not genes or len(outside) != len(genes):
        return []
    regions = list(
        dict.fromkeys(
            str(place.region) for gene in genes for place in graph.places(gene) if place.releases.mask >> row.to & 1
        )
    )
    shown = f" ({_some(regions)})" if regions else ""
    whose = (
        f"{genes[0]}, the best answer, lies"
        if len(genes) == 1
        else (
            "both genes of the best answer lie" if len(genes) == 2 else f"all {len(genes)} genes of the best answer lie"
        )
    )
    return [
        _note(
            "outside_reference",
            f"At {row.to}, {whose} outside the reference sequence{shown}, on a haplotype, a patch or an alternative "
            "locus: the answer holds no gene of the reference sequence",
            genes=genes,
            releases=[row.to],
        )
    ]


def _read_as_copy(row: _Row) -> list[Note]:
    """The gene read's own id is a copy at the target release, set apart beside the gene it copies, which answers."""
    r = row.result
    if not row.bests or r.no_target:
        return []
    read = {_stable(c.entry_gene) for c in row.bests if c.entry_gene}
    copies = [g for g in r.alternative_locus_genes if _stable(g) in read]
    if not copies:
        return []
    answer = [row.label(g, row.to) for g in row.genes]
    return [
        _note(
            "read_as_copy",
            f"At {row.to}, {_list(copies)}, the gene read's own id, is a copy of a gene of the answer "
            f"({_list(answer)}): it lies on a patch, a haplotype or an LRG record, or is the Y copy of a pseudoautosomal "
            "gene, and is set apart (alternative_locus_genes); the gene it copies answers",
            genes=copies,
            releases=[row.to],
        )
    ]


def _listed_as_copy(row: _Row) -> list[Note]:
    r = row.result
    listed = [g for g in row.genes if g in r.alternative_locus_genes]
    if not listed or r.no_target:
        return []
    return [
        _note(
            "listed_as_copy",
            f"{_list(listed)}, the best answer, is also listed among the copies the result sets apart "
            "(alternative_locus_genes): code that drops the genes of that list drops the answer",
            genes=listed,
        )
    ]


def _number_readings(row: _Row) -> list[Any]:
    """The readings of a number written with a version that the number's rule names (its digits alone)."""
    if not re.fullmatch(r"[0-9]+\.[0-9]+", row.query):
        return []
    return [o for o in row.result.other_readings if o.reason == "unversioned_database"]


def _number(row: _Row) -> list[Note]:
    r = row.result
    form = _NUMBER.match(row.query)
    if not form or r.graph_id is None or row.read is None:
        return []
    read = _list(list(r.from_databases)) or "a database"
    inferred = r.read_at_given is None or r.read_at_fallback
    old = inferred and row.read != row.to
    digits, version = form.group(1), form.group(2)
    others = _number_readings(row)
    what = f"{row.query} is a number written with the version {version}" if version else f"{row.query} is a bare number"
    other_text = ""
    if others:
        genes = [g for o in others for g in o.genes]
        other_text = f"; read without its version, as {digits}, it answers {_some(genes) or 'no gene'}"
    if old:
        text = (
            f"{what}, read in every database whose ids are numbers; the graph holds it last at release {row.read}, as "
            f"an id of {read}, and read it there (no database holds it at {row.to}), which may not be the database "
            f"meant{other_text}"
        )
    else:
        text = (
            f"{what}, read as an id of {read} at release {row.read}; a number is read in every database whose ids are "
            f"numbers{other_text}"
        )
    code = "bare_number" if old or others else "number_read"
    return [_note(code, text, releases=[row.read])]


def _one_gene(row: _Row) -> list[Note]:
    r = row.result
    genes = {c.gene for c in row.bests}
    targets = list(dict.fromkeys(c.target for c in row.bests))
    if len(genes) != 1 or len(targets) <= 1 or r.no_target:
        return []
    (gene,) = genes
    return [
        _note(
            "one_gene",
            f"The {len(targets)} targets are every id {gene} carries in {r.final_database} at {row.to}: IDTrack converts "
            f"the gene, not the counterpart of {row.query} alone",
            genes=[gene],
        )
    ]


def _final_other_release(row: _Row) -> list[Note]:
    found = [c for c in row.bests if c.final_confidence == 1]
    if not found:
        return []
    return [
        _note(
            "final_other_release",
            f"{_some(list(dict.fromkeys(c.target for c in found)))} is attached at {row.to} to a transcript or "
            f"translation that {found[0].gene} had at another release, not to the gene itself",
            genes=[c.gene for c in found],
        )
    ]


def _match(row: _Row) -> list[Note]:
    r = row.result
    if not r.match:
        return []
    parts = str(r.match).split(":")
    step = parts.pop()
    synonym = "synonym" in parts
    found: list[str] = []
    if synonym:
        found.append("match_synonym")
    if "copy" in parts:
        found.append("match_copy")
    if step in ("case", "separator"):
        found.append(f"match_{step}")
    if step == "version_newer_than_graph":
        found.append("match_version_newer_than_graph")
    found += [code for prefix, code in _MATCH_PREFIX_CODES.items() if prefix in parts]
    if not found:
        return []
    q = row.query
    node = r.graph_id
    spelling = node or q
    if node is not None and row.read is not None and step in ("case", "separator"):
        spelt = [
            m.name
            for m in row.facts.named(node)
            if m.synonym == synonym and row.read in m.releases and m.name.casefold() == node.casefold()
        ]
        spelling = next((s for s in spelt if s == q), spelt[0] if spelt else node)
    original = r.query_id.strip()
    copied = ids.NUMBERED_SUFFIX.match(original)
    texts = {
        "match_synonym": f"{q} was read as a synonym that {_list(list(r.from_databases)) or 'a database'} "
        f"{'records' if len(r.from_databases) <= 1 else 'record'}, not as a name or id of the gene itself",
        "match_copy": f"{original} was read as the copy of {copied.group(1) if copied else 'another item'}, another item "
        "of the batch, with a suffix that single-cell tools append to make names unique",
        "match_case": f"{q} matched {spelling} only when letter case is ignored",
        "match_separator": f"{q} matched {spelling} only when '-', '_' and '.' are taken as one character",
        "match_version_newer_than_graph": f"The version of {q} is newer than any the graph holds: it was read as "
        f"{node}, the latest version held",
        "match_unicode": f"{original!r} was read as {q} after a Unicode normalisation",
        "match_punctuation": f"{original!r} was read as {q}, with its stray punctuation removed",
        "match_par_y": f"{original}, GENCODE's form of a gene's copy on the Y chromosome's pseudoautosomal region, was "
        "read as its gene",
        "match_lrg": f"{q}, an id of an LRG record, was read as the gene the record describes",
    }
    return [_note(code, texts[code], releases=[row.read]) for code in found]


def _read_at_words(row: _Row) -> str:
    r = row.result
    if r.read_at_given is None:
        return f"read without a release, it is read as it is at {row.read}"
    if not r.read_at_fallback:
        return f"it was read at {row.read}, as given"
    return f"it was read at {row.read}, where the graph holds it"


def _readings(row: _Row) -> list[Note]:
    r = row.result
    named = {id(o) for o in _number_readings(row)}
    best = row.genes
    q = row.query
    out = []
    for reading in r.other_readings:
        if id(reading) in named:
            continue
        genes = list(reading.genes)
        answers = row.labels(genes) or "no gene"
        if reading.reason == "other_release" and reading.releases:
            at = _runs(list(reading.releases))
            if best and set(genes) == set(best):
                out.append(
                    _note(
                        "other_release_same_gene",
                        f"At releases {at}, {q} is read as {reading.graph_id} ({reading.match}) and answers the same "
                        f"{'genes' if len(best) > 1 else 'gene'}; {_read_at_words(row)}, and a list made then means the same",
                        genes=genes,
                        releases=reading.releases,
                    )
                )
                continue
            other = [g for g in genes if g not in best]
            if other:
                those = "that gene" if len(other) == 1 else "those genes"
                tail = f"{_some(other)}, not the best answer: a list made then means {those}"
            elif genes:
                tail = f"{answers}, only part of the best answer"
            else:
                tail = "no gene"
            out.append(
                _note(
                    "other_release",
                    f"At releases {at}, {q} is read as {reading.graph_id} ({reading.match}) and answers {tail}; "
                    f"{_read_at_words(row)}",
                    genes=genes,
                    releases=reading.releases,
                )
            )
            continue
        if reading.reason == "same_step":
            out.append(
                _note(
                    "also_read_same_step",
                    f"{q} is also read as {reading.graph_id} ({reading.match}) at the same step and release; its "
                    f"answer, {answers}, is ranked with the reading shown",
                    genes=genes,
                )
            )
            continue
        if reading.reason == "spreadsheet_date":
            out.append(
                _note(
                    "spreadsheet_date",
                    f"{q} is the form a spreadsheet gives {reading.graph_id} when it reads it as a date; read as "
                    f"{reading.graph_id}, it answers {answers} (reported beside the answer, never as it)",
                    genes=genes,
                )
            )
            continue
        if reading.reason == "greek_letter":
            out.append(
                _note(
                    "greek_letter",
                    f"{q} holds a Greek letter; written with its Latin initial, as {reading.graph_id}, it answers "
                    f"{answers} (reported beside the answer, never as it)",
                    genes=genes,
                )
            )
            continue
        if reading.reason == "synonym_of_another_gene":
            out += _synonym_note(row, reading)
            continue
        why = {
            "symbol_without_case": "read exactly as written, the steps would have taken it",
            "make_unique_suffix": "a reading that joins a make-unique suffix into another gene's synonym, not taken",
            "unversioned_database": "the identifier as an id of a database that writes no version",
        }.get(reading.reason, reading.reason.replace("_", " "))
        out.append(
            _note(
                "other_reading",
                f"{q} is also read as {reading.graph_id} ({reading.match}; {why}), which answers {answers}",
                genes=genes,
            )
        )
    return out


def _synonym_note(row: _Row, reading: Any) -> list[Note]:
    """The note of a name that is also a synonym of other genes at the release read: who records it, for which genes."""
    entries = {_stable(c.entry_gene) for c in row.bests}
    spelt = reading.graph_id.casefold()
    by_gene: dict[str, set[str]] = {}
    for match in row.facts.named(reading.graph_id):
        if match.synonym and row.read in match.releases and match.name.casefold() == spelt:
            if _stable(match.gene) not in entries:
                by_gene.setdefault(match.gene, set()).add(match.database)
    if not by_gene:
        return []
    databases = sorted({d for found in by_gene.values() for d in found})
    record = "records" if len(databases) == 1 else "record"
    return [
        _note(
            "other_reading",
            f"{row.query} is also a synonym that {_list(databases)} {record} at {row.read} for "
            f"{row.labels(list(by_gene), row.read)}, "
            f"{'another gene' if len(by_gene) == 1 else 'other genes'} than the name's; read as that synonym, it answers "
            f"{row.labels(list(reading.genes)) or 'no gene'} (the name is the answer)",
            genes=list(by_gene),
            releases=[row.read],
        )
    ]


def _projected_symbols(row: _Row) -> list[Note]:
    order = row.facts.symbol_databases
    asked = row.asked or row.result.final_database
    if not order or not asked or asked not in order:
        return []
    authority = row.facts.authority_at(row.to)
    if authority is None or asked == authority:
        return []
    return [
        _note(
            "projected_symbols",
            f"{asked} is not the organism's name authority at {row.to} ({authority}): it holds another authority's "
            "symbols as Ensembl projects them onto this organism's genes",
        )
    ]


def _cross_reference(row: _Row) -> list[Note]:
    r = row.result
    if not row.bests or r.status not in ("converted", "tie"):
        return []
    kind = row.facts.kind
    read = [d for d in dict.fromkeys(d for c in row.bests for d in c.entry_databases) if kind(d) == "accession"]
    asked = r.final_database
    answers = [asked] if asked and kind(asked) == "accession" else []
    if not read and not answers:
        return []
    parts = []
    if read:
        parts.append(f"{row.query} was read as an id of {_list(read)}")
    if answers:
        parts.append(f"the answer's ids are {asked}'s" if read else f"The answer's ids are {asked}'s")
    databases = list(dict.fromkeys([*read, *answers]))
    return [
        _note(
            "cross_reference",
            f"{' and '.join(parts)}: {_list(databases)} {'reaches' if len(databases) == 1 else 'reach'} the graph as "
            "Ensembl's cross-references, so the answer is the gene Ensembl attaches, which the database's own file can "
            "give otherwise",
        )
    ]


def _target_at_other_releases(row: _Row) -> list[Note]:
    r = row.result
    asked = row.asked
    if not r.no_target or not asked or not row.bests:
        return []
    genes = row.genes
    held = sorted({release for g in genes[: SHOWN * 50] for release in row.facts.held_at(g, asked)} - {row.to})
    if not held:
        return []
    form = row.facts.forms.get(asked)
    others = [
        d
        for d in dict.fromkeys(d for g in genes[:SHOWN] for d in row.facts.held_in(g, row.to))
        if d != asked and (form is None or row.facts.forms.get(d) == form)
    ]
    there = f"; at {row.to} the gene{'s have' if len(genes) > 1 else ' has'} ids in {_some(others)}" if others else ""
    return [
        _note(
            "target_at_other_releases",
            f"No gene of the answer has an id in {asked} at {row.to}; {asked} gives {_some(genes)} an id at "
            f"{'release' if len(held) == 1 else 'releases'} {_runs(held)}{there}",
            genes=genes,
            releases=held,
        )
    ]


def _lowest_score(row: _Row) -> list[Note]:
    if not row.explained or row.result.no_target:
        return []
    scored = [s for s in row.steps if s.kind in _HISTORY and s.weight is not None and s.weight < 1]
    if not scored:
        return []
    low = min(scored, key=lambda s: s.weight if s.weight is not None else 1.0)
    return [
        _note(
            "lowest_score",
            f"The lowest of Ensembl's mapping scores on the best answer's path is {low.weight!r}, at {_event(low)}",
            releases=[low.old_release, low.new_release],
        )
    ]


# --------------------------------------------------------------------------------------------- the kinds of statement

#: The words of :py:data:`idtrack.results.STATEMENTS` as a sentence says them.
_STATEMENT_WORDS = {
    "record": "Ensembl's gene record",
    "content": "the transcripts of the gene read",
    "place": "the gene's place",
    "keys": "the records of other databases that were the gene's own",
    "shared_identifier": "a shared identifier",
}


def _names(statement: str) -> str:
    """A kind of statement and the verb that says it names genes, in number: "the transcripts of the gene read name"."""
    words = _STATEMENT_WORDS.get(statement, statement)
    return f"{words} {'name' if statement in ('content', 'keys') else 'names'}"


def _statement_of(kind: str) -> str:
    """The kind of statement (a key of :py:data:`idtrack.results.STATEMENTS`) of a kind of evidence."""
    return EVIDENCE_KINDS[kind].statement


def _voting(row: _Row) -> list[EvidenceRow]:
    """The rows of the result's evidence that count for their statement."""
    return [e for e in row.result.evidence if e.votes]


def _named_by(row: _Row, statement: str) -> list[str]:
    """The genes the voting rows of one kind of statement name about the genes read the best answer rests on."""
    read = {c.entry_gene for c in row.bests}
    return list(
        dict.fromkeys(e.gene for e in _voting(row) if _statement_of(e.kind) == statement and e.entry_gene in read)
    )


def _contested(row: _Row) -> list[Note]:
    """Rule C: a kind of statement below the one that decided names only other genes; the answer stands."""
    r = row.result
    if r.agreement != "contested" or not row.bests:
        return []
    best = set(row.genes)
    against = [
        statement
        for statement in STATEMENTS
        if statement != r.decided_by and (named := _named_by(row, statement)) and not best & set(named)
    ]
    if not against:
        return []
    parts = [f"{_names(k)} {row.labels([g for g in _named_by(row, k) if g not in best])}" for k in against]
    count = f"{len(r.origins_for)}:{len(r.origins_against)}"
    decided = _STATEMENT_WORDS.get(str(r.decided_by), str(r.decided_by))
    return [
        _note(
            "contested",
            f"{'; '.join(parts)}, while the answer is decided by {decided}: the answer stands, and the independent "
            f"origins for and against it are {count} ({_list(list(r.origins_for)) or 'none'} against "
            f"{_list(list(r.origins_against)) or 'none'})",
            genes=[g for k in against for g in _named_by(row, k) if g not in best],
        )
    ]


def _content_count(row: _Row, gene: str) -> str:
    """The share of the transcripts of the gene read that a gene holds, as the candidate states it (``7 of 8``)."""
    candidate = next((c for c in row.result.candidates if c.gene == gene), None)
    if candidate is None or candidate.content is None:
        return "more of its transcripts"
    held, had = candidate.content
    return f"{held} of its {had} transcripts"


def _record_stands(row: _Row) -> list[Note]:
    """The first exception and its kin as notes, per gene read: the record names one gene, another holds more.

    With a release given (the user said which model the id labelled), where one other gene holds strictly more of the
    transcripts the gene read had at the release read than the record's gene does: for the id read itself
    (``id_kept_content_moved``), the answer of that gene read is a tie of the two within one assembly and the record's
    gene across a change of assembly; for the record's gene of another id within one assembly (``record_contradicted``),
    it stands.
    """
    r = row.result
    if r.read_at_given is None or r.decided_by not in ("record", "tie"):
        return []
    notes = []
    for entry in dict.fromkeys(c.entry_gene for c in row.bests):
        mine = [e for e in _voting(row) if e.entry_gene == entry]
        own = [e.gene for e in mine if e.kind == "same_id"]
        named = list(dict.fromkeys(own or [e.gene for e in mine if e.kind == "gene_record"]))
        named = [g for g in named if g not in set(r.alternative_locus_genes)]
        if len(named) != 1:
            continue
        (kept,) = named
        held: dict[str, int] = {}
        for e in mine:
            if _statement_of(e.kind) == "content":
                held[e.gene] = held.get(e.gene, 0) + len(e.objects)
        top = max(held.values(), default=0)
        more = [gene for gene, n in held.items() if gene != kept and n == top and n > held.get(kept, 0)]
        if len(more) != 1:
            continue
        answered = {c.gene for c in row.bests if c.entry_gene == entry}
        moved = row.label(more[0])
        if _stable(kept) == _stable(entry):
            if r.decided_by == "tie" and answered == {kept, more[0]}:
                answer = (
                    "it answers a tie of the id and that gene, each with its evidence, while Ensembl's record names the "
                    "id"
                )
            elif r.decided_by == "record" and r.assembly_relation not in ("same", None):
                answer = (
                    "the releases lie on two assemblies, so the answer stays Ensembl's record's gene, and the gene that "
                    "holds the transcripts is a candidate"
                )
            else:
                continue
            notes.append(
                _note(
                    "id_kept_content_moved",
                    f"{_stable(entry)} is still listed at {row.to}, but {moved} holds {_content_count(row, more[0])} "
                    f"of release {row.read}: {answer}",
                    genes=[kept, more[0]],
                    releases=[row.read, row.to],
                )
            )
        elif r.decided_by == "record" and r.assembly_relation == "same":
            notes.append(
                _note(
                    "record_contradicted",
                    f"Ensembl's gene record names {row.label(kept)}, and {moved} holds {_content_count(row, more[0])} "
                    f"of release {row.read}: the answer stays the record's gene, and the other is a candidate",
                    genes=[kept, more[0]],
                    releases=[row.read, row.to],
                )
            )
    return notes


def _across_genomes(row: _Row) -> list[Note]:
    """A gene of the record counts for nothing: the record reaches it only across the two genomes.

    Across the mitochondrial genome and a nuclear sequence its rows do not vote; the answer departs from the record's
    own answer there.
    """
    r = row.result
    across = list(
        dict.fromkeys(
            e.gene
            for e in r.evidence
            if not e.votes and e.kind in ("same_id", "gene_record") and e.gene not in set(row.genes)
        )
    )
    if not across:
        return []
    answer = f"the answer is {row.labels(row.genes)}" if row.genes else "no other statement gives an answer"
    return [
        _note(
            "mitochondrial_genome",
            f"Ensembl's gene record names {row.labels(across)} only across the mitochondrial genome and a nuclear "
            f"sequence (Ensembl gave the id of a gene of one to a gene of the other): "
            f"{'it counts' if len(across) == 1 else 'they count'} for nothing and stay"
            f"{'s' if len(across) == 1 else ''} in the record's own answer (record_answer); {answer}",
            genes=across,
            releases=[row.read, row.to],
        )
    ]


def _record_voting(row: _Row) -> list[str]:
    """The genes of the record's own answer that count: not named only across the two genomes, nor set apart as copies.

    A copy outside the reference sequence, or the Y copy of a pseudoautosomal gene, that the record names beside a gene
    of the reference sequence is reported in ``alternative_locus_genes``, not decided on.
    """
    r = row.result
    across = {e.gene for e in r.evidence if not e.votes and e.kind in ("same_id", "gene_record")}
    apart = set(r.alternative_locus_genes)
    return [g for g in (r.record_answer or ()) if g not in across and g not in apart]


def _record_named(row: _Row) -> list[str]:
    """The genes the record statement names of the genes read the best answer rests on.

    The id read's own version listed at the target, else every gene it reaches: read from the record's voting rows of
    those genes read, the ``same_id`` rows where there are any, else the ``gene_record`` rows.
    """
    read = {c.entry_gene for c in row.bests}
    mine = [e for e in _voting(row) if e.entry_gene in read]
    own = [e.gene for e in mine if e.kind == "same_id"]
    return list(dict.fromkeys(own or [e.gene for e in mine if e.kind == "gene_record"]))


def _record_departed(row: _Row) -> list[Note]:
    """Rule D: the answer departs from Ensembl's gene record (D1, D2); the record's own answer is said beside it."""
    r = row.result
    named = [g for g in _record_named(row) if g not in set(r.alternative_locus_genes)]
    if not named or not row.bests or r.decided_by in (None, "record", "tie"):
        return []
    best = set(row.genes)
    if best & set(named):
        return []
    record = row.labels(named)
    answer = row.labels(row.genes)
    read = {str(_stable(c.entry_gene)) for c in row.bests}
    if {str(_stable(g)) for g in named} & read:
        return [
            _note(
                "id_kept_content_moved",
                f"{_list(sorted(read))} is still listed at {row.to} ({record}), but {answer} holds "
                f"{_content_count(row, row.genes[0])} of release {row.read}: the answer is that gene, and Ensembl's "
                "record's own answer is shown beside it (record_answer)",
                genes=[*row.genes, *named],
                releases=[row.read, row.to],
            )
        ]
    return [
        _note(
            "record_contradicted",
            f"Ensembl's gene record names {record}, and {_names(str(r.decided_by))} {answer}: the answer is that gene, "
            "and the record's "
            "own answer is shown beside it (record_answer)",
            genes=[*row.genes, *named],
            releases=[row.read, row.to],
        )
    ]


def _fork_separated(row: _Row) -> list[Note]:
    """Rule B: the first kind of statement to speak named several genes and a kind below separated them."""
    r = row.result
    if r.decided_by in (None, "tie", "same_release") or len(row.genes) != 1:
        return []
    first = next((k for k in STATEMENTS if _named_by(row, k)), None)
    if first is None or first == r.decided_by or len(_named_by(row, first)) < 2:
        return []
    return [
        _note(
            "fork_separated",
            f"{_names(first)} {_plural(len(_named_by(row, first)), 'gene')} "
            f"({row.labels(_named_by(row, first))}); {_names(str(r.decided_by))} "
            f"{row.label(row.genes[0])} alone of them, which is the answer",
            genes=_named_by(row, first),
        )
    ]


def _decided_by_content(row: _Row) -> list[Note]:
    """The transcripts of a gene read answer: its record is silent (or names several genes the content separated).

    One note per gene read of the best answer whose genes the content's voting rows name, where that gene read's record
    rows name no gene, or name several and the content decided; a tie of the content's genes is said as such.
    """
    r = row.result
    notes = []
    for entry in dict.fromkeys(c.entry_gene for c in row.bests):
        mine = [e for e in _voting(row) if e.entry_gene == entry]
        named = list(dict.fromkeys(e.gene for e in mine if e.kind in ("same_id", "gene_record")))
        held = [
            g
            for g in dict.fromkeys(c.gene for c in row.bests if c.entry_gene == entry)
            if any(e.gene == g and _statement_of(e.kind) == "content" for e in mine)
        ]
        if not held or (named and not (r.decided_by == "content" and len(named) > 1)):
            continue
        parts = list(
            dict.fromkeys(o for e in mine if e.gene in held and _statement_of(e.kind) == "content" for o in e.objects)
        )
        copies = [g for g in (r.record_answer or ()) if g in set(r.alternative_locus_genes)]
        silent = "is silent" if not named else f"names {_plural(len(named), 'gene')}"
        if not named and copies:
            silent = "names only genes set apart as copies (alternative_locus_genes)"
        shares = "; ".join(f"{row.label(g)} holds {_content_count(row, g)} of release {row.read}" for g in held)
        notes.append(
            _note(
                "transcript_record",
                f"Ensembl's gene record of {entry} {silent}; at {row.to} {shares}"
                + (f" ({_some(parts)})" if parts else ""),
                genes=held,
                releases=[row.read, row.to],
            )
        )
    return notes


def _answered_below(row: _Row, statement: str) -> list[tuple[str, list[str], list[EvidenceRow]]]:
    """Per gene read of the best answer whose record and content name no gene, the answer's genes one kind names.

    ``(gene read, genes, rows)`` where the voting rows of that kind of statement about the gene read name genes of the
    answer: what the place or the keys answer once the record and the transcripts are silent.
    """
    found = []
    for entry in dict.fromkeys(c.entry_gene for c in row.bests):
        mine = [e for e in _voting(row) if e.entry_gene == entry]
        if any(_statement_of(e.kind) in ("record", "content") for e in mine):
            continue
        rows = [e for e in mine if _statement_of(e.kind) == statement and e.kind != "nearest_place"]
        genes = [
            g for g in dict.fromkeys(c.gene for c in row.bests if c.entry_gene == entry) if g in {e.gene for e in rows}
        ]
        if genes:
            found.append((entry, genes, rows))
    return found


def _decided_by_place(row: _Row) -> list[Note]:
    """Record and content are silent; the gene at the identical place answers (IDTrack's inference), per gene read."""
    return [
        _note(
            "same_coordinates",
            f"Ensembl's record of {entry} and of its transcripts ends; {row.labels(genes)} "
            f"{'lies' if len(genes) == 1 else 'lie'} at exactly the same place (IDTrack's inference)",
            genes=[entry, *genes],
        )
        for entry, genes, _ in _answered_below(row, "place")
    ]


def _decided_by_keys(row: _Row) -> list[Note]:
    """Record, content and place are silent; the gene that holds the records of other databases answers, per gene read."""
    notes = []
    for entry, genes, rows in _answered_below(row, "keys"):
        if any(
            _statement_of(e.kind) == "place" and e.kind != "nearest_place" and e.entry_gene == entry
            for e in _voting(row)
        ):
            continue
        keys = list(dict.fromkeys(o for e in rows if e.gene in genes for o in e.objects))
        notes.append(
            _note(
                "record_key",
                f"Ensembl's record of {entry} and of its transcripts ends and no gene lies at its place; "
                f"{row.labels(genes)} {'holds' if len(genes) == 1 else 'hold'} as {'its' if len(genes) == 1 else 'their'} "
                "own the records that were the gene's own"
                + (f" ({_some(keys)})" if keys else "")
                + " (IDTrack's inference)",
                genes=genes,
            )
        )
    return notes


def _old_place(row: _Row) -> list[Note]:
    """The record's gene stands while another gene lies at the gene read's identical place; that gene is listed."""
    r = row.result
    best = set(row.genes)
    if r.decided_by != "record":
        return []
    listed = [
        c.gene
        for c in r.candidates
        if not c.best
        and c.gene not in best
        and "same_coordinates" in {e.kind for e in r.evidence_of(c.gene) if e.votes}
    ]
    named = _record_named(row)
    if not listed or not named:
        return []
    read = list(dict.fromkeys(c.entry_gene for c in row.bests)) or [str(r.graph_id)]
    keys = [g for g in listed if "record_key" in {e.kind for e in r.evidence_of(g) if e.votes}]
    held = (
        f"; {row.labels(keys)} also {'holds' if len(keys) == 1 else 'hold'} the records of other databases that were "
        "its own"
        if keys
        else ""
    )
    return [
        _note(
            "gene_at_old_place",
            f"Ensembl's gene record names {row.labels(named)}, which is the answer, while {row.labels(listed)} lies at "
            f"the identical place of {_list(read)}{held}: it is listed as another candidate",
            genes=listed,
        )
    ]


def _writers(row: _Row) -> list[Note]:
    """The two legs of a name or of another database's identifier: agreeing, or not (the writer decided)."""
    r = row.result
    if r.reading_agreement is None:
        return []
    if r.reading_agreement == "corroborated":
        sources = list(dict.fromkeys(src for c in row.bests for src in c.sources if not src.startswith("Ensembl")))
        return [
            _note(
                "authority_agrees",
                f"The record of {row.name}'s own database"
                + (f" ({_list(sources)})" if sources else "")
                + f" gives the same gene as Ensembl's reading: {row.labels(row.genes)}",
                genes=row.genes,
            )
        ]
    if r.reading_agreement != "contested":
        return []
    other = [o for o in r.other_readings if o.reason == "other_writer"]
    other_genes = [g for o in other for g in o.genes]
    writer = {"annotation": "Ensembl's annotation", "authority": "its own database's record"}.get(
        str(r.written_by), "no writer"
    )
    return [
        _note(
            "writers_disagree",
            f"{row.name} read as Ensembl's annotation wrote it and read by its own database's record lead to different "
            f"genes; the answer follows {writer} ({row.labels(row.genes)}), and the other reading gives "
            f"{row.labels(other_genes) or 'no gene'}",
            genes=[*row.genes, *other_genes],
        )
    ]


def _authority_only(row: _Row) -> list[Note]:
    """The identifier's own database pairs it with the gene; Ensembl attaches it to no gene at the release read."""
    if not row.bests or any(src.startswith("Ensembl") for c in row.bests for src in c.sources):
        return []
    sources = list(dict.fromkeys(src for c in row.bests for src in c.sources))
    if not sources or row.result.route != "authority_record":
        return []
    return [
        _note(
            "authority_only",
            f"{_list(sources)} pairs {row.name} with {row.labels(row.genes)}; Ensembl attaches {row.name} to no gene at "
            f"release {row.read}",
            genes=row.genes,
        )
    ]


#: Every rule, in the order a reader meets its notes: what the answer is made of and what became of the identifier
#: first, then the links of the path, the reading of the string, and the ids in the database asked.
RULES: tuple[Callable[[_Row], list[Note]], ...] = (
    _tie,
    _across_genomes,
    _record_departed,
    _record_stands,
    _contested,
    _writers,
    _authority_only,
    _name_now_another_gene,
    _split,
    _merged,
    _replaced_note,
    _renamed_note,
    _decided_by_content,
    _decided_by_place,
    _decided_by_keys,
    _old_place,
    _fork_separated,
    _shared_identifier,
    _shared_identifier_beside,
    _name_elsewhere,
    _places_apart,
    _places_unknown,
    _history_places_unknown,
    _outside_reference,
    _read_as_copy,
    _listed_as_copy,
    _number,
    _one_gene,
    _final_other_release,
    _match,
    _readings,
    _projected_symbols,
    _cross_reference,
    _target_at_other_releases,
    _lowest_score,
)


def notes_of(
    result: ConversionResult,
    facts: Facts,
    *,
    status_codes: Sequence[str] = (),
    text: str | None = None,
    asked: str | None = None,
    inference: bool = True,
    source: str | None = None,
) -> tuple[Note, ...]:
    """Return the notes of a result: the notes of its status first, then the warnings, then the facts.

    Args:
        result: The result, with its path (rules that read the path hold no note without one).
        facts: The graph's look-ups.
        status_codes: The codes of :py:data:`idtrack.results.STATUS_NOTE_CODES` that apply, in that order.
        text: The identifier as read (default: the result's ``query_id`` without surrounding white space).
        asked: The database asked for (``to_database``).
        inference: Whether inferred links were allowed.
        source: The database named as the identifier's source (``from_database``).

    Returns:
        tuple[Note, ...]: The notes.
    """
    row = _Row(result, facts, (text if text is not None else result.query_id).strip(), asked, inference, source)
    return _notes(row, status_codes)


def worded(
    result: ConversionResult,
    facts: Facts,
    *,
    status_codes: Sequence[str] = (),
    text: str | None = None,
    asked: str | None = None,
    inference: bool = True,
    source: str | None = None,
) -> ConversionResult:
    """Return a result with its :py:attr:`~ConversionResult.change` and its :py:attr:`~ConversionResult.notes`.

    The two of :py:func:`change_of` and :py:func:`notes_of` at once, each look-up made once (the arguments are
    theirs).

    Returns:
        ConversionResult: The result, its change and its notes set.
    """
    row = _Row(result, facts, (text if text is not None else result.query_id).strip(), asked, inference, source)
    change = _change(row)
    row.result = dataclasses.replace(result, change=change)
    return dataclasses.replace(row.result, notes=_notes(row, status_codes))


def _notes(row: _Row, status_codes: Sequence[str]) -> tuple[Note, ...]:
    """The notes of :py:func:`notes_of` for a row."""
    result = row.result
    first = [status_note(code, row) for code in status_codes if code in STATUS_NOTE_CODES]
    if result.status == "error":
        return tuple(first)
    made = [note for rule in RULES for note in rule(row)]
    seen: set[Note] = set(first)
    ordered = list(first)
    for tone in ("warning", "fact"):
        for note in made:
            if note.tone == tone and note not in seen:
                seen.add(note)
                ordered.append(note)
    return tuple(ordered)


# --------------------------------------------------------------------------------------------- notes of other parts


def range_note(query: str, answers: dict[int, Sequence[str]]) -> Note:
    """Return the note ``answers_differ_in_range``: which release of a range gives which genes.

    Args:
        query: The identifier as read.
        answers: Per release of the range, the genes of the answer read there (empty: none).

    Returns:
        Note: The note.
    """
    by_answer: dict[tuple[str, ...], list[int]] = {}
    for release in sorted(answers):
        by_answer.setdefault(tuple(sorted(answers[release])), []).append(release)
    parts = [f"at {ranges(releases)} {_list(list(genes)) or 'no gene'}" for genes, releases in by_answer.items()]
    every = sorted({g for genes in answers.values() for g in genes})
    return _note(
        "answers_differ_in_range",
        f"{query} answers differently inside the range read ({'; '.join(parts)}): the answer is the tie of those genes",
        genes=every,
        releases=list(answers),
    )


def meanings_note(name: str, meanings: Sequence[tuple[int, int, Sequence[str]]]) -> Note:
    """Return the note ``several_meanings``: a name that denotes several entities over the releases it was read at.

    Args:
        name: The name.
        meanings: Per meaning, its first and last release and the genes it gives at the target release.

    Returns:
        Note: The note.
    """
    parts = [f"{a}{RANGE_DASH}{b}: {_list(list(genes)) or 'no gene'}" for a, b, genes in meanings]
    return _note(
        "several_meanings",
        f"{name} has {len(meanings)} meanings over the releases it was read at ({'; '.join(parts)}): each is returned "
        "with its releases, and none is chosen",
        genes=[g for _, _, genes in meanings for g in genes],
        releases=[r for a, b, _ in meanings for r in (a, b)],
    )


def alias_only_note(name: str, databases: Sequence[str], genes: Sequence[str]) -> Note:
    """Return the note ``alias_only``: no database ever issued the string as an identifier of its own.

    Args:
        name: The string.
        databases: The databases that record it as an alias.
        genes: The genes it leads to (candidates).

    Returns:
        Note: The note.
    """
    return _note(
        "alias_only",
        f"No database ever issued {name} as an identifier of its own; {_list(list(databases)) or 'a database'} "
        f"record{'s' if len(databases) == 1 else ''} it only as an alias, so {_list(list(genes)) or 'no gene'} "
        f"{'is a candidate' if len(genes) == 1 else 'are candidates'}, never a silent answer",
        genes=genes,
    )


def content_elsewhere_note(identifier: str, gene: str, holder: str, release: int) -> Note:
    """Return the note ``content_elsewhere``: the gene the identifier's own database gives has lost its content.

    Args:
        identifier: The identifier as read.
        gene: The gene its own database's record gives.
        holder: The gene that holds the transcripts and the other databases' records ``gene`` had.
        release: The target release.

    Returns:
        Note: The note.
    """
    return _note(
        "content_elsewhere",
        f"The record of {identifier}'s own database gives {gene}, which holds at {release} neither the transcripts nor "
        f"the records of other databases it had: {holder} holds them",
        genes=[gene, holder],
        releases=[release],
    )


def authority_undated_note(identifier: str, records: Sequence[tuple[str, Sequence[str]]]) -> Note:
    """Return the note ``authority_undated``: several records of one database claim the string, none dated.

    Args:
        identifier: The string.
        records: Per record, its key (``<database>:<accession>``) and the genes it gives.

    Returns:
        Note: The note.
    """
    parts = [f"{key} gives {_list(list(genes)) or 'no gene'}" for key, genes in records]
    return _note(
        "authority_undated",
        f"{len(records)} records of its own database claim {identifier} and nothing dates them ({'; '.join(parts)}): "
        "the reading is a tie of the records",
        genes=[g for _, genes in records for g in genes],
    )


def replaced_by_database_note(identifier: str, database: str, successor: str, when: str | None = None) -> Note:
    """Return the note ``replaced_by_database``: the identifier's own database replaced it by another.

    Args:
        identifier: The identifier as read.
        database: Its database.
        successor: The identifier that replaced it, which was followed.
        when: The date of the replacement, as the database states it.

    Returns:
        Note: The note.
    """
    return _note(
        "replaced_by_database",
        f"{database} replaced {identifier} by {successor}" + (f" ({when})" if when else "") + ", which was followed",
    )


def withdrawn_by_database_note(identifier: str, database: str, how: str, genes: Sequence[str]) -> Note:
    """Return the note ``withdrawn_by_database``: the identifier's own database withdrew it and names no successor.

    Args:
        identifier: The identifier as read.
        database: Its database.
        how: The database's word (``withdrawn``, ``discontinued``, ``deleted``).
        genes: The genes Ensembl once attached it to (an other reading).

    Returns:
        Note: The note.
    """
    return _note(
        "withdrawn_by_database",
        f"{database} {how} {identifier} and names no successor; "
        + (
            f"{_list(list(genes))}, which Ensembl once attached it to, is another reading, not the answer"
            if genes
            else "no gene is given"
        ),
        genes=genes,
    )


def last_attached_note(identifier: str, release: int, date: str | None = None) -> Note:
    """Return the note ``last_attached``: the answer rests on an identifier the target release no longer attaches.

    Args:
        identifier: The identifier the answer rests on.
        release: The last release that attached it to a gene.
        date: That release's date.

    Returns:
        Note: The note.
    """
    return _note(
        "last_attached",
        f"The answer rests on {identifier}, which the target release no longer attaches to a gene; release {release}"
        + (f" ({date})" if date else "")
        + " was the last that did",
        releases=[release],
    )


__all__ = [
    "CHANGE_ORDER",
    "RULES",
    "Facts",
    "change_of",
    "notes_of",
    "alias_only_note",
    "authority_undated_note",
    "content_elsewhere_note",
    "last_attached_note",
    "meanings_note",
    "replaced_by_database_note",
    "withdrawn_by_database_note",
    "range_note",
    "ranges",
    "worded",
]
