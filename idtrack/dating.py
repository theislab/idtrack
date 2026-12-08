"""Dating a gene list from its identifiers, and reading identifiers at a range of releases.

A gene list is written at one release of Ensembl that it seldom states. Its identifiers say which: every distinct
identifier is counted at each release at which the graph holds it as that release wrote it, and the releases at which
the list is found alike form its range (:py:func:`date_list`, :py:class:`idtrack.results.ListDate`). The rule, in the
words of the documentation's page on dating:

1. Each kind of identifier is counted apart: Ensembl ids (of genes, transcripts and translations, with or without a
   version) and names (every other string). A string counts at a release, on the assembly that serves the release,
   where the graph reads it there as an identifier of that release: an Ensembl id at every release its node exists;
   a name where name resolution at that release reads it as a name, never where it is only a synonym (a synonym says
   that the string was once a name or an alias, not that a table of that release wrote it).
2. The best release of a kind is the one where most of its identifiers are found. Another release is in the kind's
   band unless the identifiers found at one of the two releases and not at the other make it significantly worse: a
   one-sided sign test on those identifiers at the level :py:data:`SIGNIFICANCE` (a list of the names of release R
   is found whole at R, and its neighbours lose only the few names renamed between them).
3. The list's band is the releases in the band of every kind; where no release is, the band of the kind with more
   identifiers found, and the sentence says that the kinds disagree. The range is the band's first to last release.
   With a time of writing (``written``), the range is cut to the releases in use then
   (:py:func:`idtrack.releases.in_use`).
4. The list is *datable* when its range is served by one assembly and spans at most :py:data:`DATABLE_YEARS` years
   of Ensembl's publications; otherwise the list cannot tell its release, and the sentence says so with the releases
   it fits alike. Nothing is chosen within a range: a range is read whole.

Reading at a range (:py:func:`read_at_range`, the ``from_release`` of :py:meth:`idtrack.API.convert` given a
:py:class:`idtrack.releases.ReleaseRange`, or ``"infer"`` to date the batch first): the identifier is read at every
release of the range at which the graph holds it. Where the answers agree, that is the answer, read at the range.
Where they differ, the answer is the tie of every release's answer, with the note ``answers_differ_in_range`` that
names which releases give which genes (:py:func:`idtrack.notes.range_note`): one release of a range is never picked
by a rule the list cannot support. Releases of the range at which the graph does not hold the identifier give no
answer; where it is held at none, it is read as without a release (``read_at_fallback``).
"""

from __future__ import annotations

import dataclasses
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

from idtrack import _arguments, ids, notes, organisms
from idtrack.errors import InputError, SearchBudgetExceededError
from idtrack.lists import is_ensembl_id
from idtrack.reading import Reading, read_identifier
from idtrack.releases import ReleaseRange, in_use, release_date
from idtrack.results import (
    STATUS_NOTE_CODES,
    Candidate,
    ConversionResult,
    ExplainedPath,
    GeneList,
    ListDate,
    Note,
    OtherReading,
    SourceInference,
)

if TYPE_CHECKING:
    from idtrack.api import API
    from idtrack.settings import SearchSettings

#: The widest range, in years between Ensembl's publication of its first and its last release, at which a list is
#: datable. A list whose identifiers cannot narrow its release below this span gives no reading at its date that a
#: year of writing (:py:func:`idtrack.releases.in_use`) could not give as well. A stated default of the package, not a
#: measured width.
DATABLE_YEARS = 3

#: The level of the one-sided sign test that tells two releases of a list apart (rule 2 of the module).
SIGNIFICANCE = 0.05

#: The kinds of identifier a list is dated by, each apart (:py:attr:`idtrack.results.ListDate.by_kind`): kind to
#: meaning.
KINDS: dict[str, str] = {
    "gene ids": "Ensembl ids: of genes, transcripts and translations, with or without a version.",
    "symbols": "Every other string: names of genes and the identifiers of other databases.",
}


def kind_of(text: str) -> str:
    """Return the kind of an identifier (a key of :py:data:`KINDS`), by the form of the string alone.

    Args:
        text: The identifier as read.

    Returns:
        str: ``"gene ids"`` for an Ensembl id, ``"symbols"`` for any other string.
    """
    return "gene ids" if is_ensembl_id(text) else "symbols"


# ----------------------------------------------------------------------------------------------------------------
# Counting a list at each release (rule 1)


def releases_of(api: API, text: str) -> frozenset[int]:
    """Return the releases at which one identifier counts (rule 1): on the assembly that serves each release.

    Args:
        api: The API of the graph.
        text: The identifier, as read (:py:func:`idtrack.reading.read_identifier`).

    Returns:
        frozenset[int]: The releases; empty when the graph reads the string as an identifier at none.
    """
    graph = api.graph
    serving = graph.serving_assembly
    nodes = [node for node, _ in graph.readings(text).taken] or list(graph.versions_of(text))
    if not nodes:  # the string means nothing at any release
        return frozenset()
    if any(graph.node_type(node) != ids.EXTERNAL for node in nodes):
        return frozenset(
            int(release)
            for node in nodes
            for _database, assembly, release in graph.trios(node)
            if serving.get(int(release)) == int(assembly)
        )
    candidates = graph.name_candidates(text)
    if not candidates:
        return frozenset()
    served = {node: {int(r) for _d, a, r in graph.trios(node) if serving.get(int(r)) == int(a)} for node in candidates}
    runs: dict[frozenset, list[int]] = {}  # the releases, by the nodes that exist there
    for release in sorted(set().union(*served.values())):
        runs.setdefault(frozenset(node for node in candidates if release in served[node]), []).append(release)
    found: set[int] = set()
    for releases in runs.values():
        readings = graph.readings(text, releases[0])
        if not readings.here or not readings.taken:
            continue
        names = [node for node, how in readings.taken if not how.startswith("synonym:") and node in served]
        if len(names) < len(readings.taken):
            continue  # read as a synonym there
        wanted = set(releases)
        found.update(release for node in names for release in served[node] if release in wanted)
    return frozenset(found)


def _significantly_fewer(fewer: int, more: int) -> bool:
    """Tell whether a release is significantly worse than the best for a list (rule 2: a one-sided sign test).

    Args:
        fewer: The identifiers found at the best release and not at the other.
        more: The identifiers found at the other release and not at the best.

    Returns:
        bool: Whether ``fewer`` exceeds ``more`` by more than chance would at :py:data:`SIGNIFICANCE`.
    """
    n = fewer + more
    if fewer <= more:
        return False
    if n <= 1000:
        p = sum(math.comb(n, k) for k in range(fewer, n + 1)) / 2**n
    else:
        z = (fewer - 0.5 - n / 2) / math.sqrt(n / 4)
        p = 0.5 * math.erfc(z / math.sqrt(2))
    return p < SIGNIFICANCE


def band_of(found: Sequence[frozenset[int]], not_found: int = 0) -> SourceInference:
    """Return the band of one kind of identifier from the releases at which each of its identifiers counts (rule 2).

    Args:
        found: For each distinct identifier found at one release at least, the releases at which it counts.
        not_found: The distinct identifiers of the kind found at no release.

    Returns:
        SourceInference: The band (best first, then the others by descending count), the margin, the count at every
        release (by descending count, then release) and the counts of identifiers (``mode`` is ``"release"``).
    """
    counts: Counter = Counter()
    for releases in found:
        counts.update(releases)
    ranking_ = sorted(counts.items(), key=lambda rc: (-rc[1], rc[0]))
    if not ranking_:
        return SourceInference("release", (), None, (), 0, not_found)
    best, top = ranking_[0]
    shared: Counter = Counter()  # identifiers found both at the best release and at each other
    for releases in found:
        if best in releases:
            shared.update(releases)
    band = [best]
    outside: list[int] = []
    for release, count in ranking_[1:]:
        (outside if _significantly_fewer(top - shared[release], count - shared[release]) else band).append(release)
    return SourceInference(
        mode="release",
        band=tuple(int(r) for r in band),
        margin=None if not outside else int(top - counts[outside[0]]),
        counts=tuple((int(r), int(c)) for r, c in ranking_),
        identifiers=len(found),
        not_found=not_found,
    )


# ----------------------------------------------------------------------------------------------------------------
# Dating a list (rules 3 and 4)


def _strings(identifiers: Any) -> tuple[list[Any], list[str]]:
    """Return a list's items (for its count) and the strings dated (a gene list: its ids, names and identifiers)."""
    if isinstance(identifiers, GeneList):
        items = list(identifiers.identifiers)
        dated = list(identifiers.identifiers) + list(identifiers.ids or ()) + list(identifiers.symbols or ())
        return items, [text for text in dated if text]
    items = _arguments.strings(identifiers, "identifiers", missing=True)
    return items, [item for item in items if isinstance(item, str)]


def _years(first: int, last: int) -> tuple[int, int] | None:
    one, two = release_date(first), release_date(last)
    return None if one is None or two is None else (one.year, two.year)


def _months(first: int, last: int) -> int | None:
    one, two = release_date(first), release_date(last)
    return None if one is None or two is None else (two.year - one.year) * 12 + (two.month - one.month)


def _when(release: int) -> str:
    date = release_date(release)
    return f"{release}" if date is None else f"{release} ({date.text})"


def _releases_text(releases: Sequence[int]) -> str:
    """Write releases as runs: ``70 to 75, 80``."""
    runs: list[list[int]] = []
    for release in sorted(releases):
        if runs and release == runs[-1][1] + 1:
            runs[-1][1] = release
        else:
            runs.append([release, release])
    return ", ".join(str(a) if a == b else (f"{a} and {b}" if b == a + 1 else f"{a} to {b}") for a, b in runs)


def date_list(
    api: API, identifiers: Iterable[str] | GeneList, *, written: str | int | None = None, changes: bool = False
) -> ListDate:
    """Date a list by its identifiers (the rules of the module).

    Args:
        api: The API of the graph.
        identifiers: The list: a :py:class:`idtrack.results.GeneList` (its column of Ensembl ids and its column of
            names are dated apart) or a sequence of strings (which may hold missing values; not a str).
        written: When the list was written, a year or a month (:py:func:`idtrack.releases.in_use`); the range is
            cut to the releases in use then. ``None``: no time is given.
        changes: Also count what reading the list at its range changes (``changes_if_read_today`` and
            ``differ_within_range``): it converts the list once at every release of the range and once without a
            release. ``False`` leaves them ``None``.

    Returns:
        ListDate: The range, the assembly, whether the list is datable, what the dating rests on, the counts, the
        dating of each kind, and the sentence.

    Raises:
        idtrack.errors.ArgumentTypeError: If *identifiers* is neither a gene list nor a sequence of strings (missing
            values allowed), *written* is neither an integer nor a string, or *changes* is not a boolean.
        idtrack.errors.InvalidArgumentError: For a *written* that is no year or month, or one at which no release of
            Ensembl was in use.
    """
    changes = _arguments.boolean(changes, "changes")
    allowed = None if written is None else in_use(written)
    items, strings = _strings(identifiers)
    by_text: dict[str, frozenset[int]] = {}
    unreadable: set[str] = set()
    for item in dict.fromkeys(strings):
        try:
            text = read_identifier(item).text
        except InputError:
            unreadable.add(item)
            continue
        if text not in by_text:
            by_text[text] = releases_of(api, text)
    distinct = len(by_text) + len(unreadable) + len({repr(item) for item in items if not isinstance(item, str)})
    by_kind: dict[str, SourceInference] = {}
    for kind in KINDS:
        texts = [text for text in by_text if kind_of(text) == kind]
        if texts:
            held = [by_text[text] for text in texts if by_text[text]]
            by_kind[kind] = band_of(held, len(texts) - len(held))
    graph_releases = [int(r) for r in api.graph.releases]
    speaking = {kind: inference for kind, inference in by_kind.items() if inference.band}
    disagree = False
    if not speaking:
        band: set[int] = set()
        rests_on = "gene ids and symbols" if len(by_kind) == 2 else next(iter(by_kind), "symbols")
    elif len(speaking) == 1:
        rests_on = next(iter(speaking))
        band = set(speaking[rests_on].band)
    else:
        band = set(speaking["gene ids"].band) & set(speaking["symbols"].band)
        rests_on = "gene ids and symbols"
        if not band:
            disagree = True
            rests_on = max(speaking, key=lambda kind: (speaking[kind].identifiers, kind == "gene ids"))
            band = set(speaking[rests_on].band)
    fitted = sorted(band)
    if allowed is not None:
        band = {release for release in band if release in allowed}
    totals: Counter = Counter()
    for releases in by_text.values():
        totals.update(releases)
    if not band:
        sentence = _sentence_without_range(by_kind, fitted, allowed, written, len(items))
        return ListDate(
            range=None, assembly=None, datable=False, years=None, rests_on=rests_on, found=0, distinct=distinct,
            margin=None, next_best=None, by_kind=by_kind, changes_if_read_today=None, differ_within_range=None,
            sentence=sentence,
        )  # fmt: skip
    span = ReleaseRange(min(band), max(band))
    serving = api.graph.serving_assembly
    assemblies = {serving.get(release) for release in span if release in serving}
    assembly = None
    if len(assemblies) == 1 and None not in assemblies:
        assembly = organisms.assembly_name(str(api.graph.organism), next(iter(assemblies)))
    months = _months(span.first, span.last)
    datable = len(assemblies) == 1 and months is not None and months <= 12 * DATABLE_YEARS
    found = sum(1 for releases in by_text.values() if any(release in span for release in releases))
    best_in = max(totals.get(release, 0) for release in span)
    outside = [release for release in graph_releases if release not in span]
    next_best = min(outside, key=lambda release: (-totals.get(release, 0), release)) if outside else None
    margin = None if next_best is None else int(best_in - totals.get(next_best, 0))
    changed = within = None
    if changes:
        changed, within = _changes(api, identifiers, span)
    sentence = _sentence(span, assembly, datable, rests_on, found, distinct, disagree, by_kind, assemblies, written)
    return ListDate(
        range=span,
        assembly=assembly,
        datable=datable,
        years=_years(span.first, span.last),
        rests_on=rests_on,
        found=found,
        distinct=distinct,
        margin=margin,
        next_best=next_best,
        by_kind=by_kind,
        changes_if_read_today=changed,
        differ_within_range=within,
        sentence=sentence,
    )


def _sentence(
    span: ReleaseRange,
    assembly: str | None,
    datable: bool,
    rests_on: str,
    found: int,
    distinct: int,
    disagree: bool,
    by_kind: dict[str, SourceInference],
    assemblies: set,
    written: Any,
) -> str:
    """Return a dating in one sentence for a reader."""
    if span.first == span.last:
        releases = f"Ensembl {_when(span.first)}"
    elif span.last == span.first + 1:
        releases = f"Ensembl {_when(span.first)} or {_when(span.last)}"
    else:
        releases = f"Ensembl {_when(span.first)} to {_when(span.last)}"
    rests = f"by its {rests_on}, {found} of {distinct} identifiers found"
    if datable:
        text = f"written at {releases}, {assembly}; {rests}"
    else:
        if len(assemblies) > 1:
            why = "two assemblies"
        elif release_date(span.first) is None or release_date(span.last) is None:
            why = "Ensembl states no date of a release of the range"
        else:
            why = f"more than {DATABLE_YEARS} years of releases"
        text = f"cannot tell when it was written: its {rests_on} fit every release from {_when(span.first)} to "
        text += f"{_when(span.last)} alike ({why}); {found} of {distinct} identifiers found"
    if disagree:
        other = next(kind for kind in by_kind if kind != rests_on)
        text += (
            f"; its {other} fit no release of this range alike (their band: "
            f"{_releases_text(by_kind[other].band)}), so the range is that of its {rests_on}, which more identifiers "
            "rest on"
        )
    if written is not None:
        text += f"; cut to the releases in use for a list written in {written}"
    return text


def _sentence_without_range(
    by_kind: dict[str, SourceInference], fitted: list[int], allowed: ReleaseRange | None, written: Any, items: int
) -> str:
    """Return the sentence of a list without a range: nothing found, or nothing in use when it was written."""
    if not fitted:
        return (
            f"cannot tell when it was written: none of its {items} identifiers is read as an identifier of a release "
            "of the graph (a string read only as a synonym places no list)"
        )
    if allowed is None:  # pragma: no cover - a band is emptied only by a time of writing
        raise ValueError("a band without a time of writing is empty only when nothing is found")
    return (
        f"cannot tell when it was written: it fits releases {_releases_text(fitted)}, none of the releases in use for "
        f"a list written in {written} ({allowed.first} to {allowed.last})"
    )


def _changes(api: API, identifiers: Any, span: ReleaseRange) -> tuple[int, int]:
    """Count what reading a list at its range changes: answers other than without a release; answers that differ."""
    items = list(identifiers.identifiers) if isinstance(identifiers, GeneList) else list(identifiers)
    distinct = [item for item in dict.fromkeys(items) if isinstance(item, str)]
    dated = api.convert_many(distinct, from_release=span)
    today = api.convert_many(distinct)
    changed = sum(_answer(a) != _answer(b) for a, b in zip(dated, today))
    within = sum("answers_differ_in_range" in result.note_codes() for result in dated)
    return changed, within


def _answer(result: ConversionResult) -> tuple:
    """What a result answers: its status and the pairs (gene, target) of its best answer."""
    return result.status, frozenset((c.gene, c.target) for c in result.candidates if c.best)


#: The rows of a dating as the command ``idtrack date`` prints it (:py:func:`date_rows`): field to meaning.
DATE_COLUMNS: dict[str, str] = {
    "range": "The releases the list fits alike (``74-75``); empty when nothing of it is found.",
    "assembly": "The assembly that serves the range; empty when two do.",
    "datable": "``yes`` when one assembly serves the range and it spans at most DATABLE_YEARS years, else ``no``.",
    "years": "The years Ensembl published the range's first and last release (``2013-2014``).",
    "rests_on": "The kinds of identifier the range rests on.",
    "found": "The distinct identifiers found at the range.",
    "distinct": "The distinct identifiers of the list.",
    "margin": "The count at the range's best release minus the count at the best release outside it.",
    "next_best": "The best release outside the range.",
    "gene ids": "The band of the list's Ensembl ids, with how many were found and not found.",
    "symbols": "The band of the list's names, with how many were found and not found.",
    "changes_if_read_today": "With ``changes``: the identifiers whose answer at the range differs from it today.",
    "differ_within_range": "With ``changes``: the identifiers whose answers differ inside the range.",
    "sentence": "The dating in words.",
}


def date_rows(dated: ListDate) -> list[tuple[str, str]]:
    """Return a dating as ``(field, value)`` rows of text, in the order of :py:data:`DATE_COLUMNS`.

    Args:
        dated: The dating.

    Returns:
        list[tuple[str, str]]: One row per field (a kind the list does not hold has no row; an empty value is ``""``).
    """

    def text(value: Any) -> str:
        return "" if value is None else str(value)

    rows = [
        ("range", text(dated.range)),
        ("assembly", text(dated.assembly)),
        ("datable", "yes" if dated.datable else "no"),
        ("years", "" if dated.years is None else f"{dated.years[0]}-{dated.years[1]}"),
        ("rests_on", dated.rests_on),
        ("found", str(dated.found)),
        ("distinct", str(dated.distinct)),
        ("margin", text(dated.margin)),
        ("next_best", text(dated.next_best)),
    ]
    for kind in KINDS:
        counted = dated.by_kind.get(kind)
        if counted is not None:
            band = _releases_text(counted.band) if counted.band else "none"
            rows.append((kind, f"{band} ({counted.identifiers} found, {counted.not_found} not found)"))
    rows += [
        ("changes_if_read_today", text(dated.changes_if_read_today)),
        ("differ_within_range", text(dated.differ_within_range)),
        ("sentence", dated.sentence),
    ]
    return rows


# ----------------------------------------------------------------------------------------------------------------
# Reading at a range


def _meanings(releases: Sequence[int]) -> list[tuple[int, ...]]:
    """Group the releases of a range at which one identifier has one meaning, each group read by one conversion.

    Each release is read on its own (every group holds one release): two releases at which a string reaches the same
    node can still differ in what the search finds from them. This is the one place where releases of a range are
    grouped for reading.

    Args:
        releases: The releases of the range the graph covers, ascending.

    Returns:
        list[tuple[int, ...]]: The groups, ascending.
    """
    return [(release,) for release in releases]


def read_at_range(
    api: API,
    identifier: str,
    reading: Reading,
    releases: ReleaseRange,
    to_release: int,
    to_database: str,
    from_database: str | None,
    inference: bool,
    search: SearchSettings,
) -> ConversionResult:
    """Convert one identifier read at every release of a range (see the module): one answer, or the tie of answers.

    Each release is answered as :py:meth:`idtrack.API.convert` answers it there (with the path of every candidate, which
    the caller leaves out unless it was asked for); the result read at the range is given its change and its notes
    again for the releases it was read at (:py:mod:`idtrack.notes`), and a tie of the answers of several releases the
    note ``answers_differ_in_range`` (:py:func:`idtrack.notes.range_note`).

    Args:
        api: The API of the graph.
        identifier: The identifier as given.
        reading: The identifier as read (:py:func:`idtrack.reading.read_identifier`).
        releases: The range (its releases that the graph does not cover are not read).
        to_release: The target release.
        to_database: The database of the targets, checked.
        from_database: The database named as the identifier's source, checked.
        inference: Allow inferred links.
        search: The search settings of the call.

    Returns:
        ConversionResult: The result, with ``read_at`` the releases it was read at and ``read_at_given`` the range.
    """
    covered = [release for release in releases if release in {int(r) for r in api.graph.releases}]
    parts: list[tuple[tuple[int, ...], ConversionResult]] = []
    for group in _meanings(covered):
        result = api._answer(identifier, reading, group[-1], to_release, to_database, from_database, inference, search)
        parts.append((group, result))
    return _joined(api, parts, releases, reading, to_database, from_database, inference)


def _joined(
    api: API,
    parts: list[tuple[tuple[int, ...], ConversionResult]],
    releases: ReleaseRange,
    reading: Reading,
    to_database: str,
    from_database: str | None,
    inference: bool,
) -> ConversionResult:
    """Join the answers of one identifier read at several releases: one answer where they agree, else their tie."""
    held = [(group, result) for group, result in parts if not result.read_at_fallback]
    if not held:  # not held at any release of the range: read as without a release
        joined = dataclasses.replace(parts[-1][1], read_at_given=releases)
        return _reworded(api, joined, reading, to_database, from_database, inference)
    answers: dict[tuple, list[int]] = {}
    for group, result in held:
        answers.setdefault(_answer(result), []).extend(group)
    read = [release for group, _ in held for release in group]
    if len(answers) == 1:
        # read where a release of the range read the string as an identifier; at none where none did (not found)
        found = [release for group, result in held if result.read_at is not None for release in group]
        at = ReleaseRange(found[0], found[-1]) if found else None
        joined = dataclasses.replace(held[-1][1], read_at=at, read_at_given=releases)
        return _reworded(api, joined, reading, to_database, from_database, inference)
    joined = _reworded(api, _tie_in_range(held, releases, read), reading, to_database, from_database, inference)
    genes: dict[int, Sequence[str]] = {
        release: [c.gene for c in result.candidates if c.best] for group, result in held for release in group
    }
    difference = notes.range_note(reading.text, genes)
    return dataclasses.replace(joined, notes=(*joined.notes, difference))


def read_by_meanings(
    api: API,
    identifier: str,
    reading: Reading,
    to_release: int,
    to_database: str,
    from_database: str | None,
    inference: bool,
    search: SearchSettings,
) -> ConversionResult:
    """Convert one string by the default reading: what it denotes, its other meanings listed.

    The question it answers is *what does this string denote?* (the other question, *what became of what release R
    called so?*, is a release, a range or ``"infer"`` the caller gives: :py:func:`read_at_range`). The rule:

    1. A string is read as without a release (:py:meth:`idtrack.API.convert`: at the target where the graph holds it
       there, else at the latest release at which it does).
    2. Its meanings are the graph's (:py:meth:`idtrack.graph.TheGraph.meanings`: one per record of the database that
       issued it; without a record, the genes Ensembl's history or an identical place joins), of the string as a name
       and as a synonym and of the nodes it is read as.
    3. Every meaning that does not hold at the release read is listed in ``other_readings`` (reason
       ``other_release``, with its releases and the genes it leads to, read where it holds without the string's other
       meanings; no gene where it leads to none), but a meaning of the answer's own genes: each set of genes once,
       over the releases of every meaning that leads to it. None of them changes the answer: a meaning whose search
       needs more than its budget is listed with its releases as not followed (reason ``not_followed``, no gene),
       and the answer stands.

    Args:
        api: The API of the graph.
        identifier: The identifier as given.
        reading: The identifier as read (:py:func:`idtrack.reading.read_identifier`).
        to_release: The target release.
        to_database: The database of the targets, checked.
        from_database: The database named as the identifier's source, checked.
        inference: Allow inferred links.
        search: The search settings of the call.

    Returns:
        ConversionResult: The result.
    """
    undated = api._answer(identifier, reading, None, to_release, to_database, from_database, inference, search)
    if undated.read_at is None or undated.read_at.release is None:
        return undated
    read = int(undated.read_at.release)
    graph = api.graph
    meanings = [
        m
        for node in _nodes_read(api, reading.text, from_database, to_release)
        for m in graph.meanings(node)
        if from_database is None or ids.public_name(m.database) == from_database
    ]
    others = [m for m in meanings if read not in m.releases]
    return _with_other_meanings(api, undated, others, meanings, identifier, reading, to_release, to_database,
                                from_database, inference, search)  # fmt: skip


def _nodes_read(api: API, text: str, from_database: str | None, to_release: int) -> list[str]:
    """Return the nodes whose meanings are a string's.

    Those it is read as without a release, and the string itself as a name and as a synonym where the graph holds it
    so (a name of other releases that is a synonym today is both).
    """
    found, _ = api._read_where(text, None, from_database, to_release)
    nodes = [node for node, _how in found.taken]
    for node in (text, ids.SYNONYM_PREFIX + text):
        if node not in nodes and node in api.graph.nodes:
            nodes.append(node)
    return nodes


def _with_other_meanings(
    api: API,
    result: ConversionResult,
    others: list,
    meanings: list,
    identifier: str,
    reading: Reading,
    to_release: int,
    to_database: str,
    from_database: str | None,
    inference: bool,
    search: SearchSettings,
) -> ConversionResult:
    """List the meanings of a string that its answer does not rest on (*others*, of all its *meanings*).

    Each is read at the last of its releases at which no other meaning of the string holds (else at its last release).
    A meaning of the answer's own genes is no other meaning: one carried there only by genes of the answer (the record
    of another database that names the same gene, or the gene that carries a label without a record), or whose
    reading answers the answer's genes. The others are listed once per set of genes they answer, over the releases of
    every meaning that answers it (the records of two databases that named one other gene are one other reading).
    """
    if not others:
        return result
    graph = api.graph
    own = tuple(dict.fromkeys(c.gene for c in result.candidates if c.best))
    own_stable = {ids.split(gene)[0] for gene in own}
    listed = list(result.other_readings)
    seen = {(o.genes, o.releases) for o in listed}
    added: dict[tuple[str, ...], int] = {}  # genes: their place in `listed`
    # the string read at a release, once per release (the call's arguments); None: the search exceeded its budget
    answered: dict[int, ConversionResult | None] = {}
    unfollowed: dict[int, set[int]] = {}  # per release read, the releases of the meanings not followed there
    for meaning in sorted(others, key=lambda m: (min(int(r) for r in m.releases), m.database)):
        releases = tuple(sorted(int(r) for r in meaning.releases))
        # read where the meaning holds without the string's other meanings (else at its last release)
        alone = [r for r in releases if not any(r in o.releases for o in meanings if o is not meaning)]
        at = alone[-1] if alone else releases[-1]
        if meaning.key is not None:
            carriers = {ids.split(h.gene)[0] for h in graph.holders_of_key(meaning.key, at)}
        else:
            carriers = {meaning.gene} if meaning.gene else set()
        if carriers and carriers <= own_stable:
            continue  # the answer's own gene
        if at not in answered:
            # only its genes, its reading and its match are listed: the answer alone, without what lies beside it
            try:
                answered[at] = api._answer(
                    identifier, reading, at, to_release, to_database, from_database, inference, search, whole=False
                )
            except SearchBudgetExceededError:
                answered[at] = None  # another meaning never changes the answer: listed as not followed
        part = answered[at]
        if part is None:
            unfollowed.setdefault(at, set()).update(releases)
            continue
        genes = tuple(dict.fromkeys(c.gene for c in part.candidates if c.best))
        if (genes and genes == own) or (genes, releases) in seen:
            continue
        if genes in added:  # another meaning that answers the same genes: one reading over both's releases
            i = added[genes]
            union = tuple(sorted(set(listed[i].releases) | set(releases)))
            listed[i] = dataclasses.replace(listed[i], releases=union)
            continue
        added[genes] = len(listed)
        listed.append(
            OtherReading(part.graph_id or reading.text, part.match or "exact", "other_release", genes, releases)
        )
    for at in sorted(unfollowed):
        other = OtherReading(reading.text, "exact", "not_followed", (), tuple(sorted(unfollowed[at])))
        if other not in listed:
            listed.append(other)
    joined = dataclasses.replace(result, other_readings=tuple(listed))
    return _reworded(api, joined, reading, to_database, from_database, inference)


def _reworded(
    api: API,
    result: ConversionResult,
    reading: Reading,
    to_database: str,
    from_database: str | None,
    inference: bool,
) -> ConversionResult:
    """Give a result read at a range its change and its notes for the releases it was read at."""
    status_codes = [note.code for note in result.notes if note.code in STATUS_NOTE_CODES]
    return api._worded(result, reading.text, to_database, from_database, inference, status_codes)


def _tie_in_range(
    held: list[tuple[tuple[int, ...], ConversionResult]],
    releases: ReleaseRange,
    read: list[int],
) -> ConversionResult:
    """Join the results of the releases of a range whose answers differ into one: the tie of every answer.

    As within one release (:py:meth:`idtrack.engine.Track.convert`), the answer is of genes and the database asked for
    does not change it: the genes of every release's answer are the answer's genes (``answer_genes``, with the genes
    read they rest on), and a gene without an id in the database asked is no target beside genes that have one: where
    some releases' answers have targets, the genes that others answer without one are listed in ``no_target_genes``.
    The record's answer and the evidence rows are those of every release read, joined; the fields that describe the
    evidence of one best answer (``decided_by``, ``agreement``, the origins, the agreement of the readings, the
    relation of assemblies) are left empty, since the answers rest on different releases' evidence; ``fork`` is true
    where it is at one release. The notes of the status are kept for the joined result to be worded again.
    """
    results = [result for _, result in held]
    last = results[-1]
    joined_path, remaps = _join_paths(results)
    answering = [result for result in results if result.candidates]
    targeted = any(not result.no_target for result in answering)
    standing_in: set[str] = set()
    best: dict[tuple[str, str], Candidate] = {}
    others: dict[tuple[str, str], Candidate] = {}
    for index, result in enumerate(results):
        if targeted and result.no_target:
            standing_in.update(candidate.gene for candidate in result.candidates if candidate.best)
            continue
        remap = remaps[index]
        for candidate in result.candidates:
            candidate = dataclasses.replace(
                candidate,
                path=tuple(remap[i] for i in candidate.path),
                final_path=tuple(remap[i] for i in candidate.final_path),
            )
            key = (candidate.gene, candidate.target)
            if candidate.best:
                best.setdefault(key, candidate)
            else:
                others.setdefault(key, candidate)
    ordered_best = [best[key] for key in sorted(best)]
    read_of: dict[str, str] = {}
    for result in results:
        for gene in result.genes:
            entry = result.gene_read_of(gene)
            if entry is not None:
                read_of.setdefault(gene, entry)
    answer_genes = tuple(sorted(read_of))
    rest = [dataclasses.replace(candidate, best=False) for key, candidate in others.items() if key not in best]
    no_target = bool(answering) and not targeted
    if len(best) > 1 or len(answer_genes) > 1:
        status = "tie"
    elif best:
        status = "no_target" if no_target else "converted"
    else:
        status = last.status
    codes = []
    if status == "no_target":
        codes.append(Note.of("no_id_in_final_database"))
    if any("version_not_judged" in result.note_codes() for result in results):
        codes.append(Note.of("version_not_judged"))
    records = [result.record_answer for result in results if result.record_answer is not None]
    evidence: dict[Any, None] = {}
    for result in results:
        for row in result.evidence:
            evidence.setdefault(row, None)
    other_readings: dict[OtherReading, None] = {}
    for result in results:
        for other in result.other_readings:
            other_readings.setdefault(other, None)
    return dataclasses.replace(
        last,
        read_at=ReleaseRange(read[0], read[-1]),
        read_at_given=releases,
        read_at_fallback=False,
        from_databases=tuple(sorted(set().union(*(result.from_databases for result in results)))),
        final_database=next((r.final_database for r in reversed(answering) if not r.no_target), last.final_database),
        candidates=(*ordered_best, *rest),
        status=status,
        change=None,
        notes=tuple(codes),
        tie=status == "tie",
        decided_by=None,
        record_answer=tuple(sorted(set().union(*records))) if records else None,
        agreement=None,
        origins_for=(),
        origins_against=(),
        assembly_relation=None,
        fork=True if any(result.fork for result in results) else None,
        evidence=tuple(evidence),
        alternative_locus_genes=tuple(sorted(set().union(*(result.alternative_locus_genes for result in results)))),
        no_target=no_target and status != "tie",
        no_target_genes=tuple(sorted(standing_in.union(*(result.no_target_genes for result in results)))),
        answer_genes=answer_genes,
        answer_read=tuple(read_of[gene] for gene in answer_genes),
        other_readings=tuple(other_readings),
        path=joined_path,
    )


def _join_paths(results: Sequence[ConversionResult]) -> tuple[ExplainedPath, list[list[int]]]:
    """Join the explained paths of several results into one; return it and, per result, its steps' new indices."""
    nodes: dict[str, Any] = {}
    steps: dict[Any, int] = {}
    shared: dict[tuple[str, str], Any] = {}
    refused: dict[Any, None] = {}
    remaps: list[list[int]] = []
    for result in results:
        path = result.path
        remap: list[int] = []
        if path is not None:
            for node in path.nodes:
                nodes.setdefault(node.id, node)
            for step in path.steps:
                remap.append(steps.setdefault(step, len(steps)))
            for check in path.shared_identifiers:
                shared.setdefault((check.source, check.target), check)
            for step in path.refused:
                refused.setdefault(step, None)
        remaps.append(remap)
    joined = ExplainedPath(
        nodes=tuple(nodes.values()),
        steps=tuple(steps),
        shared_identifiers=tuple(shared[key] for key in sorted(shared)),
        refused=tuple(refused),
    )
    return joined, remaps


__all__ = [
    "DATABLE_YEARS",
    "DATE_COLUMNS",
    "KINDS",
    "SIGNIFICANCE",
    "band_of",
    "date_list",
    "date_rows",
    "kind_of",
    "read_at_range",
    "read_by_meanings",
    "releases_of",
]
