#!/usr/bin/env python3
"""Ask a graph a seeded sample of every kind of asking, and compare what two versions of the package answer.

Usage (from the root of the repository; ``ask`` runs with the version of the package that is importable)::

    python tools/sweep_conversions.py sample <graph> --out <sample.json> [--size <strings>] [--floor <strings>]
    python tools/sweep_conversions.py ask <graph> <sample.json> --out <folder> [--shard <i>/<n>] [--label <text>]
    python tools/sweep_conversions.py compare <sample.json> <folder of one version> <folder of the other> --out <folder>
    python tools/sweep_conversions.py states <graph> <sample.json> --out <folder> [--shard <i>/<n>]

The sweep is the check that a change of the package moves no answer it was not meant to move, and that no asking
ends in an error the package raised: it asks the same strings in every way a caller can, under two versions, and
compares the whole results. ``tools/README.md`` says when it is run.

- ``sample``: the strings of a graph by **kind** (:py:func:`strings_of`): Ensembl gene, transcript and protein ids,
  each with its version and without; the identifiers of each external database the graph holds, the names and the
  synonyms among them, each database a kind; and the strings whose form is that of another kind of identifier (a name
  that ends in a version-like suffix as a clone name does, one that ends in a numbered suffix as a name made unique
  does, one of digits only, one written like an Ensembl id, one that several databases hold). Of each kind
  ``--floor`` strings are drawn (all of a smaller kind) and the rest of ``--size`` in proportion to the kinds' sizes,
  seeded (:py:data:`SEED`). Each string gets, seeded by the string itself, a release at which the graph holds it
  (``given``), one at which it does not (``wrong``, where there is one) and an earlier target release (one of three
  releases that cut the graph's releases in four).
- ``ask``: every string of the sample (or of one shard of it), asked without a release, with its release given and
  with its wrong release; with inferred links and without; to the snapshot release and to its earlier target; in a
  batch of up to :py:data:`BATCH` strings (:py:meth:`idtrack.API.convert_many`, strings of one release and target
  together) and one at a time (:py:meth:`idtrack.API.convert`): up to 24 askings a string. Per asking one row: the
  status, the type of the error where the conversion raised one, the codes of the notes, how the string was
  matched, a digest of the whole result (:py:meth:`idtrack.results.ConversionResult.to_dict`; of an error, of its
  type alone, since its text may hold a measured time), and the seconds of a single call of at least
  :py:data:`SLOW_S`. Written to ``<folder>/shard_<i>_of_<n>.tsv.gz`` with a ``.json`` beside it that names the
  package asked (its version and commit, ``--label``) and the graph.
- ``compare``: the rows of two folders, asking by asking, written as tables under ``--out`` and summed up on
  standard output: ``counts.tsv`` (per kind and version, the askings by status); ``errors.tsv`` (per kind and
  version, the askings whose status is ``error`` by the error's type: an exceeded budget,
  :py:data:`BUDGET_ERRORS`, and a string the package refuses as input (:py:class:`idtrack.errors.InputError`: a
  name spelt like a missing value) apart from every other error, which is a fault of the package);
  ``differences.tsv`` (the askings whose digest differs between the versions, grouped by status and note codes on
  both sides, with examples); ``single_and_batch.tsv`` (per version, the askings that a batch answers otherwise
  than a single call, an item read as a copy of another item of its batch apart: the one rule by which an item's
  reading depends on its batch); ``slow.tsv`` (the single calls of at least :py:data:`SLOW_S` seconds). It exits
  with 1 where a version has a fault, 0 otherwise.
- ``states``: the measurement the default budget of a search rests on
  (:py:class:`idtrack.settings.SearchSettings`): every asking of the sample one at a time with a budget of
  :py:data:`STATES_BUDGET` states, so that a search the default would stop is counted whole, and for each the
  states of its largest search. An asking whose largest search is over the API's own budget is asked again with
  that budget, and what the budget does to it is kept: the answer (status, match, genes and targets) the same with
  every reading followed, the same with a reading beside it not followed, another answer, or the budget's error.
  Written to ``<folder>/states_<i>_of_<n>.json`` (the askings by the number of digits of their largest search's
  states, the largest, and what the default budget does) and ``.tsv.gz`` (one row per asking of at least
  :py:data:`STATES_ROW` states).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

#: The seed of the sample.
SEED = 20261208
#: The strings of a sample (``--size``), and the strings drawn of every kind before the rest is shared out.
SIZE, FLOOR = 60_000, 500
#: The strings of one batch at most.
BATCH = 1000
#: A single call of at least this many seconds is written with its seconds.
SLOW_S = 1.0
#: The types of the errors that say a conversion needed more than its budget (no fault of the package).
BUDGET_ERRORS = frozenset({"SearchBudgetExceededError"})
#: The budget of states ``states`` asks with, and the states from which an asking is written as a row.
STATES_BUDGET, STATES_ROW = 50_000_000, 1000
#: How a string is asked: without a release, with a release at which the graph holds it, with one at which not.
MODES = ("none", "given", "wrong")
#: The examples kept of each group of differences.
EXAMPLES = 5
COLUMNS = ("item", "mode", "inference", "to_release", "call", "status", "error", "notes", "match", "digest", "seconds")

_VERSION_LIKE = re.compile(r"^.+\.[0-9]+$")
_NUMBERED = re.compile(r"^.+[-_][0-9]+$")
_ENSEMBL = {"ensembl_gene": "gene id", "ensembl_transcript": "transcript id", "ensembl_translation": "protein id"}


def strings_of(graph: Any) -> dict[str, dict[str, str]]:
    """Return the strings of a graph by kind, each with a node of the graph that holds it.

    Args:
        graph: The graph.

    Returns:
        dict[str, dict[str, str]]: ``{kind: {string: node}}``. An Ensembl id is of the kind of its form with its
        version (the node) and without it (the first of its versions in the graph's order); an external identifier
        of the kind of every database that holds it (a synonym's database is named as the graph names it) and of
        every form of another kind of identifier it has.
    """
    from idtrack import ids

    pools: dict[str, dict[str, str]] = defaultdict(dict)
    for name in graph.nodes:
        node = str(name)
        kind = graph.node_type(node)
        if kind in _ENSEMBL:
            if node.endswith((f".{ids.VOID}", f".{ids.RETIRED}")):
                continue
            pools[f"{_ENSEMBL[kind]} with version"][node] = node
            pools[_ENSEMBL[kind]].setdefault(ids.split(node)[0], node)
        elif kind == ids.EXTERNAL:
            text = node[len(ids.SYNONYM_PREFIX) :] if node.startswith(ids.SYNONYM_PREFIX) else node
            databases = {str(d) for _other, connection in graph.xref_edges(node) for d in connection.databases}
            for database in databases:
                pools[f"database: {database}"].setdefault(text, node)
            forms = []
            if ids.STABLE_ID.match(text.split(ids.ID_VERSION_DELIMITER)[0]):
                forms.append("written like an Ensembl id")
            elif _VERSION_LIKE.match(text):
                forms.append("a version-like suffix")
            if _NUMBERED.match(text):
                forms.append("a numbered suffix")
            if text.isdigit():
                forms.append("digits only")
            if len({ids.public_name(d) for d in databases}) > 1:
                forms.append("held by several databases")
            for form in forms:
                pools[f"form: {form}"].setdefault(text, node)
    return dict(pools)


def shares(sizes: dict[str, int], size: int, floor: int) -> dict[str, int]:
    """Return how many strings are drawn of each kind: the floor of each, and the rest in proportion to what is left.

    Args:
        sizes: The strings of each kind.
        size: The strings of the sample.
        floor: The strings drawn of every kind first (all of a kind that has fewer).

    Returns:
        dict[str, int]: The strings drawn of each kind (the whole of a kind at most).
    """
    drawn = {kind: min(floor, count) for kind, count in sizes.items()}
    rest = max(0, size - sum(drawn.values()))
    left = {kind: sizes[kind] - drawn[kind] for kind in sizes}
    total = sum(left.values())
    if total:
        for kind in sizes:
            drawn[kind] += min(left[kind], rest * left[kind] // total)
    return drawn


def sample(api: Any, size: int = SIZE, floor: int = FLOOR, seed: int = SEED) -> dict[str, Any]:
    """Draw the sample of a graph: its strings by kind, and each string's releases.

    Args:
        api: An API over the graph.
        size: The strings of the sample (a string drawn under two kinds is one string).
        floor: The strings drawn of every kind before the rest is shared out.
        seed: The seed.

    Returns:
        dict[str, Any]: ``kinds`` (per kind its strings in the graph and those drawn), ``items`` (per string, sorted:
        ``string``, ``kinds``, ``given``, ``wrong``, ``earlier``), and what the sample was drawn from.
    """
    graph = api.graph
    releases = sorted(int(r) for r in api.releases())
    snapshot = int(graph.snapshot_release)
    earlier = sorted({releases[len(releases) * part // 4] for part in (1, 2, 3)} - {snapshot}) or [releases[0]]
    pools = strings_of(graph)
    drawn = shares({kind: len(pool) for kind, pool in pools.items()}, size, floor)
    kinds_of: dict[str, list[str]] = defaultdict(list)
    node_of: dict[str, str] = {}
    for kind in sorted(pools):
        rng = random.Random(f"{seed}:{kind}")  # noqa: S311 - a seeded sample, not a secret
        for string in rng.sample(sorted(pools[kind]), drawn[kind]):
            kinds_of[string].append(kind)
            node_of.setdefault(string, pools[kind][string])
    items = []
    for string in sorted(kinds_of):
        rng = random.Random(f"{seed}:{string}")  # noqa: S311 - a seeded sample, not a secret
        held = {r for first, last in graph.active_ranges(node_of[string]) for r in releases if first <= r <= last}
        apart = sorted(set(releases) - held)
        items.append(
            {
                "string": string,
                "kinds": kinds_of[string],
                "given": rng.choice(sorted(held)) if held else None,
                "wrong": rng.choice(apart) if apart else None,
                "earlier": rng.choice(earlier),
            }
        )
    record = graph.record
    return {
        "organism": str(graph.organism),
        "content_digest": None if record is None else record.content_digest,
        "snapshot_release": snapshot,
        "seed": seed,
        "size": size,
        "floor": floor,
        "kinds": {kind: {"strings": len(pools[kind]), "drawn": drawn[kind]} for kind in sorted(pools)},
        "items": items,
    }


def askings(
    items: list[tuple[int, dict[str, Any]]], snapshot: int
) -> Iterator[tuple[str, bool, int | None, int, list[int]]]:
    """Yield the batches of a sample's askings: ``(mode, inference, release, target release, items)``.

    The strings of one mode that share a release and a target are asked together, :py:data:`BATCH` at most.

    Args:
        items: The items asked, each with its number in the sample.
        snapshot: The graph's snapshot release.

    Yields:
        tuple: One batch.
    """
    for mode in MODES:
        for inference in (True, False):
            for target in ("snapshot", "earlier"):
                groups: dict[tuple[int, int], list[int]] = defaultdict(list)
                for number, item in items:
                    release = None if mode == "none" else item[mode]
                    if mode != "none" and release is None:
                        continue
                    groups[(release or 0, snapshot if target == "snapshot" else int(item["earlier"]))].append(number)
                for (release, to_release), members in sorted(groups.items()):
                    for start in range(0, len(members), BATCH):
                        yield mode, inference, release or None, to_release, members[start : start + BATCH]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _row_of(result: Any) -> tuple[str, str, str, str, str]:
    """Return what is kept of a result: status, error type, note codes, match and the digest of the whole result."""
    if result.status == "error":
        kind = "" if result.error is None else str(result.error.type)
        return "error", kind, "", "", _digest(f"error:{kind}")
    text = json.dumps(result.to_dict(), sort_keys=True, allow_nan=False, default=str)
    return str(result.status), "", ",".join(result.note_codes()), str(result.match or ""), _digest(text)


def ask(api: Any, drawn: dict[str, Any], out: Path, shard: tuple[int, int] = (0, 1), label: str = "") -> dict[str, Any]:
    """Ask the strings of a sample's shard in every way and write one row per asking.

    Args:
        api: An API over the sample's graph.
        drawn: The sample (:py:func:`sample`).
        out: The folder of the rows.
        shard: ``(i, n)``: the strings whose number in the sample is ``i`` modulo ``n``.
        label: A name of the package asked, kept beside the rows.

    Returns:
        dict[str, Any]: What was asked: the package, the graph, the shard, the rows and the seconds.

    Raises:
        SystemExit: If the graph is not the sample's.
    """
    import idtrack
    from idtrack._version import package_commit

    record = api.graph.record
    if drawn["content_digest"] is not None and (record is None or record.content_digest != drawn["content_digest"]):
        raise SystemExit("sweep_conversions: the sample was drawn from another graph (its content digest differs)")
    index, parts = shard
    items = [(number, item) for number, item in enumerate(drawn["items"]) if number % parts == index]
    out.mkdir(parents=True, exist_ok=True)
    name = f"shard_{index}_of_{parts}"
    started, rows = time.perf_counter(), 0
    with gzip.open(out / f"{name}.tsv.gz", "wt", encoding="utf-8", newline="") as handle:
        table = csv.writer(handle, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        table.writerow(COLUMNS)
        for mode, inference, release, to_release, members in askings(items, int(drawn["snapshot_release"])):
            strings = [drawn["items"][number]["string"] for number in members]
            arguments = {"from_release": release, "to_release": to_release, "inference": inference}
            head = (mode, int(inference), to_release)
            for number, result in zip(members, api.convert_many(strings, **arguments), strict=True):
                table.writerow((number, *head, "batch", *_row_of(result), ""))
            for number, string in zip(members, strings, strict=True):
                clock = time.perf_counter()
                try:
                    kept = _row_of(api.convert(string, **arguments))
                except Exception as error:  # noqa: BLE001 - the error raised is the asking's row
                    kept = ("error", type(error).__name__, "", "", _digest(f"error:{type(error).__name__}"))
                seconds = time.perf_counter() - clock
                table.writerow((number, *head, "single", *kept, f"{seconds:.1f}" if seconds >= SLOW_S else ""))
            rows += 2 * len(members)
    asked = {
        "label": label,
        "idtrack": idtrack.__version__,
        "commit": package_commit(),
        "organism": drawn["organism"],
        "content_digest": drawn["content_digest"],
        "shard": [index, parts],
        "strings": len(items),
        "rows": rows,
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / f"{name}.json").write_text(json.dumps(asked, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return asked


def _under(api: Any, string: str, arguments: dict[str, Any], budget: int) -> tuple[Any, bool]:
    """Return an asking's answer under a budget (or its error's type) and whether a reading was not followed."""
    try:
        result = api.convert(string, budget_states=budget, **arguments)
    except Exception as error:  # noqa: BLE001 - the error raised is the asking's outcome
        return type(error).__name__, False
    answer = (result.status, result.match, tuple(result.genes), tuple(result.targets()))
    return answer, "other_reading_not_followed" in result.note_codes()


def states(api: Any, drawn: dict[str, Any], out: Path, shard: tuple[int, int] = (0, 1)) -> dict[str, Any]:
    """Count the states of the largest search of every asking of a sample's shard, each asked alone.

    Args:
        api: An API over the sample's graph; its own budget of states is the one judged.
        drawn: The sample (:py:func:`sample`).
        out: The folder of the counts and the rows.
        shard: ``(i, n)``: the strings whose number in the sample is ``i`` modulo ``n``.

    Returns:
        dict[str, Any]: The askings by the digits of their largest search's states (``digits``), the largest
        (``largest``), and, for the askings over the API's budget, what the budget does (``beyond``).
    """
    from idtrack.engine import track

    index, parts = shard
    items = [(number, item) for number, item in enumerate(drawn["items"]) if number % parts == index]
    default = int(api.search.budget_states)
    digits: Counter[int] = Counter()
    beyond: Counter[str] = Counter()
    made: list[Any] = []
    searching = track._Search  # noqa: SLF001 - the engine's count of states, which no result carries
    kept = searching.__init__

    def counted(self: Any, *given: Any, **named: Any) -> None:
        kept(self, *given, **named)
        made.append(self)

    out.mkdir(parents=True, exist_ok=True)
    name = f"states_{index}_of_{parts}"
    asked, largest, started = 0, 0, time.perf_counter()
    searching.__init__ = counted  # type: ignore[method-assign]
    try:
        with gzip.open(out / f"{name}.tsv.gz", "wt", encoding="utf-8", newline="") as handle:
            table = csv.writer(handle, delimiter="\t", lineterminator="\n")
            table.writerow(("item", "string", "mode", "release", "inference", "to_release", "outcome", "states",
                            "searches", "seconds", "under_the_default_budget"))  # fmt: skip
            for mode, inference, release, to_release, members in askings(items, int(drawn["snapshot_release"])):
                arguments = {"from_release": release, "to_release": to_release, "inference": inference}
                for number in members:
                    string = drawn["items"][number]["string"]
                    made.clear()
                    clock = time.perf_counter()
                    whole, _ = _under(api, string, arguments, STATES_BUDGET)
                    seconds = time.perf_counter() - clock
                    count, searches = max((search.states for search in made), default=0), len(made)
                    asked, largest = asked + 1, max(largest, count)
                    digits[len(str(count)) if count else 0] += 1
                    judged = ""
                    if count > default:
                        found, stopped = _under(api, string, arguments, default)
                        if isinstance(found, str):
                            judged = f"error: {found}"
                        elif found != whole:
                            judged = "another answer"
                        else:
                            judged = "the answer, a reading not followed" if stopped else "the answer"
                        beyond[judged] += 1
                    if count >= STATES_ROW or isinstance(whole, str):
                        outcome = f"error: {whole}" if isinstance(whole, str) else whole[0]
                        table.writerow((number, string, mode, release or "", int(inference), to_release, outcome, count,
                                        searches, f"{seconds:.2f}", judged))  # fmt: skip
    finally:
        searching.__init__ = kept  # type: ignore[method-assign]
    counts = {
        "organism": drawn["organism"],
        "content_digest": drawn["content_digest"],
        "shard": [index, parts],
        "budget_states": default,
        "askings": asked,
        "digits": {str(size): digits[size] for size in sorted(digits)},
        "largest": largest,
        "beyond": dict(sorted(beyond.items())),
        "seconds": round(time.perf_counter() - started, 1),
    }
    (out / f"{name}.json").write_text(json.dumps(counts, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return counts


def error_class(name: str) -> str:
    """Return what an error's type says: ``budget``, ``refused`` (an input the package refuses) or ``fault``.

    Args:
        name: The name of the error's type.

    Returns:
        str: The class.
    """
    from idtrack import errors

    if name in BUDGET_ERRORS:
        return "budget"
    kind = getattr(errors, name, None)
    return "refused" if isinstance(kind, type) and issubclass(kind, errors.InputError) else "fault"


def _rows(path: Path) -> Iterator[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t")


def _asking(row: dict[str, str]) -> tuple[int, str, str, str]:
    return int(row["item"]), row["mode"], row["inference"], row["to_release"]


def compare(drawn: dict[str, Any], one: Path, other: Path, out: Path) -> int:
    """Compare the rows of two folders asking by asking and write the tables of the comparison.

    Args:
        drawn: The sample both were asked.
        one: The folder of the rows of one version.
        other: The folder of the rows of the other version.
        out: The folder of the tables.

    Returns:
        int: The kinds of error, of either version, that are faults (neither a budget nor a refused input).

    Raises:
        SystemExit: If the folders do not hold the same shards.
    """
    items = drawn["items"]
    names = sorted(p.name for p in one.glob("shard_*.tsv.gz"))
    if not names or names != sorted(p.name for p in other.glob("shard_*.tsv.gz")):
        raise SystemExit("sweep_conversions: the two folders do not hold the same shards")
    labels = []
    for folder in (one, other):
        asked = json.loads((folder / names[0].replace(".tsv.gz", ".json")).read_text(encoding="utf-8"))
        labels.append(asked["label"] or str(asked["commit"])[:7] or folder.name)
    counts: Counter[tuple[str, str, str]] = Counter()
    errors: Counter[tuple[str, str, str, str, str]] = Counter()
    apart: Counter[tuple[str, str, str]] = Counter()
    slow: list[tuple[str, ...]] = []
    differ: Counter[tuple[str, ...]] = Counter()
    shown: dict[tuple[str, ...], list[str]] = defaultdict(list)
    askings_compared = 0
    for name in names:
        sides: list[dict[tuple[int, str, str, str, str], dict[str, str]]] = []
        for label, folder in zip(labels, (one, other), strict=True):
            side = {(*_asking(row), row["call"]): row for row in _rows(folder / name)}
            sides.append(side)
            for (number, mode, inference, to_release, call), row in side.items():
                item = items[number]
                said = (
                    f"{item['string']} ({mode} {item.get(mode) or ''}, inference {inference}, to {to_release}, {call})"
                )
                for kind in item["kinds"]:
                    counts[(kind, label, row["status"])] += 1
                    if row["status"] == "error":
                        errors[(kind, label, error_class(row["error"]), row["error"], mode)] += 1
                if row["status"] == "error" and len(shown[("error", label, row["error"])]) < EXAMPLES:
                    shown[("error", label, row["error"])].append(said)
                if row["seconds"]:
                    slow.append((label, item["string"], mode, inference, to_release, row["status"], row["seconds"]))
                if call == "batch":
                    single = side.get((number, mode, inference, to_release, "single"))
                    if single is not None and single["digest"] != row["digest"]:
                        copy = "copy" if row["match"].startswith("copy") else "no copy"
                        apart[(label, copy, f"{single['status']} | {row['status']}")] += 1
                        if len(shown[("apart", label, copy)]) < EXAMPLES:
                            shown[("apart", label, copy)].append(said)
        first, second = sides
        if first.keys() != second.keys():
            raise SystemExit(f"sweep_conversions: {name} does not hold the same askings in the two folders")
        askings_compared += len(first)
        for key, row in first.items():
            against = second[key]
            if row["digest"] == against["digest"]:
                continue
            item = items[key[0]]
            group = (row["status"], against["status"], row["error"], against["error"], row["notes"], against["notes"])
            differ[group] += 1
            if len(shown[group]) < EXAMPLES:
                mode = key[1]
                shown[group].append(
                    f"{item['string']} ({mode} {item.get(mode) or ''}, inference {key[2]}, to {key[3]}, {key[4]})"
                )
    out.mkdir(parents=True, exist_ok=True)
    organism = drawn["organism"]

    def write(name: str, header: tuple[str, ...], rows: list[tuple[Any, ...]]) -> None:
        with open(out / name, "w", encoding="utf-8", newline="") as handle:
            table = csv.writer(handle, delimiter="\t", lineterminator="\n")
            table.writerow(("organism", *header))
            table.writerows((organism, *row) for row in rows)

    write("counts.tsv", ("kind", "version", "status", "askings"), [(*k, n) for k, n in sorted(counts.items())])
    write(
        "errors.tsv",
        ("kind", "version", "budget, refused or fault", "error", "mode", "askings"),
        [(*k, n) for k, n in sorted(errors.items())],
    )
    write(
        "differences.tsv",
        (f"status {labels[0]}", f"status {labels[1]}", f"error {labels[0]}", f"error {labels[1]}",
         f"notes {labels[0]}", f"notes {labels[1]}", "askings", "examples"),
        [(*k, n, "; ".join(shown[k])) for k, n in sorted(differ.items(), key=lambda kv: (-kv[1], kv[0]))],
    )  # fmt: skip
    write(
        "single_and_batch.tsv",
        ("version", "copy of another item", "status single | batch", "askings", "examples"),
        [(*k, n, "; ".join(shown[("apart", k[0], k[1])])) for k, n in sorted(apart.items())],
    )
    write("slow.tsv", ("version", "string", "mode", "inference", "to_release", "status", "seconds"), sorted(slow))
    faults = 0
    print(f"{organism}: {askings_compared:,} askings compared between {labels[0]} and {labels[1]}")
    for label in labels:
        by_status = Counter({s: sum(n for (_k, v, status), n in counts.items() if v == label and status == s)
                             for s in {status for _k, _v, status in counts}})  # fmt: skip
        kinds = sorted({(budget, error) for _k, v, budget, error, _m in errors if v == label})
        print(f"  {label}: by status (a string of two kinds counted under each) {dict(sorted(by_status.items()))}")
        for budget, error in kinds:
            print(f"    {budget}: {error}; examples: {'; '.join(shown[('error', label, error)])}")
            faults += budget == "fault"
    print(f"  differences between the versions: {sum(differ.values()):,} askings in {len(differ)} groups")
    for both, count in sorted(differ.items(), key=lambda kv: (-kv[1], kv[0]))[:20]:
        print(f"    {count:,}: {both[0]} -> {both[1]} | errors {both[2] or '-'} -> {both[3] or '-'} | notes "
              f"{both[4] or '-'} -> {both[5] or '-'} | {shown[both][0]}")  # fmt: skip
    odd = sum(n for (_label, copy, _statuses), n in apart.items() if copy == "no copy")
    print(f"  a batch answers otherwise than a single call: {sum(apart.values()):,} askings, {odd:,} of them no copy")
    return faults


def main(argv: list[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: The arguments (default: the command line's).

    Returns:
        int: 0, or 1 where ``compare`` finds a fault (an error that is neither a budget nor a refused input).
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    modes = parser.add_subparsers(dest="mode", required=True)
    sampled = modes.add_parser("sample", help="draw the sample of a graph")
    sampled.add_argument("graph")
    sampled.add_argument("--out", type=Path, required=True)
    sampled.add_argument("--size", type=int, default=SIZE)
    sampled.add_argument("--floor", type=int, default=FLOOR)
    sampled.add_argument("--seed", type=int, default=SEED)
    asked = modes.add_parser("ask", help="ask the strings of a sample with the importable package")
    asked.add_argument("graph")
    asked.add_argument("sample", type=Path)
    asked.add_argument("--out", type=Path, required=True)
    asked.add_argument("--shard", default="0/1")
    asked.add_argument("--label", default="")
    compared = modes.add_parser("compare", help="compare the rows of two versions")
    compared.add_argument("sample", type=Path)
    compared.add_argument("one", type=Path)
    compared.add_argument("other", type=Path)
    compared.add_argument("--out", type=Path, required=True)
    counted = modes.add_parser("states", help="count the states of every asking's largest search")
    counted.add_argument("graph")
    counted.add_argument("sample", type=Path)
    counted.add_argument("--out", type=Path, required=True)
    counted.add_argument("--shard", default="0/1")
    arguments = parser.parse_args(argv)
    if arguments.mode == "compare":
        drawn = json.loads(arguments.sample.read_text(encoding="utf-8"))
        return 1 if compare(drawn, arguments.one, arguments.other, arguments.out) else 0
    import idtrack

    api = idtrack.API.load(arguments.graph)
    if arguments.mode == "sample":
        drawn = sample(api, arguments.size, arguments.floor, arguments.seed)
        arguments.out.parent.mkdir(parents=True, exist_ok=True)
        arguments.out.write_text(json.dumps(drawn, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{drawn['organism']}: {len(drawn['items']):,} strings of {len(drawn['kinds'])} kinds")
        return 0
    index, parts = (int(part) for part in arguments.shard.split("/"))
    if arguments.mode == "states":
        found = states(api, json.loads(arguments.sample.read_text(encoding="utf-8")), arguments.out, (index, parts))
        print(json.dumps(found, sort_keys=True))
        return 0
    done = ask(
        api, json.loads(arguments.sample.read_text(encoding="utf-8")), arguments.out, (index, parts), arguments.label
    )
    print(json.dumps(done, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
