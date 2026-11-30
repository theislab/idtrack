#!/usr/bin/env python3

# Kemal Inecik
# k.inecik@gmail.com

"""The command line of IDTrack: ``idtrack <command>`` (or ``python -m idtrack <command>``).

Each command is a thin layer over the API and gives its answers:

* ``idtrack fetch``: fetch a released graph by name into the repository, checked by its content digest
  (:py:func:`idtrack.catalogue.fetch`);
* ``idtrack graphs``: the released graphs this version lists and what the repository holds;
* ``idtrack build``: build the graph of an organism and a snapshot release (:py:meth:`idtrack.API.build`);
* ``idtrack verify``: check a graph file: its format and record, its content against the digest it records and,
  with the tables it was built from, the self-tests of :py:class:`idtrack.checks.GraphChecks`;
* ``idtrack info``: what a graph holds (:py:meth:`idtrack.API.describe`);
* ``idtrack convert``: convert identifiers, of the command line or of a file (:py:meth:`idtrack.API.convert_many`),
  into a table of the standard columns with its provenance (:py:mod:`idtrack.output`);
* ``idtrack harmonize``: convert and merge ``.h5ad`` datasets (:py:class:`idtrack.harmonize.HarmonizeFeatures`);
* ``idtrack date``, ``idtrack join``, ``idtrack crosswalk``, ``idtrack vocab``: dating a list, joining two lists, the
  table of a whole release, a dataset mapped onto a vocabulary;
* ``idtrack releases``: the month Ensembl published each release (:py:mod:`idtrack.releases`).

Every command that takes a graph takes its name (:py:mod:`idtrack.catalogue`: a file, an organism,
``<organism>@<release>`` or a content digest), resolved in the repository (``-r``; else ``IDTRACK_REPOSITORY``; else
``idtrack_cache``).

**Exit status** (:py:data:`EXIT_STATUSES`): 0 the command did its work; 1 an error of IDTrack (printed as
``idtrack: error: <message>``), a check that does not hold, or a command this version does not offer yet; 2 a command
line that cannot be parsed; 3 the input was read but too little of it was found (below ``--min-found``); 4 a
condition the caller set to stop a pipeline holds (``--fail-on-tie``, ``--max-unresolved``).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import gzip
import importlib.util
import inspect
import io
import json
import os
import re
import shlex
import sys
import time
from collections import Counter
from typing import Any

from idtrack import __version__

#: The exit statuses of the command line: status to meaning.
EXIT_STATUSES: dict[int, str] = {
    0: "The command did its work.",
    1: (
        "An error of IDTrack (printed as `idtrack: error: <message>`), a check that does not hold, or a command this "
        "version does not offer yet."
    ),
    2: "The command line cannot be parsed.",
    3: "The input was read, but fewer of its distinct identifiers were found than --min-found asks.",
    4: "A condition set to stop a pipeline holds: a tie with --fail-on-tie, more unresolved rows than --max-unresolved.",
}

#: The share of an input's distinct identifiers that ``idtrack convert`` must find (``--min-found``); below it the
#: exit status is 3. Half: a file read in the wrong way finds almost nothing (a line of a 10x feature file taken as one
#: identifier finds none), while a list written at an old release still finds most of its identifiers in a graph that
#: holds every release.
MIN_FOUND = 0.5

#: The self-tests that ``idtrack verify --tables`` runs: the checks of :py:class:`idtrack.checks.GraphChecks` that
#: compare the whole graph with its tables or with itself. ``is_final_external_conversion_robust`` (it converts the
#: genes of a release to a database) and the conversion runs (``history_...``) are left to Python.
SELF_CHECKS: tuple[str, ...] = (
    "is_id_functions_consistent_ensembl",
    "is_id_functions_consistent_ensembl_2",
    "is_id_functions_consistent_external",
    "is_range_functions_robust",
    "is_base_is_range_correct",
    "is_combined_summary_complete",
    "is_edge_with_same_nts_only_at_backbone_nodes",
    "is_node_consistency_robust",
)

_DESCRIPTION = (
    "IDTrack converts gene identifiers (Ensembl ids, symbols and the ids of external databases) across Ensembl "
    "releases, genome assemblies and databases, with a graph of an organism's identifier history built from "
    "Ensembl's tables. Fetch a released graph once (`idtrack fetch human`; or build one: `idtrack build`), then "
    "convert with it (`idtrack convert human ...`), which needs no network."
)

_EPILOG = f"""\
how to start:
  idtrack fetch human
  idtrack info human
  idtrack convert human TP53 BRCA1 --to-database "HGNC Symbol"
  idtrack convert human -f features.tsv.gz -o converted.tsv

A graph is named by a file, an organism (human), <organism>@<release> (human@115) or the start of its content digest,
in the repository (-r; else IDTRACK_REPOSITORY; else idtrack_cache). Each command has its own help
(`idtrack <command> --help`).

idtrack {__version__}
documentation: https://idtrack.readthedocs.io/"""

_GRAPH_HELP = (
    "The graph: a file, an organism (human, homo_sapiens, ...), <organism>@<release> or the first 12 or more characters "
    "of its content digest, in the repository."
)

#: The feature type of a 10x feature file's genes (the third column of ``features.tsv``, as 10x Genomics writes it):
#: the rows of other types (antibody capture, CRISPR guide capture, ...) are not genes and are set apart.
TENX_GENE_TYPE = "Gene Expression"

#: The share of a column's values that must have one form for the column to be of that form (a column of Ensembl
#: ids, a column of numbers): nine in ten, so that a few foreign rows (spike-ins, a control) do not hide the column.
_FORM_SHARE = 0.9


# ----------------------------------------------------------------------------------------------------------------------
# The parser


def _repository_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-r",
        "--repository",
        help="The folder of graph files (default: the environment variable IDTRACK_REPOSITORY, else idtrack_cache).",
    )


def _build_parser() -> argparse.ArgumentParser:
    """Return the argument parser of the command line."""
    parser = argparse.ArgumentParser(
        prog="idtrack",
        description=_DESCRIPTION,
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-v",
        "--version",
        action="version",
        version=f"idtrack {__version__}",
        help="Show the package version and exit.",
    )
    commands = parser.add_subparsers(dest="command", title="commands", metavar="<command>")

    fetch = commands.add_parser(
        "fetch",
        help="Fetch a released graph into the repository, checked by its content digest.",
        description=(
            "Fetch a released graph of this version's catalogue into the repository (made if missing): by organism, "
            "at a release, by digest, or every graph (--all). The file is downloaded under a temporary name, its "
            "content digest is computed and, only when it is the catalogue's, the file takes its name. A graph the "
            "repository holds already is checked and kept. --from fetches from a mirror (a folder or an address) "
            "instead of the release's assets; the digest still decides."
        ),
    )
    fetch.add_argument("graph", nargs="?", help="The organism, or <organism>@<release> (human, human@115).")
    fetch.add_argument("--digest", help="The content digest of the graph (its first 12 or more characters).")
    fetch.add_argument("--all", action="store_true", help="Fetch every graph of the catalogue.")
    fetch.add_argument("--from", dest="source", help="A mirror: a folder, or the address of a folder of graph files.")
    _repository_option(fetch)

    graphs = commands.add_parser(
        "graphs",
        help="List the released graphs this version lists and what the repository holds.",
        description=(
            "List the released graphs of this version's catalogue and the graph files of the repository, one "
            "tab-separated line each: name, releases, graph format, content digest (its first 12 characters; a name "
            "of the graph), size in MB, and state: present, absent, other_graph (a file under the released name that "
            "records another digest), not_readable (a format this version does not read) or not_listed (a graph of "
            "the repository the catalogue does not list). Reads the files' records; no network."
        ),
    )
    graphs.add_argument("--json", action="store_true", help="Print the list as JSON, with full digests and paths.")
    _repository_option(graphs)

    build = commands.add_parser(
        "build",
        help="Build the graph of an organism and a snapshot release from Ensembl's tables.",
        description=(
            "Build the graph of an organism and a snapshot release from Ensembl's tables (downloaded into the "
            "repository; tables already there are not downloaded again), write its file into the repository and "
            "print the file's path. If the repository holds the file of this graph, it is loaded and checked instead "
            "(unless --rebuild). Progress is logged to standard error."
        ),
    )
    build.add_argument(
        "organism", help="The organism: homo_sapiens, mus_musculus, sus_scrofa, ... or human, mouse, pig."
    )
    build.add_argument("snapshot_release", type=int, help="The last Ensembl release of the graph (e.g. 115).")
    _repository_option(build)
    build.add_argument("--first-release", type=int, help="The first release of the graph (default: the organism's).")
    build.add_argument("--rebuild", action="store_true", help="Build even if the graph file exists, and replace it.")
    build.add_argument("-q", "--quiet", action="store_true", help="Log warnings and errors only.")

    verify = commands.add_parser(
        "verify",
        help="Check a graph: format, record, content digest and, with its tables, the self-tests.",
        description=(
            "Check a graph file: that this version of IDTrack reads its format and that its record is valid for the "
            "organism table of this version, and that its content gives the digest the file records (and, for a "
            "released graph, the catalogue's). With --tables, the self-tests also compare the graph with the tables "
            "of that folder (the repository the graph was built in; a table it lacks is downloaded). The exit status "
            "is 0 when everything holds."
        ),
    )
    verify.add_argument("graph", help=_GRAPH_HELP)
    verify.add_argument("--tables", help="The folder of the tables the graph was built from (a build's repository).")
    _repository_option(verify)

    info = commands.add_parser(
        "info",
        help="Show what a graph holds.",
        description="Show what a graph holds: organism, releases, assemblies, databases and what built it.",
    )
    info.add_argument("graph", help=_GRAPH_HELP)
    info.add_argument("--json", action="store_true", help="Print the description as JSON.")
    _repository_option(info)

    convert = commands.add_parser(
        "convert",
        help="Convert identifiers into a table of the standard columns with its provenance.",
        description=(
            "Convert identifiers, of the command line and of a file, to the graph's snapshot release unless "
            "--to-release says otherwise, and write one row per identifier with the standard columns (query, "
            "read_as, match, read_at, status, gene, target, symbol, route, change, class, record_answer, candidates, "
            "notes, note), after "
            "comment lines of provenance (version, graph and digest, command, options, time). A file is read by its "
            "form: a 10x feature file (its gene ids are converted, its symbols kept beside them; rows of another "
            "feature type are set apart), a delimited table with or without a header (the column of Ensembl ids, "
            "else of names; --column chooses), or one identifier per line; gzip is read by its content. An "
            "identifier that cannot be converted is a row with its status. Exit status 3 when fewer distinct "
            "identifiers are found than --min-found asks; 4 for --fail-on-tie and --max-unresolved."
        ),
    )
    convert.add_argument("graph", help=_GRAPH_HELP)
    convert.add_argument("identifiers", nargs="*", help="The identifiers.")
    convert.add_argument("-f", "--file", help="A file of identifiers (- for standard input).")
    convert.add_argument(
        "--column", help="The column of the file to convert: its header's name or its number (1, 2, ...)."
    )
    convert.add_argument(
        "--from-release",
        help="The release the identifiers are read at (a release, a range A-B, or infer: dated from the list).",
    )
    convert.add_argument("--from-year", help="The year (or year-month) the list was written, as the reading time.")
    convert.add_argument("--to-release", type=int, help="The target release (default: the graph's snapshot).")
    convert.add_argument(
        "--to-database", help="The database of the targets, e.g. 'HGNC Symbol' (default: Ensembl gene ids)."
    )
    convert.add_argument("--from-database", help="The external database the identifiers are ids of.")
    convert.add_argument(
        "--all", action="store_true", help="Write every candidate's gene and target (in rank order), not only the best."
    )
    convert.add_argument(
        "--no-inference",
        action="store_true",
        help="Follow Ensembl's record only, without IDTrack's inferred links.",
    )
    convert.add_argument(
        "--format", choices=("tsv", "json", "xlsx"), default="tsv", help="The output's format (default: tsv)."
    )
    convert.add_argument("-o", "--out", help="The file to write (default: standard output; xlsx needs a file).")
    convert.add_argument("--explain", action="store_true", help="Add every candidate's path (with --format json).")
    convert.add_argument(
        "--min-found",
        type=float,
        default=MIN_FOUND,
        help=f"The share of distinct identifiers that must be found, else exit status 3 (default {MIN_FOUND}).",
    )
    convert.add_argument("--fail-on-tie", action="store_true", help="Exit with status 4 when a row is a tie.")
    convert.add_argument(
        "--max-unresolved", type=int, help="Exit with status 4 when more than this many rows are unresolved."
    )
    _repository_option(convert)

    date = commands.add_parser(
        "date",
        help="Date a gene list: the releases its identifiers fit.",
        description="Date a gene list from its identifiers: the range of releases it was written at, and what that rests on.",
    )
    date.add_argument("graph", help=_GRAPH_HELP)
    date.add_argument("file", help="The list (any form `idtrack convert` reads).")
    date.add_argument("--column", help="The column of the file to date.")
    date.add_argument("--format", choices=("text", "json"), default="text", help="The output's format.")
    _repository_option(date)

    join = commands.add_parser(
        "join",
        help="Join two gene lists through identifier history, with a report.",
        description="Join two gene lists, each read at its own date, at one target release, with a table and a report.",
    )
    join.add_argument("graph", help=_GRAPH_HELP)
    join.add_argument("a", help="The first list (a file, or a 10x matrix folder).")
    join.add_argument("b", help="The second list.")
    join.add_argument("--to-release", type=int, help="The target release (default: the graph's snapshot).")
    join.add_argument("--to-database", help="The database of the symbols shown (e.g. 'HGNC Symbol').")
    join.add_argument("--counts-a", help="A 10x matrix folder giving counts per feature of the first list.")
    join.add_argument("--counts-b", help="A 10x matrix folder giving counts per feature of the second list.")
    join.add_argument("--table", help="Write the table of every feature here (TSV).")
    join.add_argument("--report", help="Write the one-page report here (HTML).")
    join.add_argument("--format", choices=("text", "json"), default="text", help="The summary's format.")
    _repository_option(join)

    crosswalk = commands.add_parser(
        "crosswalk",
        help="The table of every gene id of one release at another.",
        description="Write every gene id of release FROM that is not at TO (every id with --all-ids), with its class at TO.",
    )
    crosswalk.add_argument("graph", help=_GRAPH_HELP)
    crosswalk.add_argument("from_release", type=int, help="The release of the old ids.")
    crosswalk.add_argument("to_release", type=int, help="The release they are carried to.")
    crosswalk.add_argument("--all-ids", action="store_true", help="Every gene id of FROM, not only those not at TO.")
    crosswalk.add_argument("--out", help="The file to write (.tsv; .parquet with pyarrow).")
    _repository_option(crosswalk)

    harmonize = commands.add_parser(
        "harmonize",
        help="Convert and merge .h5ad datasets to one release and database.",
        description=(
            "Convert the features of each .h5ad dataset to the target release (idtrack.harmonize.HarmonizeFeatures) "
            "and merge the datasets into one .h5ad file. Each dataset is named by its file's name without the "
            "extension. The conversions are cached per dataset in --cache."
        ),
    )
    harmonize.add_argument("graph", help=_GRAPH_HELP)
    harmonize.add_argument("inputs", nargs="+", help="The .h5ad files.")
    harmonize.add_argument("--out", required=True, help="The merged .h5ad file to write.")
    harmonize.add_argument("--to-release", type=int, help="The target release (default: the graph's snapshot).")
    harmonize.add_argument("--to-database", help="The database of the feature names (default: the organism's symbols).")
    harmonize.add_argument(
        "--from-release",
        action="append",
        default=[],
        metavar="NAME=RELEASE",
        help="The release a dataset was annotated with (repeat per dataset; infer: dated from its features).",
    )
    harmonize.add_argument("--merge", choices=("flag", "sum"), default="flag", help="Several features on one gene.")
    harmonize.add_argument(
        "--features", choices=("union", "intersect"), default="union", help="Which features to keep."
    )
    harmonize.add_argument("--cache", help="The folder of the conversions' cache (default: <repository>/harmonize).")
    _repository_option(harmonize)

    vocab = commands.add_parser(
        "vocab",
        help="Map a dataset's features onto a fixed vocabulary.",
        description="Map a dataset's features onto the tokens of a vocabulary, each read at its own release.",
    )
    vocab.add_argument("graph", help=_GRAPH_HELP)
    vocab.add_argument("features", help="The dataset's features (any form `idtrack convert` reads).")
    vocab.add_argument("vocabulary", help="The vocabulary's tokens (a list of gene ids or symbols).")
    vocab.add_argument("--from-release", help="The release the features are read at (or infer).")
    vocab.add_argument("--vocabulary-release", help="The release the tokens are read at (or infer).")
    vocab.add_argument("--ties", choices=("none", "split", "each"), default="none", help="What a tie feeds.")
    vocab.add_argument("--out", help="Write the table of every feature here (TSV).")
    vocab.add_argument("--card", help="Write the vocabulary's card here (JSON).")
    _repository_option(vocab)

    releases = commands.add_parser(
        "releases",
        help="Show the month Ensembl published each release.",
        description=(
            "Show the month and the year Ensembl published each release, as Ensembl states them (no day), from the "
            "table that ships with IDTrack; no network. Without a graph, every release of the table: one "
            "tab-separated line each, the release and the month. With one, the releases of the graph and the assembly "
            "that serves each; a release the table does not date has an empty month."
        ),
    )
    releases.add_argument("graph", nargs="?", help="A graph (optional).")
    releases.add_argument("--year", help="The releases in use for a list written in this year.")
    releases.add_argument("--json", action="store_true", help="Print the dates as a JSON list.")
    _repository_option(releases)
    return parser


# ----------------------------------------------------------------------------------------------------------------------
# What a command needs that this version may not have


class _NotOffered(Exception):
    """A command, or an option of one, needs a part of IDTrack this version does not have."""


def _needs(what: str, available: bool) -> None:
    """Stop a command whose function is not part of this version, saying so plainly (exit status 1)."""
    if not available:
        raise _NotOffered(f"this version of IDTrack does not offer it yet: it needs {what}")


def _module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _api_has(name: str) -> bool:
    from idtrack import API

    return hasattr(API, name)


def _open(args: argparse.Namespace) -> Any:
    """Return the API over the graph a command names."""
    from idtrack import API

    return API.open(args.graph, repository=args.repository)


def _command_line(argv: list[str]) -> str:
    return shlex.join(["idtrack", *argv])


# ----------------------------------------------------------------------------------------------------------------------
# fetch, graphs, build, verify, info, releases


def _fetch(args: argparse.Namespace) -> int:
    """Run ``idtrack fetch``."""
    from idtrack import catalogue

    chosen = [args.graph is not None, args.digest is not None, args.all]
    if sum(chosen) != 1:
        print("idtrack: error: name one graph (an organism, <organism>@<release>), --digest, or --all", file=sys.stderr)
        return 1
    if args.all:
        entries = list(catalogue.catalogue().readable())
    elif args.digest is not None:
        entries = [catalogue.released_graph(digest=args.digest)]
    else:
        kind, value = catalogue.parse_name(args.graph)
        if kind != "organism":
            print("idtrack: error: fetch takes an organism, <organism>@<release> or --digest", file=sys.stderr)
            return 1
        entries = [catalogue.released_graph(value[0], value[1])]
    for entry in entries:
        fetched = catalogue.fetch(entry, args.repository, args.source, progress=sys.stderr.isatty())
        if fetched.address is None:
            how = "already in the repository"
        else:
            bytes_ = "the published file" if fetched.identical_bytes else "a file of the same content"
            how = f"from {fetched.address} ({bytes_})"
        print(f"{fetched.path}\t{entry.size / 1e6:.1f} MB\t{how}\t{fetched.seconds:.1f} s")
        print(f"content digest: ok ({entry.digest})")
    return 0


def _graphs(args: argparse.Namespace) -> int:
    """Run ``idtrack graphs``."""
    from idtrack import catalogue

    listed = catalogue.states(args.repository)
    if args.json:
        print(json.dumps(listed, indent=1, allow_nan=False))
        return 0
    print("name\treleases\tformat\tdigest\tsize\tstate")
    for item in listed:
        releases = f"{item['first_release']}-{item['snapshot_release']}"
        size = f"{item['size'] / 1e6:.1f} MB"
        digest = (item["digest"] or "")[: catalogue.DIGEST_PREFIX_LENGTH]
        form = "" if item["graph_format"] is None else str(item["graph_format"])
        print(f"{item['name']}\t{releases}\t{form}\t{digest}\t{size}\t{item['state']}")
    return 0


def _build(args: argparse.Namespace) -> int:
    """Run ``idtrack build``."""
    from idtrack import API, catalogue, organisms

    organism = organisms.resolve_organism(args.organism)
    API.configure_logger("WARNING" if args.quiet else "INFO")
    repository = catalogue.repository(args.repository)
    os.makedirs(repository, exist_ok=True)
    started = time.monotonic()
    api = API.build(organism, args.snapshot_release, repository, first_release=args.first_release, rebuild=args.rebuild)
    path = API.graph_path(organism, args.snapshot_release, repository, first_release=args.first_release)
    described = api.describe()
    print(
        f"{path}\n{described.organism}, releases {described.releases[0]} to {described.releases[-1]}, "
        f"{os.path.getsize(path) / 1e6:.1f} MB, {time.monotonic() - started:.0f} s"
    )
    return 0


def _verify(args: argparse.Namespace) -> int:
    """Run ``idtrack verify``."""
    from idtrack import API, catalogue
    from idtrack.build.builder import _content_digest
    from idtrack.checks import GraphChecks

    api = API.load(catalogue.resolve(args.graph, args.repository))
    record = api.graph.record
    print(f"format and record: ok ({record.organism}, releases {record.first_release} to {record.snapshot_release})")
    computed = _content_digest(api.graph._store)
    holds = computed == record.content_digest
    if holds:
        print(f"content digest: ok ({computed})")
    else:
        print(f"content digest: DIFFERS (recorded {record.content_digest}, computed {computed})")
    released = [entry for entry in catalogue.catalogue().graphs if entry.digest == computed]
    if released:
        print(f"released graph: {released[0].name} of this version's catalogue")
    if args.tables is not None:
        if not os.path.isdir(args.tables):
            print(f"idtrack: error: the folder of tables {args.tables!r} is not a folder", file=sys.stderr)
            return 1
        manager = API.database_manager(
            record.organism, record.snapshot_release, args.tables, first_release=record.first_release
        )
        checks = GraphChecks(api.graph, manager)
        for name in SELF_CHECKS:
            method = getattr(checks, name)
            started = time.monotonic()
            options = {"progress": False} if "progress" in inspect.signature(method).parameters else {}
            result = method(**options)
            holds = holds and result.holds
            print(f"{name}: {'holds' if result.holds else 'DOES NOT HOLD'} ({time.monotonic() - started:.1f} s)")
            if not result.holds:
                print(json.dumps({k: v for k, v in result.details.items() if k != "traceback"}, default=str))
    print("verified" if holds else "NOT verified")
    return 0 if holds else 1


def _dated(release: int) -> str:
    """Return a release with the month Ensembl published it (``91 (December 2017)``), or alone where it has none."""
    from idtrack.releases import release_date

    date = release_date(release)
    return str(release) if date is None else f"{release} ({date.text})"


def _info(args: argparse.Namespace) -> int:
    """Run ``idtrack info``."""
    described = _open(args).describe()
    if args.json:
        print(json.dumps(described.to_dict(), indent=1, allow_nan=False))
        return 0
    releases = described.releases
    print(f"organism: {described.organism}")
    print(f"releases: {_dated(releases[0])} to {_dated(releases[-1])}, snapshot {described.snapshot_release}")
    print(f"primary assembly: {described.primary_assembly}")
    for assembly in described.assemblies:
        served = f"serves {assembly.serves[0]} to {assembly.serves[-1]}" if assembly.serves else "serves no release"
        print(
            f"assembly {assembly.assembly} ({assembly.name}): {served}, "
            f"{len(assembly.external_databases)} external databases"
        )
    print(f"external databases: {', '.join(described.external_databases)}")
    print(f"final databases: {', '.join(described.final_databases)}")
    print(f"built by: IDTrack {described.package_version} (commit {described.package_commit}), {described.build_date}")
    print(f"content digest: {described.content_digest}")
    return 0


def _releases(args: argparse.Namespace) -> int:
    """Run ``idtrack releases``."""
    from idtrack import releases as releases_module

    if args.year is not None:
        _needs(
            "idtrack.releases.in_use (the releases in use for a list written in a year)",
            hasattr(releases_module, "in_use"),
        )
    if args.graph is None:
        dates = releases_module.release_dates()
        if args.json:
            print(json.dumps([date.to_dict() for date in dates.values()], indent=1, allow_nan=False))
            return 0
        print("release\tpublished")
        for release, date in dates.items():
            print(f"{release}\t{date.text}")
        return 0
    api = _open(args)
    serving = api.describe().serving_assembly
    rows = [(release, date, serving[str(release)]) for release, date in api.release_dates().items()]
    if args.json:
        listed = [
            {"release": release, "date": None if date is None else date.to_dict(), "assembly": assembly}
            for release, date, assembly in rows
        ]
        print(json.dumps(listed, indent=1, allow_nan=False))
        return 0
    print("release\tpublished\tassembly")
    for release, date, assembly in rows:
        print(f"{release}\t{'' if date is None else date.text}\t{assembly}")
    return 0


# ----------------------------------------------------------------------------------------------------------------------
# Reading a file of identifiers


@functools.cache
def _ensembl_id() -> re.Pattern[str]:
    """Return the form of an Ensembl or LRG id, with or without its version (the form of a column of gene ids)."""
    from idtrack import ids

    return re.compile(rf"(?i)^{ids.STABLE_ID_FORM}(?:\.[0-9]+)?$")


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True


def _share(values: list[str], test: Any) -> float:
    present = [v for v in values if v]
    return sum(1 for v in present if test(v)) / len(present) if present else 0.0


def _read_text(path: str) -> tuple[str, str]:
    """Return a file's text (gzip read by its first bytes, not its name) and its name for messages."""
    if path == "-":
        return sys.stdin.read(), "standard input"
    with open(path, "rb") as handle:
        content = handle.read()
    if content[:2] == b"\x1f\x8b":
        content = gzip.decompress(content)
    return content.decode("utf-8-sig"), path


def _gene_list(path: str, column: str | None) -> Any:
    """Read a file of identifiers as a :py:class:`idtrack.results.GeneList`, by its form.

    A 10x feature file, a table with or without a header, or one identifier per line; never a line that holds a
    delimiter as one identifier.

    Rules, each of the file's form: gzip by its first bytes; the delimiter (tab, comma, semicolon) that splits every
    one of the first 50 lines into the same number of fields (else one identifier per line); a header when the first
    row's value is of another form than nine in ten of the other values in some column (an Ensembl id column, a column
    of numbers); the column of Ensembl ids (nine in ten of its values) is converted, the text column with the most
    distinct values beside it is kept as the symbols; a 10x feature file (tab, an id column first, its third column
    the feature type) sets apart the rows of another type than :py:data:`TENX_GENE_TYPE`; ``column`` (a header's name
    or a number from 1) chooses the column to convert.
    """
    from idtrack.errors import InvalidArgumentError
    from idtrack.results import GeneList

    text, name = _read_text(path)
    lines = [line.rstrip("\r") for line in text.split("\n") if line.strip()]
    if not lines:
        return GeneList((), None, None, (), f"{name}: no line", "plain")
    sample = lines[:50]
    delimiter = None
    for candidate in ("\t", ",", ";"):
        counts = {len(next(csv.reader([line], delimiter=candidate))) for line in sample}
        if len(counts) == 1 and counts.pop() > 1:
            delimiter = candidate
            break
    if delimiter is None:
        if column not in (None, "1"):
            raise InvalidArgumentError(
                f"{name} holds one identifier per line; it has no column {column!r}.", argument="column", value=column
            )
        values = [line.strip() for line in lines]
        return GeneList(
            tuple(values), None, None, (), f"{name}: one identifier per line ({len(values)} lines)", "plain"
        )
    table = [
        [field.strip() for field in fields] for fields in csv.reader(io.StringIO("\n".join(lines)), delimiter=delimiter)
    ]
    width = max(len(fields) for fields in table)
    table = [fields + [""] * (width - len(fields)) for fields in table]
    ensembl = _ensembl_id()
    header = False
    if len(table) > 1:
        for c in range(width):
            rest = [fields[c] for fields in table[1:]]
            first = table[0][c]
            for test in (ensembl.match, _is_number):
                if _share(rest, test) >= _FORM_SHARE and first and not test(first):
                    header = True
    columns = tuple(table[0]) if header else tuple(str(c + 1) for c in range(width))
    body = table[1:] if header else table
    by_column = [[fields[c] for fields in body] for c in range(width)]
    id_columns = [c for c in range(width) if _share(by_column[c], ensembl.match) >= _FORM_SHARE]
    text_columns = [c for c in range(width) if c not in id_columns and _share(by_column[c], _is_number) < _FORM_SHARE]
    id_column = id_columns[0] if id_columns else None
    name_column = max(text_columns, key=lambda c: len(set(by_column[c]))) if text_columns else None
    tenx = (
        delimiter == "\t"
        and not header
        and id_column == 0
        and width in (2, 3)
        and (width == 2 or TENX_GENE_TYPE in set(by_column[2]))
    )
    if column is not None:
        if column in columns:
            chosen = columns.index(column)
        elif column.isdigit() and 1 <= int(column) <= width:
            chosen = int(column) - 1
        else:
            raise InvalidArgumentError(
                f"{name} has no column {column!r}; its columns: {', '.join(columns)}.", argument="column", value=column
            )
    elif id_column is not None:
        chosen = id_column
    elif name_column is not None:
        chosen = name_column
    else:
        raise InvalidArgumentError(
            f"{name} has no column of identifiers ({width} columns of numbers); give --column.", argument="column"
        )
    kept, set_apart = [], []
    for fields in body:
        if tenx and width == 3 and fields[2] != TENX_GENE_TYPE:
            set_apart.append((fields[chosen], f"10x feature type {fields[2]}"))
        elif fields[chosen]:
            kept.append(fields)
    identifiers = tuple(fields[chosen] for fields in kept)
    ids_ = tuple(fields[id_column] for fields in kept) if id_column is not None else None
    symbol_column = name_column if name_column is not None and name_column != id_column else None
    symbols = tuple(fields[symbol_column] for fields in kept) if symbol_column is not None else None
    form = {"\t": "tab", ",": "comma", ";": "semicolon"}[delimiter]
    kind = "10x_features" if tenx else "table"
    words = [
        f"{name}: {'a 10x feature file' if tenx else 'a table'} ({form}-separated, {width} columns, "
        f"{'a header' if header else 'no header'})",
        f"converted column {columns[chosen]}"
        + (f" (Ensembl ids: {len(identifiers)} values)" if chosen == id_column else f" ({len(identifiers)} values)"),
    ]
    if symbol_column is not None:
        words.append(f"symbols in column {columns[symbol_column]}")
    if set_apart:
        types = Counter(why for _, why in set_apart)
        words.append("set apart: " + ", ".join(f"{n} rows of {why}" for why, n in types.items()))
    return GeneList(identifiers, symbols, ids_, columns, "; ".join(words), kind, None, tuple(set_apart))


# ----------------------------------------------------------------------------------------------------------------------
# convert


def _from_release(text: str | None) -> Any:
    """Return ``--from-release`` as the API takes it: a release, or (where this version offers it) a range or infer."""
    if text is None:
        return None
    text = text.strip()
    if text.isdigit():
        return int(text)
    from idtrack.releases import ReleaseRange

    _needs("reading at a range of releases or at a dated list (idtrack.dating)", _module_exists("idtrack.dating"))
    return text if text == "infer" else ReleaseRange.parse(text)


def _convert(args: argparse.Namespace, argv: list[str]) -> int:
    """Run ``idtrack convert``."""
    from idtrack import output
    from idtrack.results import ConversionTable

    if args.format == "xlsx" and args.out is None:
        print("idtrack: error: --format xlsx writes a file: give --out", file=sys.stderr)
        return 1
    if args.explain and args.format != "json":
        print("idtrack: error: --explain adds the paths to the JSON output: give --format json", file=sys.stderr)
        return 1
    if args.from_year is not None:
        from idtrack import releases as releases_module

        _needs("idtrack.releases.in_use (a year as the reading time)", hasattr(releases_module, "in_use"))
    from_release = _from_release(args.from_release)
    identifiers = list(args.identifiers)
    listed = None
    if args.file is not None:
        listed = _gene_list(args.file, args.column)
        identifiers.extend(listed.identifiers)
        if listed.set_apart:
            print(f"idtrack: {len(listed.set_apart)} rows set apart, not converted ({listed.source})", file=sys.stderr)
    if not identifiers:
        print("idtrack: error: no identifiers (give them as arguments or with --file)", file=sys.stderr)
        return 1
    api = _open(args)
    table = api.convert_many(
        identifiers,
        from_release,
        args.to_release,
        args.to_database,
        from_database=args.from_database,
        explain=args.explain,
        inference=not args.no_inference,
    )
    provenance = table.provenance
    if provenance is not None:
        options = dict(provenance.options)
        if args.all:
            options["strategy"] = "all"
        provenance = dataclasses.replace(provenance, command=_command_line(argv), options=options)
    table = ConversionTable(table.results, provenance)
    strategy = "all" if args.all else "best"
    symbols = output.authority_symbols(api, table, strategy)
    if args.format == "xlsx":
        output.to_xlsx(table, args.out, symbols, strategy)
    elif args.format == "json":
        output.to_json(table, args.out or sys.stdout)
    else:
        output.to_tsv(table, args.out or sys.stdout, symbols, strategy)
    return _convert_status(args, table, listed)


def _convert_status(args: argparse.Namespace, table: Any, listed: Any) -> int:
    """Return the exit status of a conversion: 3 when too little was found, 4 when a pipeline's condition holds."""
    by_query: dict[str, Any] = {}
    for result in table:
        by_query.setdefault(result.query_id, result)
    judged = [r for r in by_query.values() if not (r.error is not None and r.error.input_error)]
    found = [r for r in judged if r.status not in ("not_found", "error")]
    if judged and len(found) < args.min_found * len(judged):
        statuses = Counter(r.status for r in judged)
        counted = ", ".join(f"{n} {s}" for s, n in statuses.most_common())
        if listed is not None:
            hint = f"the file was read as {listed.source}; give --column for another column, or check the organism"
        else:
            hint = "check the identifiers and the graph's organism"
        print(
            f"idtrack: error: {len(found)} of {len(judged)} distinct identifiers were found (--min-found "
            f"{args.min_found}: {counted}); {hint}",
            file=sys.stderr,
        )
        return 3
    ties = sum(1 for r in table if r.status == "tie")
    unresolved = sum(1 for r in table if r.status == "unresolved")
    if args.fail_on_tie and ties:
        print(f"idtrack: error: {ties} rows are ties (--fail-on-tie)", file=sys.stderr)
        return 4
    if args.max_unresolved is not None and unresolved > args.max_unresolved:
        print(
            f"idtrack: error: {unresolved} rows are unresolved (--max-unresolved {args.max_unresolved})",
            file=sys.stderr,
        )
        return 4
    return 0


# ----------------------------------------------------------------------------------------------------------------------
# harmonize, and the commands whose functions this version may not have


def _harmonize(args: argparse.Namespace) -> int:
    """Run ``idtrack harmonize``."""
    from idtrack import catalogue
    from idtrack.errors import InvalidArgumentError

    names = [os.path.splitext(os.path.basename(path))[0] for path in args.inputs]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise InvalidArgumentError(f"Two inputs have one name: {repeated}; each dataset is named by its file's name.")
    datasets = dict(zip(names, args.inputs))
    releases: dict[str, int] = {}
    for item in args.from_release:
        name, _, value = item.partition("=")
        if value == "infer" or item == "infer":
            _needs("dating each dataset from its features (from_release_by_dataset='infer')", False)
        if not value.isdigit() or name not in datasets:
            raise InvalidArgumentError(
                f"--from-release {item!r} is not NAME=RELEASE of a dataset ({', '.join(datasets)}).",
                argument="from_release",
                value=item,
            )
        releases[name] = int(value)
    from idtrack.harmonize import HarmonizeFeatures

    api = _open(args)
    repository = catalogue.repository(args.repository)
    harmonizer = HarmonizeFeatures(
        "idtrack_harmonize",
        datasets,
        args.cache or os.path.join(repository, "harmonize"),
        repository,
        args.to_release if args.to_release is not None else api.graph.snapshot_release,
        to_database=args.to_database,
        organism=api.graph.organism,
        snapshot_release=api.graph.snapshot_release,
        from_release_by_dataset=releases or None,
        api=api,
        verbosity=0,
    )
    merged = harmonizer.unify_multiple_anndatas(features=args.features, merge=args.merge)
    merged.write_h5ad(args.out)
    print(f"{args.out}\t{merged.n_obs} cells\t{merged.n_vars} features\t{len(datasets)} datasets")
    return 0


def _date(args: argparse.Namespace) -> int:
    """Run ``idtrack date``."""
    _needs("API.date_list (dating a list)", _api_has("date_list"))
    raise _NotOffered("it is not wired to API.date_list yet")


def _join(args: argparse.Namespace) -> int:
    """Run ``idtrack join``."""
    _needs("API.join (joining two lists)", _api_has("join"))
    raise _NotOffered("it is not wired to API.join yet")


def _crosswalk(args: argparse.Namespace) -> int:
    """Run ``idtrack crosswalk``."""
    _needs("API.crosswalk (the table of a whole release)", _api_has("crosswalk"))
    raise _NotOffered("it is not wired to API.crosswalk yet")


def _vocab(args: argparse.Namespace) -> int:
    """Run ``idtrack vocab``."""
    _needs("API.map_to_vocabulary (mapping onto a vocabulary)", _api_has("map_to_vocabulary"))
    raise _NotOffered("it is not wired to API.map_to_vocabulary yet")


_COMMANDS: dict[str, Any] = {
    "fetch": _fetch,
    "graphs": _graphs,
    "build": _build,
    "verify": _verify,
    "info": _info,
    "convert": _convert,
    "date": _date,
    "join": _join,
    "crosswalk": _crosswalk,
    "harmonize": _harmonize,
    "vocab": _vocab,
    "releases": _releases,
}


def main(argv: list[str] | None = None) -> int:
    """Run the command line (``python -m idtrack``, or the ``idtrack`` console script).

    Args:
        argv: Arguments without the program name; ``None`` means ``sys.argv[1:]``.

    Returns:
        int: The exit status (:py:data:`EXIT_STATUSES`). A command line that cannot be parsed makes
        :py:mod:`argparse` exit with status 2.
    """
    from idtrack.errors import IdtrackError

    argv = sys.argv[1:] if argv is None else list(argv)
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    command = _COMMANDS[args.command]
    try:
        if args.command == "convert":
            return int(command(args, argv))
        return int(command(args))
    except _NotOffered as missing:
        print(f"idtrack: error: `idtrack {args.command}`: {missing}", file=sys.stderr)
        return 1
    except (IdtrackError, OSError) as error:
        print(f"idtrack: error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
