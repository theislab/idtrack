#!/usr/bin/env python3
"""Write the catalogue of released graphs (``idtrack/default_config/released_graphs.json``), and check a mirror of it.

Usage (from the root of the repository, with the package importable)::

    python tools/make_catalogue.py write <graph files or folders> --address-base <url> [--out <file>]
        [--previous <catalogue>] [--sums <file>]
    python tools/make_catalogue.py check [<mirror>] [--catalogue <file>]

``write`` reads each graph file (a folder: its graph files), loads it, computes its content digest from its content and
refuses a file whose content does not give the digest its record states, a file of another graph format than this
version reads, and a file whose name is not the name IDTrack gives that graph. Each graph becomes one entry: organism,
primary assembly, first and snapshot release, graph format, content digest, file name, size, sha256 of the file's
bytes, the IDTrack version and commit that built it (from its record), and its addresses. An entry whose digest the
previous catalogue (``--previous``; default the shipped one) lists keeps that entry's addresses: a graph that did not
change is never uploaded again, and the catalogue of a later version points to where it already is. Any other entry
gets ``<address-base>/<file name>`` (for a release, the release's asset folder,
``https://github.com/theislab/idtrack/releases/download/v<version>``). The catalogue is written to ``--out``
(default the shipped file); ``--sums`` also writes a ``SHA256SUMS`` file of the graphs (``<sha256>  <file>``), which is
uploaded beside them.

``check`` fetches every entry of the catalogue (``--catalogue``; default the shipped one) into a temporary repository,
as ``idtrack fetch`` does, and the content digest computed from each fetched file must be the entry's: from its
addresses, or from a mirror (a folder, or the address of a folder of graph files; an entry whose file a mirror folder
does not hold is fetched from its addresses: the graphs a release keeps from an earlier one). It also fails on an
entry of a graph format this version does not read (a catalogue not made again after the format changed). It prints
one line per graph and exits with status 0 when every graph is right, 1 otherwise.

Time: loading and digesting a graph takes seconds (human about 7 s and 2.0 GB of memory); ``check`` adds the copy or
download of each file (about 780 MB for the twelve organisms' graphs at Ensembl 115).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import os
import sys
import tempfile
import time

from idtrack import catalogue
from idtrack.graph import GRAPH_FORMAT_VERSION, files
from idtrack.graph.graph import TheGraph


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _graph_files(paths: list[str]) -> list[str]:
    found: list[str] = []
    for path in paths:
        if os.path.isdir(path):
            found.extend(item["path"] for item in files.list_graph_files(path))
        else:
            found.append(path)
    return sorted(found)


def entry_of(path: str, addresses: tuple[str, ...]) -> catalogue.ReleasedGraph:
    """Return the catalogue entry of a graph file, its digest computed from its content.

    Args:
        path: The graph file.
        addresses: Where it can be fetched from.

    Returns:
        catalogue.ReleasedGraph: The entry.

    Raises:
        SystemExit: If the content does not give the digest the record states, or the file's name is not the graph's.
    """
    from idtrack.build.builder import _content_digest

    graph = TheGraph.load(path)
    record = graph.record
    if record is None:
        raise SystemExit(f"{path}: the file holds no record of its graph")
    computed = _content_digest(graph._frozen(), record.identifier_schemes, record.sources)
    if computed != record.content_digest:
        raise SystemExit(f"{path}: its content gives the digest {computed}, its record states {record.content_digest}")
    name = os.path.basename(
        files.graph_file_path(
            "", record.organism, record.primary_assembly, record.first_release, record.snapshot_release
        )
    )
    if os.path.basename(path) != name:
        raise SystemExit(f"{path}: the graph's file name is {name}")
    return catalogue.ReleasedGraph(
        organism=record.organism,
        assembly=record.primary_assembly,
        first_release=record.first_release,
        snapshot_release=record.snapshot_release,
        graph_format=GRAPH_FORMAT_VERSION,
        digest=computed,
        file=name,
        size=os.path.getsize(path),
        sha256=_sha256(path),
        built_by=str(record.package_version),
        built_commit=record.package_commit,
        addresses=addresses,
    )


def write(paths: list[str], address_base: str, out: str, previous: str | None, sums: str | None) -> int:
    """Write the catalogue of the graphs of *paths* (``write``)."""
    known = {}
    if previous is not None and os.path.isfile(previous):
        known = {entry.digest: entry.addresses for entry in catalogue.read_catalogue(previous).graphs}
    entries = []
    for path in _graph_files(paths):
        started = time.monotonic()
        fresh = (address_base.rstrip("/") + "/" + os.path.basename(path),)
        entry = entry_of(path, fresh)
        if entry.digest in known:
            entry = dataclasses.replace(entry, addresses=known[entry.digest])
        entries.append(entry)
        kept = "kept" if entry.digest in known else "new"
        print(
            f"{entry.name}\t{entry.digest}\t{entry.size}\t{kept} address {entry.addresses[0]}\t{time.monotonic() - started:.1f} s"
        )
    if not entries:
        raise SystemExit("no graph file given")
    catalogue.write_catalogue(out, entries)
    print(f"wrote {out} ({len(entries)} graphs)")
    if sums is not None:
        lines = "".join(f"{entry.sha256}  {entry.file}\n" for entry in sorted(entries, key=lambda e: e.file))
        with open(sums, "w", encoding="utf-8") as handle:
            handle.write(lines)
        print(f"wrote {sums}")
    return 0


def check(source: str | None, catalogue_path: str | None) -> int:
    """Fetch every graph of a catalogue, from a mirror or its addresses, and check its digest (``check``)."""
    listed = catalogue.read_catalogue(catalogue_path or catalogue.CATALOGUE_FILE)
    holds = True
    for entry in listed.graphs:
        if not entry.readable:
            print(f"{entry.name}\tformat {entry.graph_format}: this version reads {GRAPH_FORMAT_VERSION}\tWRONG")
            holds = False
            continue
        mirror = source
        if source is not None and "://" not in source and not os.path.isfile(os.path.join(source, entry.file)):
            mirror = None  # a graph kept from an earlier release: from where it is
        with tempfile.TemporaryDirectory(prefix="idtrack_catalogue_check_") as folder:
            try:
                fetched = catalogue.fetch(entry, folder, mirror)
            except Exception as error:  # noqa: BLE001 - every graph is checked and reported
                print(f"{entry.name}\t{type(error).__name__}: {error}\tWRONG")
                holds = False
                continue
        same = "the same bytes" if fetched.identical_bytes else "other bytes of the same content"
        print(f"{entry.name}\t{entry.digest}\tfrom {fetched.address}\t{same}\t{fetched.seconds:.1f} s\tok")
    print("every graph is right" if holds else "NOT every graph is right")
    return 0 if holds else 1


def main(argv: list[str] | None = None) -> int:
    """Run the tool."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    writing = commands.add_parser("write", help="Write the catalogue of graph files.")
    writing.add_argument("graphs", nargs="+", help="Graph files, or folders of graph files.")
    writing.add_argument("--address-base", required=True, help="The folder address new graphs are fetched from.")
    writing.add_argument("--out", default=catalogue.CATALOGUE_FILE, help="The catalogue to write (default: shipped).")
    writing.add_argument(
        "--previous", default=catalogue.CATALOGUE_FILE, help="The catalogue whose addresses unchanged graphs keep."
    )
    writing.add_argument("--sums", help="Also write a SHA256SUMS file of the graphs here.")
    checking = commands.add_parser("check", help="Fetch every graph of a catalogue and check its digest.")
    checking.add_argument("source", nargs="?", help="A folder, or the address of a folder, of graph files.")
    checking.add_argument("--catalogue", help="The catalogue (default: the shipped one).")
    args = parser.parse_args(argv)
    if args.command == "write":
        return write(args.graphs, args.address_base, args.out, args.previous, args.sums)
    return check(args.source, args.catalogue)


if __name__ == "__main__":
    sys.exit(main())
