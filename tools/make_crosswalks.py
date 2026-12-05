#!/usr/bin/env python3
"""Write the crosswalks of a graph as files, for readers who never install IDTrack, with a manifest of them.

Usage (from the root of the repository, with the package importable)::

    python tools/make_crosswalks.py <graph> --out <folder> [--repository <folder>] [--pairs consecutive | A:B,C:D,...]
        [--all-ids-pairs A:B,...] [--formats tsv,parquet]

``<graph>`` is a graph file or a name the repository resolves (``human``, ``human@116``, a digest), as every command
takes it. For each pair of releases (``--pairs``: ``consecutive``, every release of the graph with the next one, the
default; or pairs ``A:B`` joined by commas) the tool writes the crosswalk of the gene ids of ``A`` that are not active
at ``B`` (:py:meth:`idtrack.API.crosswalk`) as ``crosswalk_<organism>_<A>_<B>.<format>``; for each pair of
``--all-ids-pairs`` the crosswalk of every gene id of ``A`` as ``crosswalk_<organism>_<A>_<B>_all_ids.<format>``. Every
file carries its provenance (the comment lines of a TSV; the metadata of a Parquet file, which needs ``pyarrow``).

``crosswalk_<organism>_manifest.json`` in the folder describes the run (one name per organism, so that the files of
every organism can lie in one folder, as the assets of a release do): the graph (organism, releases, format, content
digest), the IDTrack version, and per file its pair, ``all_ids``, format, rows, bytes, the sha256 of the file and the
sha256 of its table alone (``table_sha256``: the rows as TSV without the comment lines, which hold the time of writing,
so that two runs of one version on one graph give the same value), the counts per class and the seconds it took; then
the total seconds and the peak memory of the process. A second run writes the same tables.

The pairs a release attaches (every consecutive pair, and the pairs that resources pin) and the time and memory of a
whole organism are stated in ``tools/README.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import resource
import sys
import time

from idtrack import API, __version__, report


def _pairs(text: str, releases: list[int]) -> list[tuple[int, int]]:
    """Read ``consecutive`` or ``A:B,C:D``; refuse a release the graph does not cover."""
    text = text.strip()
    if text == "consecutive":
        return list(zip(releases, releases[1:]))
    if not text:
        return []
    pairs = []
    for item in text.split(","):
        first, _, second = item.strip().partition(":")
        if not (first.isdigit() and second.isdigit()):
            raise SystemExit(f"make_crosswalks: {item!r} is not a pair of releases A:B")
        pair = (int(first), int(second))
        missing = [r for r in pair if r not in releases]
        if missing:
            raise SystemExit(f"make_crosswalks: the graph does not cover the release(s) {missing} of {item!r}")
        pairs.append(pair)
    return pairs


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Write the crosswalks and the manifest; return the exit status."""
    parser = argparse.ArgumentParser(prog="make_crosswalks", description=__doc__.split("\n\n")[0])
    parser.add_argument("graph", help="A graph file, or a name the repository resolves (human, human@116, a digest).")
    parser.add_argument("--out", required=True, help="The folder to write the files and the manifest into.")
    parser.add_argument(
        "--repository", help="The folder of graph files (default: IDTRACK_REPOSITORY, else idtrack_cache)."
    )
    parser.add_argument("--pairs", default="consecutive", help="consecutive (default), or pairs A:B joined by commas.")
    parser.add_argument("--all-ids-pairs", default="", help="Pairs A:B written with every gene id of A.")
    parser.add_argument("--formats", default="tsv", help="tsv, parquet or tsv,parquet (default tsv).")
    args = parser.parse_args(argv)
    formats = [f.strip() for f in args.formats.split(",") if f.strip()]
    if not formats or set(formats) - {"tsv", "parquet"}:
        raise SystemExit(f"make_crosswalks: --formats {args.formats!r}: give tsv, parquet or both")
    started = time.time()
    api = API.open(args.graph, repository=args.repository)
    releases = [int(r) for r in api.graph.releases]
    organism = str(api.graph.organism)
    jobs = [(a, b, False) for a, b in _pairs(args.pairs, releases)]
    jobs += [(a, b, True) for a, b in _pairs(args.all_ids_pairs, releases)]
    os.makedirs(args.out, exist_ok=True)
    entries = []
    for first, second, all_ids in jobs:
        began = time.time()
        walked = api.crosswalk(first, second, all_ids=all_ids)
        buffer = io.StringIO()
        walked.table.to_csv(buffer, sep="\t", index=False, lineterminator="\n")
        table_sha256 = hashlib.sha256(buffer.getvalue().encode("utf-8")).hexdigest()
        classes = {str(k): int(n) for k, n in walked.table["report_class"].value_counts().sort_index().items()}
        seconds = round(time.time() - began, 2)
        for kind in formats:
            name = f"crosswalk_{organism}_{first}_{second}{'_all_ids' if all_ids else ''}.{kind}"
            path = os.path.join(args.out, name)
            report.write_table(walked.table, walked.provenance, path)
            entries.append(
                {
                    "file": name,
                    "from_release": first,
                    "to_release": second,
                    "all_ids": all_ids,
                    "format": kind,
                    "rows": len(walked.table),
                    "bytes": os.path.getsize(path),
                    "sha256": _sha256(path),
                    "table_sha256": table_sha256,
                    "classes": classes,
                    "seconds": seconds,
                }
            )
        print(f"{first}\t{second}\t{'all_ids' if all_ids else 'not_at_later'}\t{len(walked.table)} rows\t{seconds} s")
    provenance = api.provenance()
    manifest = {
        "graph": {
            "organism": organism,
            "first_release": provenance.first_release,
            "snapshot_release": provenance.snapshot_release,
            "format": provenance.graph_format,
            "digest": provenance.graph_digest,
        },
        "idtrack": __version__,
        "files": entries,
        "seconds": round(time.time() - started, 1),
        "peak_memory_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    with open(os.path.join(args.out, f"crosswalk_{organism}_manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=1, allow_nan=False)
        handle.write("\n")
    print(
        f"{len(entries)} files, {manifest['seconds']} s, peak memory {manifest['peak_memory_mb']} MB", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
