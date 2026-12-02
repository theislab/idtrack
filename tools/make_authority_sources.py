#!/usr/bin/env python3
"""Fetch the files of the databases whose identifiers IDTrack reads, cut them to each organism, and write the manifest.

Usage (from the root of the repository, with the package importable)::

    python tools/make_authority_sources.py --originals <folder> --out <folder> --address-base <url>
        [--organism <organism> ...] [--graph <organism>=<graph file> ...] [--genes <organism>=<file> ...]
        [--manifest <file>]

For each organism (default: every organism of ``ORGANISMS``) the tool names the files of its sources
(``files_of``): the committees' records (HGNC for human, MGI for mouse, VGNC for the organisms it names), NCBI
Gene's table, history and pairs with Ensembl, and UniProtKB's secondary and deleted accessions. Each original is
fetched once into ``--originals`` (over HTTPS, with a generic client name, one request at a time, a pause between
two) and listed in that folder's ``SOURCES.tsv`` (address, file, time, bytes, sha256, Last-Modified, status); a file
the folder holds already is never fetched again, and a file kept compressed although its address serves it plain
(``<name>.gz``) is read through ``gzip``, its sha256 that of the bytes the address served. Each original is then cut to
the organism (``idtrack.build.authority.cut``): by taxon (NCBI's files; its table of genes without the rows of no
gene, ``NCBI_TYPES_LEFT_OUT``), by MGI's marker types, by the nodes of the
organism's graph (``--graph``, a graph of the release built from Ensembl's tables: UniProtKB's lists, which hold every
organism, and VGNC's withdrawn records, whose taxon column is empty), or not at all (a file of one organism). The cut
files are written into ``--out`` with the manifest (``authority_sources.json``; ``--manifest`` to write it elsewhere,
such as ``idtrack/default_config/authority_sources.json``), whose ``addresses`` are ``--address-base`` (for a
release, its asset folder ``https://github.com/theislab/idtrack/releases/download/v<version>``); the cut files are
uploaded there beside the graphs, with ``NOTICE`` (written into ``--out``: each source's licence and terms, and for each
cut file its original, date and the rows it keeps), which goes wherever the cut files go.

``--genes <organism>=<file>`` cuts further, to the genes of a list (one Ensembl gene stable id per line, ``#`` for
comments: the gene lists of ``tests/data/real``): the rows that name one of the genes, the records and NCBI gene ids
those rows name, and the first five rows of every file, so that each relation of the table occurs. It makes the files
of the tests.

The date of an original is the Last-Modified its server gave, else the date its content states (UniProtKB's
``Release:``), else the day it was retrieved. Time: the downloads are about 1.5 GB once (UniProtKB's ``delac_tr``,
NCBI's all-taxa ``gene_history`` and ``gene2ensembl`` and ``All_Mammalia.gene_info``); cutting the twelve organisms
reads ``delac_tr`` (about 2.6 GB of text) once per organism.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import datetime
import email.utils
import gzip
import os
import sys
import time
from collections.abc import Iterable

from idtrack.build import authority

#: Where each source serves its files.
HGNC = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv"
VGNC = "https://storage.googleapis.com/public-download-files/vgnc/tsv"
MGI = "https://www.informatics.jax.org/downloads/reports"
NCBI = "https://ftp.ncbi.nlm.nih.gov/gene/DATA"
UNIPROT = "https://ftp.ebi.ac.uk/pub/databases/uniprot/current_release/knowledgebase/complete/docs"

#: Each source's licence and the page of its terms (read 2026-12-02): HGNC and VGNC release their data under CC0, MGI
#: and UniProtKB under CC BY 4.0 (attribution required), and NCBI places no restriction on the use or distribution of
#: its data. Every entry of the manifest carries its source's, and ``NOTICE`` lists them beside the cut files.
TERMS: dict[str, tuple[str, str]] = {
    "HGNC": ("CC0 1.0", "https://www.genenames.org/about/license/"),
    "VGNC": ("CC0 1.0", "https://vertebrate.genenames.org/about/license/"),
    "MGI": ("CC BY 4.0", "https://www.informatics.jax.org/mgihome/other/copyright.shtml"),
    "NCBI Gene": ("no restrictions stated by NCBI", "https://www.ncbi.nlm.nih.gov/home/about/policies/"),
    "UniProtKB": ("CC BY 4.0", "https://www.uniprot.org/help/license"),
}

#: The organisms: NCBI's taxon id, the file of NCBI's table of genes that holds the organism, and the name VGNC gives
#: its folder (``None``: VGNC names no gene of it). RGD's and ZFIN's files (rat, zebrafish) are not read.
ORGANISMS: dict[str, dict] = {
    "callithrix_jacchus": {"taxon": 9483, "gene_info": "Mammalia/All_Mammalia", "vgnc": "marmoset"},
    "danio_rerio": {"taxon": 7955, "gene_info": "Non-mammalian_vertebrates/Danio_rerio", "vgnc": None},
    "gorilla_gorilla": {"taxon": 9595, "gene_info": "Mammalia/All_Mammalia", "vgnc": None},
    "homo_sapiens": {"taxon": 9606, "gene_info": "Mammalia/All_Mammalia", "vgnc": None},
    "macaca_fascicularis": {"taxon": 9541, "gene_info": "Mammalia/All_Mammalia", "vgnc": "crab-eating_macaque"},
    "macaca_mulatta": {"taxon": 9544, "gene_info": "Mammalia/All_Mammalia", "vgnc": "macaque"},
    "microcebus_murinus": {"taxon": 30608, "gene_info": "Mammalia/All_Mammalia", "vgnc": "mouse_lemur"},
    "mus_musculus": {"taxon": 10090, "gene_info": "Mammalia/All_Mammalia", "vgnc": None},
    "oryctolagus_cuniculus": {"taxon": 9986, "gene_info": "Mammalia/All_Mammalia", "vgnc": None},
    "pan_troglodytes": {"taxon": 9598, "gene_info": "Mammalia/All_Mammalia", "vgnc": "chimpanzee"},
    "rattus_norvegicus": {"taxon": 10116, "gene_info": "Mammalia/All_Mammalia", "vgnc": None},
    "sus_scrofa": {"taxon": 9823, "gene_info": "Mammalia/All_Mammalia", "vgnc": "pig"},
}

#: Seconds between two requests to a server.
PAUSE = 3.0

_INDEX = "SOURCES.tsv"
_INDEX_COLUMNS = ("address", "path", "time", "bytes", "sha256", "last_modified", "status")


@dataclasses.dataclass(frozen=True)
class Wanted:
    """One original an organism's build reads, and how it is cut."""

    source: str
    kind: str
    address: str
    cut: dict


def files_of(organism: str) -> list[Wanted]:
    """Return the originals of an organism's sources, each with its cut."""
    about = ORGANISMS[organism]
    taxon = {"taxon": about["taxon"]}
    wanted = []
    if organism == "homo_sapiens":
        wanted += [
            Wanted("HGNC", "committee_set", f"{HGNC}/hgnc_complete_set.txt", {}),
            Wanted("HGNC", "committee_withdrawn", f"{HGNC}/withdrawn.txt", {}),
        ]
    if organism == "mus_musculus":
        wanted += [
            Wanted("MGI", "mgi_markers", f"{MGI}/MRK_List1.rpt", {"marker_types": list(authority.MGI_GENE_TYPES)}),
            Wanted("MGI", "mgi_ensembl", f"{MGI}/MRK_ENSEMBL.rpt", {}),
        ]
    if about["vgnc"] is not None:
        species = about["vgnc"]
        wanted += [
            Wanted("VGNC", "committee_set", f"{VGNC}/{species}/{species}_vgnc_gene_set_All.tsv", {}),
            Wanted("VGNC", "committee_withdrawn", f"{VGNC}/all/all_vgnc_withdrawn.tsv", {"nodes": True}),
        ]
    wanted += [
        Wanted(
            "NCBI Gene",
            "ncbi_gene_info",
            f"{NCBI}/GENE_INFO/{about['gene_info']}.gene_info.gz",
            {**taxon, "types_left_out": list(authority.NCBI_TYPES_LEFT_OUT)},
        ),
        Wanted("NCBI Gene", "ncbi_gene_history", f"{NCBI}/gene_history.gz", taxon),
        Wanted("NCBI Gene", "ncbi_gene2ensembl", f"{NCBI}/gene2ensembl.gz", taxon),
        Wanted("UniProtKB", "uniprot_secondary", f"{UNIPROT}/sec_ac.txt", {"nodes": True}),
        Wanted("UniProtKB", "uniprot_deleted", f"{UNIPROT}/delac_sp.txt", {"nodes": True}),
        Wanted("UniProtKB", "uniprot_deleted", f"{UNIPROT}/delac_tr.txt.gz", {"nodes": True}),
    ]
    return wanted


# ---------------------------------------------------------------------------------------------- the originals


def read_index(folder: str) -> dict[str, dict]:
    """Return the fetched originals of a folder by address (the last line of a successful fetch)."""
    path = os.path.join(folder, _INDEX)
    found: dict[str, dict] = {}
    if not os.path.isfile(path):
        return found
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["status"] == "ok":
                found[row["address"]] = row
    return found


def _local_name(address: str) -> str:
    return address.split("://", 1)[-1].replace("/", "__")


def original(folder: str, address: str) -> tuple[str, dict]:
    """Return the local file of an original and its line of the index, fetching it once if the folder lacks it."""
    index = read_index(folder)
    row = index.get(address)
    if row is None:
        row = _fetch(folder, address)
    return os.path.join(folder, row["path"]), row


def _fetch(folder: str, address: str) -> dict:
    import requests

    name = _local_name(address)
    target = os.path.join(folder, name)
    if os.path.exists(target):
        raise SystemExit(
            f"{target} exists but the index does not list it as fetched: look at it before fetching again."
        )
    retrieved = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    partial = target + ".part"
    with requests.get(address, stream=True, timeout=(15.0, 120.0), headers={"User-Agent": "idtrack-build"}) as answer:
        status = "ok" if answer.status_code == 200 else f"http_{answer.status_code}"
        with open(partial, "wb") as handle:
            for block in answer.iter_content(chunk_size=1 << 20):
                handle.write(block)
        modified = answer.headers.get("Last-Modified", "")
    if status != "ok":
        name = f"{name}.failed-{retrieved}"
    os.replace(partial, os.path.join(folder, name))
    path = os.path.join(folder, name)
    row = {
        "address": address,
        "path": name,
        "time": retrieved,
        "bytes": str(os.path.getsize(path)),
        "sha256": authority.sha256_of(path),
        "last_modified": modified,
        "status": status,
    }
    index = os.path.join(folder, _INDEX)
    new = not os.path.isfile(index)
    with open(index, "a", encoding="utf-8", newline="") as handle:
        if new:
            handle.write("\t".join(_INDEX_COLUMNS) + "\n")
        handle.write("\t".join(row[c] for c in _INDEX_COLUMNS) + "\n")
    time.sleep(PAUSE)
    if status != "ok":
        raise SystemExit(f"{address} answered {status}; kept as {name}.")
    return row


def _date(kind: str, path: str, row: dict) -> str:
    if row.get("last_modified"):
        return email.utils.parsedate_to_datetime(row["last_modified"]).date().isoformat()
    return authority.file_date(kind, path) or row["time"][:10]


# ---------------------------------------------------------------------------------------------- a list of genes


def read_genes(path: str) -> set[str]:
    """Return the Ensembl gene stable ids of a list (one per line, ``#`` for comments)."""
    with open(path, encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip() and not line.startswith("#")}


class GeneCut:
    """Cuts an organism's files further to a list of genes: the rows that name a gene or what such a row names."""

    FIRST = 5

    def __init__(self, genes: set[str]):
        """Start from the genes of the list; the records a kept row names join as the files are cut."""
        self.genes = genes
        self.records: set[str] = set()  # committee records and NCBI gene ids that a kept row names

    def keeper(self, kind: str):
        """Return the predicate of a kind's rows (by the row's fields and the columns), counting the first rows."""
        seen = [0]

        def keep(fields: list[str], column: dict[str, int]) -> bool:
            seen[0] += 1
            first = seen[0] <= self.FIRST
            hit = self._hit(kind, fields, column)
            if first or hit:
                self._note(kind, fields, column)
            return first or hit

        return keep

    def _hit(self, kind: str, fields: list[str], column: dict[str, int]) -> bool:
        def cell(name):
            i = column[name] if isinstance(name, str) else name
            return fields[i].strip() if i < len(fields) else ""

        if kind == "committee_set":
            return any(g in self.genes for g in authority._items(cell("ensembl_gene_id")))
        if kind == "committee_withdrawn":
            into = [r.split("|")[0].strip() for r in authority._items(cell("merged"), ",")]
            return cell("id") in self.records or any(r in self.records for r in into)
        if kind == "mgi_ensembl":
            return cell(5) in self.genes
        if kind == "mgi_markers":
            return cell("MGI Accession ID") in self.records or any(
                r in self.records for r in authority._items(cell("Current MGI Accession ID (if withdrawn)"))
            )
        if kind == "ncbi_gene2ensembl":
            return cell("Ensembl_gene_identifier") in self.genes
        if kind == "ncbi_gene_info":
            return cell("GeneID") in self.records
        if kind == "ncbi_gene_history":
            return cell("GeneID") in self.records or cell("Discontinued_GeneID") in self.records
        return True  # UniProtKB's lists: cut by the graph's nodes already

    def _note(self, kind: str, fields: list[str], column: dict[str, int]) -> None:
        if kind == "committee_set":
            self.records.add(fields[column["id"]].strip())
        elif kind == "mgi_ensembl":
            self.records.add(fields[0].strip())
        elif kind == "ncbi_gene2ensembl":
            self.records.add(fields[column["GeneID"]].strip())


#: The order in which an organism's kinds are cut to a list of genes: a kind after the kinds whose records it follows.
_GENE_ORDER = ("committee_set", "mgi_ensembl", "ncbi_gene2ensembl", "committee_withdrawn", "mgi_markers",
               "ncbi_gene_info", "ncbi_gene_history", "uniprot_secondary", "uniprot_deleted")  # fmt: skip


def _cut_to_genes(kind: str, cut_file: str, target: str, gene_cut: GeneCut) -> int:
    """Cut an organism's cut file further to a list of genes; return the rows kept."""
    keep = gene_cut.keeper(kind)
    kept = 0
    with authority.open_text(cut_file) as handle:
        preamble, rows = authority._read(kind, handle)
        column = authority._columns(kind, preamble)
        with open(target, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
            for line in preamble:
                packed.write(line.encode("utf-8"))
            for line, fields in rows:
                if keep(fields, column):
                    packed.write(line.encode("utf-8"))
                    kept += 1
    return kept


# ---------------------------------------------------------------------------------------------- the manifest


def _cut_name(organism: str, address: str) -> str:
    base = address.rstrip("/").rsplit("/", 1)[-1].removesuffix(".gz")
    return f"{organism}__{base}.gz"


def make(
    organisms: Iterable[str], originals: str, out: str, graphs: dict[str, str], genes: dict[str, str]
) -> list[authority.SourceFile]:
    """Cut every organism's originals into *out* and return the manifest's files."""
    os.makedirs(out, exist_ok=True)
    made: list[authority.SourceFile] = []
    for organism in organisms:
        wanted = files_of(organism)
        nodes = None
        if any(w.cut.get("nodes") for w in wanted):
            if organism not in graphs:
                raise SystemExit(f"{organism}: its UniProtKB and VGNC files are cut by its graph's nodes: --graph.")
            from idtrack.graph.graph import TheGraph

            started = time.monotonic()
            nodes = authority.nodes_of_graph(TheGraph.load(graphs[organism]))
            print(f"{organism}: {len(nodes)} nodes of {graphs[organism]} ({time.monotonic() - started:.0f} s)")
        gene_cut = GeneCut(read_genes(genes[organism])) if organism in genes else None
        if gene_cut is not None:
            wanted = sorted(wanted, key=lambda w: _GENE_ORDER.index(w.kind))
        for w in wanted:
            path, row = original(originals, w.address)
            name = _cut_name(organism, w.address)
            target = os.path.join(out, name)
            started = time.monotonic()
            done = authority.cut(w.kind, w.cut, path, target, nodes if w.cut.get("nodes") else None)
            rows = done.rows
            if gene_cut is not None:
                rows = _cut_to_genes(w.kind, target, target + ".genes", gene_cut)
                os.replace(target + ".genes", target)
            made.append(
                authority.SourceFile(
                    organism=organism,
                    source=w.source,
                    licence=TERMS[w.source][0],
                    terms=TERMS[w.source][1],
                    kind=w.kind,
                    address=w.address,
                    date=_date(w.kind, path, row),
                    retrieved=row["time"],
                    bytes=int(row["bytes"]),
                    sha256=row["sha256"],
                    cut=w.cut,
                    file=name,
                    filtered_bytes=os.path.getsize(target),
                    filtered_sha256=authority.sha256_of(target),
                    rows=rows,
                    left_out_by_type=done.left_out_by_type,
                )
            )
            print(
                f"{organism}: {name} {rows} rows, {os.path.getsize(target)} bytes ({time.monotonic() - started:.0f} s)"
            )
    return made


def _pairs(values: list[str] | None, what: str) -> dict[str, str]:
    found = {}
    for value in values or []:
        organism, _, path = value.partition("=")
        if not path or organism not in ORGANISMS:
            raise SystemExit(f"--{what} takes <organism>=<path> with an organism of {sorted(ORGANISMS)}: {value!r}")
        found[organism] = path
    return found


def main(argv: list[str] | None = None) -> int:
    """Run the tool."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--originals", required=True, help="The folder of the fetched originals (kept; never fetched twice)."
    )
    parser.add_argument("--out", required=True, help="The folder of the cut files and the manifest.")
    parser.add_argument(
        "--address-base", action="append", default=[], help="Where the cut files are served (repeatable)."
    )
    parser.add_argument("--organism", action="append", help="An organism (repeatable; default: every organism).")
    parser.add_argument("--graph", action="append", help="<organism>=<graph file> for the cuts by the graph's nodes.")
    parser.add_argument("--genes", action="append", help="<organism>=<file of gene ids>: cut to those genes (tests).")
    parser.add_argument("--manifest", help="Where to write the manifest (default: <out>/authority_sources.json).")
    args = parser.parse_args(argv)
    organisms = args.organism or sorted(ORGANISMS)
    unknown = sorted(set(organisms) - set(ORGANISMS))
    if unknown:
        parser.error(f"unknown organisms {unknown}; known: {sorted(ORGANISMS)}")
    os.makedirs(args.originals, exist_ok=True)
    made = make(organisms, args.originals, args.out, _pairs(args.graph, "graph"), _pairs(args.genes, "genes"))
    manifest = args.manifest or os.path.join(args.out, "authority_sources.json")
    authority.write_manifest(manifest, args.address_base, made)
    with open(os.path.join(args.out, "NOTICE"), "w", encoding="utf-8") as handle:
        handle.write(authority.notice(made))
    print(f"{manifest}: {len(made)} files of {len(organisms)} organisms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
