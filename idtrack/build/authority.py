"""The records of the databases whose identifiers IDTrack reads, as files cut to an organism and as a table of a graph.

Beside Ensembl's record, a graph holds what the issuers of the identifiers it reads state about them, each statement
with its source and date (``au_*``, :py:meth:`idtrack.TheGraph.authority_links`): the naming committees' records
(HGNC's complete set and withdrawn records for human; MGI's marker list with its withdrawn markers and its pairs with
Ensembl for mouse; VGNC's set for the organisms it names), NCBI Gene's table, history and pairs with Ensembl, and
UniProtKB's secondary and deleted accessions. The statements decide no answer; they are what the readings of a later
version read.

**The files.** Each source publishes files that change daily. A version of IDTrack pins one fetch of them: the
maintainers' tool ``tools/make_authority_sources.py`` fetches every file once, cuts it to each organism
(:py:func:`cut`) and writes the manifest (:py:data:`MANIFEST_FILE`, shipped in the package): per cut file, its source,
the address and the date of the original, when it was retrieved, the original's bytes and sha256, and the cut file's
name, bytes and sha256. The cut files are served beside the release's graphs. A build (:py:func:`resolve`) looks for
each cut file of its organism in the repository's folder :py:data:`FOLDER`, else fetches it from a mirror or from the
manifest's addresses, and uses it only when its sha256 is the manifest's: two builds of one version read the same
statements, and a stranger's build gives the released graph. ``current=True`` fetches the sources' files of today
instead and cuts them in the build; the graph's record then names those files, and its digest differs.

**A cut** keeps the original's layout (its header or its preamble, then the rows kept) and is written compressed with
``gzip`` with no time and no name in its header, so that one cut of one file has one sha256. What it keeps (the key
``cut`` of a manifest's entry): the rows of one taxon (``{"taxon": 9606}``, NCBI's files, whose first column is the
taxon), and of NCBI's table of genes only the rows of a gene (``{"taxon": 9606, "types_left_out":
["biological-region"]}``, :py:data:`NCBI_TYPES_LEFT_OUT`); the markers of MGI whose type is a gene's
(``{"marker_types": [...]}``, :py:data:`MGI_GENE_TYPES`); the rows that name a node of the organism's graph
(``{"nodes": true}``: UniProtKB's lists, which hold every organism and no taxon, and VGNC's withdrawn records, whose
taxon column is empty); or every row (``{}``, a file of one organism). The table holds the records of genes: the rows a
cut leaves out by their type are counted in the manifest (``left_out_by_type``) and in the graph's record
(``authority_rows_left_out_by_type``).

**Terms.** Each entry of the manifest names its source's licence and the address of its terms; ``NOTICE``, written
beside the cut files (:py:func:`notice`), says for each file its source, licence, terms, original, date and what the cut
keeps.

**The statements** (:py:func:`statements`, by kind of file, :py:data:`KINDS`) are rows ``(node, node named, relation,
date)`` by strings, the relation a key of :py:data:`idtrack.results.AUTHORITY_RELATIONS` in its direction: a symbol to
the record whose approved or previous symbol or alias it is; a record to the record it was merged into or split into,
or to nothing where it was withdrawn; an NCBI gene id to the id that replaced it, or to nothing where it was
discontinued; a record, an NCBI gene id to the Ensembl gene stable id its source pairs it with (without version); a
secondary accession to its primary accession; a deleted accession to nothing. The date (``yyyymmdd``) is the one the
source gives for the statement where it gives one (a committee's approved symbol: ``date_symbol_changed``, else
``date_approved_reserved``; its previous symbols: ``date_symbol_changed``; NCBI's history: ``Discontinue_Date``), else
the file's date.

**In the graph** (:py:func:`table`): one node per string whoever names it. A string that is a node of the graph in
any letter case is that node; a string that is no node becomes a new external node, which carries no link; a string
that is an Ensembl id is left out (as the build leaves out an external id that is an Ensembl id), and a pair ends on the
base gene node of its stable id, or is left out where the graph has none. Each left-out row is counted in the record.
"""

from __future__ import annotations

import dataclasses
import datetime
import gzip
import hashlib
import io
import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import IO, Any, NamedTuple

from idtrack import _atomic, ids
from idtrack.errors import BuildError, IntegrityError
from idtrack.results import AUTHORITY_RELATIONS

LOGGER = logging.getLogger(__name__)

#: The manifest that ships with the package (written by ``tools/make_authority_sources.py``; never edited by hand).
MANIFEST_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "default_config",
                             "authority_sources.json")  # fmt: skip

#: The version of the manifest's layout (its key ``manifest_format``); a manifest of another layout is refused.
MANIFEST_FORMAT = 1

#: The folder of a repository that holds the cut files a build reads (and, under ``current/<date>``, the originals of
#: a build from today's files).
FOLDER = "authority_sources"

#: The sources a graph can hold, by the names the table gives them.
SOURCES: tuple[str, ...] = ("HGNC", "MGI", "VGNC", "RGD", "ZFIN", "NCBI Gene", "UniProtKB")

#: The kinds of file whose statements IDTrack reads: kind to what it is. Each has its reader in :py:func:`statements`.
KINDS: dict[str, str] = {
    "committee_set": (
        "A naming committee's complete set of approved records (HGNC's hgnc_complete_set.txt, VGNC's "
        "<species>_vgnc_gene_set_All.tsv): the record's id, approved symbol, previous symbols, aliases, dates and its "
        "Ensembl gene."
    ),
    "committee_withdrawn": (
        "A committee's withdrawn records (HGNC's withdrawn.txt, VGNC's all_vgnc_withdrawn.tsv): the record, withdrawn "
        "or merged or split, its last symbol and the records it went into."
    ),
    "mgi_markers": (
        "MGI's marker list with withdrawn markers (MRK_List1.rpt): each marker's id, symbol, status, type and "
        "synonyms; a withdrawn marker's symbol with the current markers it went into."
    ),
    "mgi_ensembl": "MGI's pairs of markers with Ensembl genes (MRK_ENSEMBL.rpt).",
    "ncbi_gene_info": "NCBI Gene's table of genes (gene_info): each gene id with its symbol and synonyms.",
    "ncbi_gene_history": (
        "NCBI Gene's history (gene_history): each discontinued gene id with the id that replaced it, or none, and "
        "the date."
    ),
    "ncbi_gene2ensembl": "NCBI Gene's own pairs of its gene ids with Ensembl genes (gene2ensembl).",
    "uniprot_secondary": "UniProtKB's secondary accessions with their primary accessions (sec_ac.txt).",
    "uniprot_deleted": "UniProtKB's deleted accessions (delac_sp.txt, delac_tr.txt).",
}

#: The types of MGI's markers that are genes (the column ``Marker Type`` of ``MRK_List1.rpt``). MGI's marker list
#: holds every kind of genome feature MGI names (DNA segments, QTLs, transgenes, cytogenetic markers, and some half a
#: million "Other Genome Feature" rows), and its marker type is the one statement of the file that says which are genes;
#: no other source states it. The tool cuts the list to these types (the manifest's ``cut``).
MGI_GENE_TYPES: tuple[str, ...] = ("Gene", "Pseudogene")

#: The types of NCBI's table of genes (the column ``type_of_gene`` of ``gene_info``) that are no genes. NCBI files
#: regulatory and other functional regions under gene ids of the type ``biological-region`` (human and mouse); the type
#: is the one statement of the file that says which rows are no genes. The tool cuts the table without them (the
#: manifest's ``cut``); ``gene_history`` states no type, and is cut by taxon alone.
NCBI_TYPES_LEFT_OUT: tuple[str, ...] = ("biological-region",)

#: The cuts IDTrack makes: the keys of a manifest's ``cut``, each set allowed.
_CUTS: tuple[frozenset[str], ...] = (
    frozenset(),
    frozenset({"taxon"}),
    frozenset({"taxon", "types_left_out"}),
    frozenset({"marker_types"}),
    frozenset({"nodes"}),
)

#: The relations whose node named is the base gene node of an Ensembl stable id.
_PAIR = "pairs_with_ensembl"

#: The relations without a node named.
_WITHOUT_NODE_NAMED = frozenset({"withdrawn", "discontinued", "deleted"})

_SEPARATOR = re.compile(r"^_{4,}(?:\s+_{4,})*$")
_RELEASE = re.compile(r"Release:\s+(?:\S+ of )?(\d{2}-[A-Za-z]{3}-\d{4})")


# ---------------------------------------------------------------------------------------------- the manifest


@dataclass(frozen=True)
class SourceFile:
    """One file of a source, cut to one organism, as a manifest lists it.

    Attributes:
        organism (str): The organism.
        source (str): The source (:py:data:`SOURCES`).
        licence (str): The licence under which the source publishes the file (``CC0 1.0``, ``CC BY 4.0``, ...).
        terms (str): The address of the source's page of terms.
        kind (str): The kind of file (:py:data:`KINDS`).
        address (str): Where the original was fetched from.
        date (str): The original's date (``yyyy-mm-dd``): the Last-Modified its server gave, else the date its content
            states, else the day it was retrieved.
        retrieved (str): When the original was fetched (UTC, ISO 8601).
        bytes (int): The original's size.
        sha256 (str): The sha256 of the original's bytes (of the file the address serves).
        cut (dict[str, Any]): What the cut keeps (the module's text, "A cut").
        file (str): The cut file's name, in a repository's :py:data:`FOLDER` and among the release's assets.
        filtered_bytes (int): The cut file's size.
        filtered_sha256 (str): The sha256 of the cut file's bytes.
        rows (int): The rows the cut file holds (beside its header or preamble).
        left_out_by_type (int): The rows of the organism that the cut leaves out by their type (records of no gene).
    """

    organism: str
    source: str
    licence: str
    terms: str
    kind: str
    address: str
    date: str
    retrieved: str
    bytes: int
    sha256: str
    cut: dict[str, Any]
    file: str
    filtered_bytes: int
    filtered_sha256: str
    rows: int
    left_out_by_type: int

    def __post_init__(self) -> None:
        """Refuse a file of a source, kind or cut IDTrack does not know, a date that is none, a name with a folder."""
        if self.source not in SOURCES:
            raise IntegrityError(f"An authority file's source {self.source!r} is not one of {list(SOURCES)}.")
        if self.kind not in KINDS:
            raise IntegrityError(f"An authority file's kind {self.kind!r} is not one of {list(KINDS)}.")
        if frozenset(self.cut) not in _CUTS:
            raise IntegrityError(f"An authority file's cut {self.cut!r} is not a cut IDTrack makes.")
        if not self.licence or not self.terms.startswith("https://"):
            raise IntegrityError(f"An authority file of {self.source} names no licence or no address of its terms.")
        _date_number(self.date)
        if os.path.basename(self.file) != self.file or not self.file:
            raise IntegrityError(f"An authority file's name {self.file!r} is not a plain file name.")

    @property
    def date_number(self) -> int:
        """The original's date as ``yyyymmdd``."""
        return _date_number(self.date)

    def entry(self) -> dict[str, Any]:
        """Return the file as an entry of the graph record's sources (:py:attr:`idtrack.graph.GraphRecord.sources`)."""
        return {
            "name": self.source,
            "address": self.address,
            "date": self.date,
            "retrieved": self.retrieved,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "filtered_sha256": self.filtered_sha256,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return the file as an entry of a manifest."""
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class Manifest:
    """The pinned files of the sources: where their cut files are served, and each cut file.

    Attributes:
        addresses (tuple[str, ...]): Addresses of folders that serve the cut files (each file at ``<address>/<file>``),
            tried in order.
        files (tuple[SourceFile, ...]): Every cut file, by organism, source, kind and address.
    """

    addresses: tuple[str, ...]
    files: tuple[SourceFile, ...]

    def of(self, organism: str) -> tuple[SourceFile, ...]:
        """Return the cut files of an organism (none for an organism the manifest does not list)."""
        return tuple(f for f in self.files if f.organism == organism)


def read_manifest(path: str | None = None) -> Manifest:
    """Read a manifest (by default the one shipped, :py:data:`MANIFEST_FILE`).

    Raises:
        IntegrityError: If the file is not a manifest of this layout, or lists one cut file twice.
    """
    path = MANIFEST_FILE if path is None else path
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or document.get("manifest_format") != MANIFEST_FORMAT:
        raise IntegrityError(f"{path} is not a manifest of the authorities' files of layout {MANIFEST_FORMAT}.")
    try:
        files = tuple(SourceFile(**{**entry, "cut": dict(entry["cut"])}) for entry in document["files"])
        addresses = tuple(str(a) for a in document["addresses"])
    except (KeyError, TypeError) as error:
        raise IntegrityError(f"{path} holds an entry that is not a file of a source ({error}).") from error
    names = [f.file for f in files]
    if len(set(names)) != len(names):
        raise IntegrityError(f"{path} lists a cut file twice.")
    order = sorted(files, key=_file_order)
    if list(files) != order:
        raise IntegrityError(f"{path} does not list its files by organism, source, kind and address.")
    return Manifest(addresses, files)


def write_manifest(path: str, addresses: Sequence[str], files: Iterable[SourceFile]) -> None:
    """Write a manifest: its files by organism, source, kind and address (``tools/make_authority_sources.py``)."""
    document = {
        "manifest_format": MANIFEST_FORMAT,
        "about": (
            "The files of the databases whose identifiers IDTrack reads, cut to each organism, that a build of this "
            "version reads (idtrack.build.authority). Written by tools/make_authority_sources.py; a cut file is read "
            "only when its sha256 is the entry's filtered_sha256."
        ),
        "addresses": list(addresses),
        "files": [f.to_dict() for f in sorted(files, key=_file_order)],
    }
    _atomic.write_text(path, _one_line_lists(json.dumps(document, indent=4, ensure_ascii=False)) + "\n")


#: A list of numbers or strings written one item per line.
_LIST = re.compile(r'(?m)^(?P<head>[ ]*"[^"\n]*": )\[\n(?P<items>(?:[ ]+(?:"[^"\n]*"|-?[0-9.]+),?\n)+)[ ]*\]')


def _one_line_lists(text: str) -> str:
    """Write each list of numbers or strings that fits in 80 characters on one line, as the repository's formatter does."""

    def fitted(found: re.Match[str]) -> str:
        items = [item.strip().rstrip(",") for item in found["items"].splitlines()]
        line = found["head"] + "[" + ", ".join(items) + "]"
        return line if len(line) + 1 <= 80 else found.group(0)

    return _LIST.sub(fitted, text)


def _file_order(f: SourceFile) -> tuple[str, str, str, str]:
    return (f.organism, f.source, f.kind, f.address)


def _date_number(date: str) -> int:
    try:
        return int(datetime.date.fromisoformat(date).strftime("%Y%m%d"))
    except (TypeError, ValueError) as error:
        raise IntegrityError(f"An authority file's date {date!r} is not a date yyyy-mm-dd.") from error


def expected_entries(organism: str, manifest: Manifest | None = None) -> tuple[dict[str, Any], ...]:
    """Return the record's sources of a graph of the organism built from the pinned files (none, if none is listed).

    The entries are those of :py:meth:`SourceFile.entry`, in the manifest's order; a graph file whose record holds
    others is another graph (:py:data:`idtrack.graph.record.IDENTITY_FIELDS`).
    """
    listed = read_manifest() if manifest is None else manifest
    return tuple(f.entry() for f in listed.of(organism))


def kept_rows(f: SourceFile) -> str:
    """Return in words which rows of its original a cut file keeps."""
    spec = f.cut
    if "nodes" in spec:
        return f"the rows that name an identifier the graph of {f.organism} holds from Ensembl's tables"
    if "marker_types" in spec:
        return f"the markers of the types {', '.join(spec['marker_types'])}"
    if "taxon" in spec:
        words = f"the rows of the taxon {spec['taxon']} ({f.organism})"
        if "types_left_out" in spec:
            words += f", without the types {', '.join(spec['types_left_out'])}"
        return words
    return f"every row (a file of {f.organism} alone)"


def notice(files: Iterable[SourceFile]) -> str:
    """Return the text of ``NOTICE``, which goes with the cut files wherever they are served.

    For each source, its licence and the address of its terms; then for each cut file, its original, the original's
    date, and that it is cut to one organism and to which rows (:py:func:`kept_rows`).
    """
    listed = sorted(files, key=_file_order)
    lines = [
        "The files beside this notice are files of the databases whose identifiers IDTrack reads, each cut to one",
        "organism by tools/make_authority_sources.py of IDTrack: each keeps the header of its original and some of its",
        "rows, unchanged. They are redistributed under the licences of their sources.",
        "",
    ]
    for source in sorted({f.source for f in listed}):
        first = next(f for f in listed if f.source == source)
        lines += [f"{source}: {first.licence}; terms: {first.terms}"]
        for f in listed:
            if f.source == source:
                lines.append(f"  {f.file}: cut from {f.address} ({f.date}) to {kept_rows(f)}.")
        lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------- reading the files


def open_text(path: str) -> IO[str]:
    """Open a file of a source as text, through ``gzip`` where it is compressed (by its first two bytes)."""
    with open(path, "rb") as probe:
        compressed = probe.read(2) == b"\x1f\x8b"
    if compressed:
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", newline="")
    return open(path, encoding="utf-8", newline="")


def sha256_of(path: str) -> str:
    """Return the sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class _Layout(NamedTuple):
    """How a file of a kind is laid out: its lines before the rows, and how a row is split."""

    preamble: Callable[[list[str]], bool]  # whether the lines read so far end the preamble
    split: Callable[[str], list[str]]


def _tab(line: str) -> list[str]:
    return line.rstrip("\r\n").split("\t")


def _spaces(line: str) -> list[str]:
    return line.split()


def _one_line(lines: list[str]) -> bool:
    return len(lines) == 1


def _no_line(lines: list[str]) -> bool:
    return True


def _to_separator(lines: list[str]) -> bool:
    return bool(lines) and _SEPARATOR.match(lines[-1].strip()) is not None


_LAYOUTS: dict[str, _Layout] = {
    "committee_set": _Layout(_one_line, _tab),
    "committee_withdrawn": _Layout(_one_line, _tab),
    "mgi_markers": _Layout(_one_line, _tab),
    "mgi_ensembl": _Layout(_no_line, _tab),
    "ncbi_gene_info": _Layout(_one_line, _tab),
    "ncbi_gene_history": _Layout(_one_line, _tab),
    "ncbi_gene2ensembl": _Layout(_one_line, _tab),
    "uniprot_secondary": _Layout(_to_separator, _spaces),
    "uniprot_deleted": _Layout(_to_separator, _spaces),
}


def _read(kind: str, handle: IO[str]) -> tuple[list[str], Iterator[tuple[str, list[str]]]]:
    """Return a file's preamble lines and an iterator of its rows (each as its line and its fields)."""
    layout = _LAYOUTS[kind]
    preamble: list[str] = []
    if layout.preamble is not _no_line:
        for line in handle:
            preamble.append(line)
            if layout.preamble(preamble):
                break
        else:
            raise BuildError(f"A file of kind {kind!r} ends before its rows begin.")

    def rows() -> Iterator[tuple[str, list[str]]]:
        for line in handle:
            if not line.strip() or line.startswith("-----"):
                continue  # UniProt's files end with a rule
            yield line, layout.split(line)

    return preamble, rows()


def _columns(kind: str, preamble: list[str]) -> dict[str, int]:
    """Return the positions of the columns a kind's reader uses, from the file's header."""
    if kind in ("mgi_ensembl", "uniprot_secondary", "uniprot_deleted"):
        return {}
    header = [name.strip() for name in _tab(preamble[-1])]
    position = {name: i for i, name in enumerate(header)}
    wanted: Sequence[str] = {
        "committee_set": ("symbol", "alias_symbol", "prev_symbol", "date_approved_reserved", "date_symbol_changed",
                          "ensembl_gene_id"),
        "committee_withdrawn": ("STATUS", "WITHDRAWN_SYMBOL"),
        "mgi_markers": ("MGI Accession ID", "Marker Symbol", "Status", "Marker Type", "Marker Synonyms (pipe-separated)",
                        "Current MGI Accession ID (if withdrawn)"),
        "ncbi_gene_info": ("#tax_id", "GeneID", "Symbol", "Synonyms"),
        "ncbi_gene_history": ("#tax_id", "GeneID", "Discontinued_GeneID", "Discontinue_Date"),
        "ncbi_gene2ensembl": ("#tax_id", "GeneID", "Ensembl_gene_identifier"),
    }[kind]  # fmt: skip
    missing = [name for name in wanted if name not in position]
    if missing:
        raise BuildError(f"A file of kind {kind!r} lacks the columns {missing} (its header: {header}).")
    found = {name: position[name] for name in wanted}
    if kind == "ncbi_gene_info" and "type_of_gene" in position:  # read by a cut by type (:py:func:`_typed`)
        found["type_of_gene"] = position["type_of_gene"]
    if kind == "committee_set":
        found["id"] = 0  # hgnc_id, vgnc_id
        if header[0] not in ("hgnc_id", "vgnc_id"):
            raise BuildError(f"A committee's set starts with the column {header[0]!r}, not its record id.")
    if kind == "committee_withdrawn":
        ids_ = [i for i, name in enumerate(header) if name.endswith("_ID") and name != "TAXON_ID"]
        merged = [i for i, name in enumerate(header) if name.startswith("MERGED_INTO_REPORT")]
        if len(ids_) != 1 or len(merged) != 1:
            raise BuildError(f"A committee's withdrawn records have no one id and one merge column: {header}.")
        found["id"], found["merged"] = ids_[0], merged[0]
        if "TAXON_ID" in position:
            found["TAXON_ID"] = position["TAXON_ID"]
    return found


def _field(fields: list[str], position: int) -> str:
    return fields[position].strip() if position < len(fields) else ""


def _items(value: str, separator: str = "|") -> list[str]:
    """Return the items of a list cell (``"A|B"``, quoted or not; ``-`` and empty for none)."""
    value = value.strip().strip('"').strip()
    if value in ("", "-"):
        return []
    return [item.strip() for item in value.split(separator) if item.strip() and item.strip() != "-"]


def _day(value: str) -> int | None:
    """Return a cell's date (``yyyy-mm-dd`` or ``yyyymmdd``) as ``yyyymmdd``; ``None`` where it holds none."""
    value = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return int(value.replace("-", ""))
    if re.fullmatch(r"\d{8}", value):
        return int(value)
    return None


class Statement(NamedTuple):
    """One statement of a source by strings: about ``node``, naming ``named`` (``None``: nothing), with its date."""

    node: str
    named: str | None
    relation: str
    date: int


def statements(
    kind: str,
    path: str,
    file_date: int,
    keep: Callable[[list[str], dict[str, int]], bool] | None = None,
    left_out: list[int] | None = None,
) -> Iterator[Statement]:
    """Return the statements of a file of a kind, in the file's order (the module's text, "The statements").

    Args:
        kind: The kind of file (:py:data:`KINDS`).
        path: The file (cut or original; compressed or not).
        file_date: The file's date (``yyyymmdd``), the date of a statement for which the source gives none.
        keep: Read only the rows it keeps (by a row's fields and the positions of the columns).
        left_out: A list of one number, raised by every row *keep* leaves out.

    Raises:
        BuildError: If the file is not laid out as its kind.
    """
    with open_text(path) as handle:
        preamble, rows = _read(kind, handle)
        column = _columns(kind, preamble)
        if keep is not None:
            rows = _kept(rows, column, keep, left_out)
        yield from _STATEMENTS[kind](rows, column, file_date)


def _kept(
    rows: Iterator[tuple[str, list[str]]],
    column: dict[str, int],
    keep: Callable[[list[str], dict[str, int]], bool],
    left_out: list[int] | None,
) -> Iterator[tuple[str, list[str]]]:
    for line, fields in rows:
        if keep(fields, column):
            yield line, fields
        elif left_out is not None:
            left_out[0] += 1


def _committee_set(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        record = _field(fields, column["id"])
        if not record:
            continue
        symbol = _field(fields, column["symbol"])
        changed = _day(_field(fields, column["date_symbol_changed"]))
        approved = changed or _day(_field(fields, column["date_approved_reserved"])) or file_date
        if symbol:
            yield Statement(symbol, record, "approved_symbol", approved)
        for previous in _items(_field(fields, column["prev_symbol"])):
            yield Statement(previous, record, "previous_symbol", changed or file_date)
        for alias in _items(_field(fields, column["alias_symbol"])):
            yield Statement(alias, record, "alias", file_date)
        for gene in _items(_field(fields, column["ensembl_gene_id"])):
            yield Statement(record, gene, _PAIR, file_date)


def _committee_withdrawn(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        record = _field(fields, column["id"])
        if not record:
            continue
        status = _field(fields, column["STATUS"])
        symbol = _field(fields, column["WITHDRAWN_SYMBOL"])
        if symbol:
            yield Statement(symbol, record, "approved_symbol", file_date)
        if status == "Entry Withdrawn":
            yield Statement(record, None, "withdrawn", file_date)
        elif status == "Merged/Split":
            # "HGNC:4206|OPN1MW|Approved, HGNC:9936|OPN1LW|Approved": the records it went into
            into = [report.split("|")[0].strip() for report in _items(_field(fields, column["merged"]), ",")]
            into = [r for r in into if r]
            relation = "merged_into" if len(into) == 1 else "split_into"
            for target in into:
                yield Statement(record, target, relation, file_date)
        else:
            raise BuildError(f"A committee's withdrawn record {record} has the status {status!r}, which IDTrack does "
                             "not read.")  # fmt: skip


def _mgi_markers(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        status = _field(fields, column["Status"])
        symbol = _field(fields, column["Marker Symbol"])
        if status == "O":
            record = _field(fields, column["MGI Accession ID"])
            if symbol:
                yield Statement(symbol, record, "approved_symbol", file_date)
            for synonym in _items(_field(fields, column["Marker Synonyms (pipe-separated)"])):
                yield Statement(synonym, record, "alias", file_date)
        elif status == "W":
            # A withdrawn marker has no id of its own: its symbol is a previous symbol of the markers it went into
            # (none where MGI names none; the reader of the file counts those, :py:func:`unexpressed`).
            for record in _items(_field(fields, column["Current MGI Accession ID (if withdrawn)"])):
                yield Statement(symbol, record, "previous_symbol", file_date)
        else:
            raise BuildError(f"An MGI marker has the status {status!r}, which IDTrack does not read.")


def _mgi_ensembl(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        record, gene = _field(fields, 0), _field(fields, 5)
        if record and gene:
            yield Statement(record, gene, _PAIR, file_date)


def _ncbi_gene_info(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        gene = _field(fields, column["GeneID"])
        symbol = _field(fields, column["Symbol"])
        if symbol and symbol != "-":
            yield Statement(symbol, gene, "approved_symbol", file_date)
        for synonym in _items(_field(fields, column["Synonyms"])):
            yield Statement(synonym, gene, "alias", file_date)


def _ncbi_gene_history(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        old = _field(fields, column["Discontinued_GeneID"])
        new = _field(fields, column["GeneID"])
        date = _day(_field(fields, column["Discontinue_Date"])) or file_date
        if new == "-":
            yield Statement(old, None, "discontinued", date)
        else:
            yield Statement(old, new, "replaced_by", date)


def _ncbi_gene2ensembl(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    seen: set[tuple[str, str]] = set()
    for _line, fields in rows:
        pair = (_field(fields, column["GeneID"]), ids.stable_id_of(_field(fields, column["Ensembl_gene_identifier"])))
        if pair[1] and pair[1] != "-" and pair not in seen:  # one row per transcript and protein: one pair per gene
            seen.add(pair)
            yield Statement(pair[0], pair[1], _PAIR, file_date)


def _uniprot_secondary(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        if len(fields) != 2:
            raise BuildError(f"A row of UniProtKB's secondary accessions is not two accessions: {fields}.")
        yield Statement(fields[0], fields[1], "secondary_of", file_date)


def _uniprot_deleted(rows: Iterator, column: dict[str, int], file_date: int) -> Iterator[Statement]:
    for _line, fields in rows:
        if len(fields) != 1:
            raise BuildError(f"A row of UniProtKB's deleted accessions is not one accession: {fields}.")
        yield Statement(fields[0], None, "deleted", file_date)


_STATEMENTS: dict[str, Callable[[Iterator, dict[str, int], int], Iterator[Statement]]] = {
    "committee_set": _committee_set,
    "committee_withdrawn": _committee_withdrawn,
    "mgi_markers": _mgi_markers,
    "mgi_ensembl": _mgi_ensembl,
    "ncbi_gene_info": _ncbi_gene_info,
    "ncbi_gene_history": _ncbi_gene_history,
    "ncbi_gene2ensembl": _ncbi_gene2ensembl,
    "uniprot_secondary": _uniprot_secondary,
    "uniprot_deleted": _uniprot_deleted,
}


def unexpressed(kind: str, path: str) -> dict[str, int]:
    """Count what a file of a kind states and the table's relations cannot hold (none for most kinds).

    MGI's withdrawn markers that name no current marker have no record id and no successor: a symbol withdrawn into
    nothing, which no relation states (``withdrawn`` is a record's).
    """
    if kind != "mgi_markers":
        return {}
    counted = 0
    with open_text(path) as handle:
        preamble, rows = _read(kind, handle)
        column = _columns(kind, preamble)
        for _line, fields in rows:
            if _field(fields, column["Status"]) == "W" and not _items(
                _field(fields, column["Current MGI Accession ID (if withdrawn)"])
            ):
                counted += 1
    return {"mgi_withdrawn_symbols_without_successor": counted}


def file_date(kind: str, path: str) -> str | None:
    """Return the date a file's content states (UniProtKB's ``Release:`` line), else ``None``."""
    if not kind.startswith("uniprot_"):
        return None
    with open_text(path) as handle:
        preamble, _rows = _read(kind, handle)
    for line in preamble:
        found = _RELEASE.search(line)
        if found:
            return datetime.datetime.strptime(found.group(1), "%d-%b-%Y").date().isoformat()
    return None


# ---------------------------------------------------------------------------------------------- cutting a file


class Cut(NamedTuple):
    """What a cut kept: its rows, and the rows of the organism it left out by their type."""

    rows: int
    left_out_by_type: int


def cut(kind: str, spec: Mapping[str, Any], original: str, target: str, nodes: Collection[str] | None = None) -> Cut:
    """Cut a file of a source to one organism and write it compressed, keeping its header or preamble.

    Args:
        kind: The kind of file (:py:data:`KINDS`).
        spec: What the cut keeps (the module's text, "A cut").
        original: The original file (compressed or not).
        target: The cut file to write (``gzip`` with no time and no name in its header).
        nodes: For ``{"nodes": true}``: the names of the graph's nodes, in lower case.

    Returns:
        Cut: The rows kept, and the rows of the organism left out by their type.

    Raises:
        BuildError: If the spec is not a cut of this kind, or a cut by nodes is given no nodes.
    """
    keep = _keeper(kind, spec, nodes)
    typed = _typed(kind, spec)
    kept = left_out = 0
    with open_text(original) as handle, _atomic.replacing(target) as temporary:
        preamble, rows = _read(kind, handle)
        column = _columns(kind, preamble)
        with open(temporary, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as packed:
            for line in preamble:
                packed.write(line.encode("utf-8"))
            for line, fields in rows:
                if not keep(fields, column):
                    continue
                if typed is not None and not typed(fields, column):
                    left_out += 1
                    continue
                packed.write(line.encode("utf-8"))
                kept += 1
    return Cut(kept, left_out)


def _typed(kind: str, spec: Mapping[str, Any]) -> Callable[[list[str], dict[str, int]], bool] | None:
    """Return whether a row of the organism is of a type the cut keeps (``None``: a cut by no type)."""
    if "marker_types" in spec:
        if kind != "mgi_markers":
            raise BuildError(f"A file of kind {kind!r} has no marker types.")
        types = frozenset(spec["marker_types"])
        return lambda fields, column: _field(fields, column["Marker Type"]) in types
    if "types_left_out" in spec:
        if kind != "ncbi_gene_info":
            raise BuildError(f"A file of kind {kind!r} has no type of gene.")
        left_out = frozenset(spec["types_left_out"])

        def typed(fields: list[str], column: dict[str, int]) -> bool:
            if "type_of_gene" not in column:
                raise BuildError("NCBI's table of genes has no column type_of_gene to cut it by.")
            return _field(fields, column["type_of_gene"]) not in left_out

        return typed
    return None


def _keeper(
    kind: str, spec: Mapping[str, Any], nodes: Collection[str] | None
) -> Callable[[list[str], dict[str, int]], bool]:
    if not spec:
        return lambda fields, column: True
    if "taxon" in spec:
        taxon = str(int(spec["taxon"]))
        if kind == "committee_withdrawn":
            raise BuildError("A committee's withdrawn records name no taxon: they are cut by the graph's nodes.")
        return lambda fields, column: _field(fields, 0) == taxon
    if "marker_types" in spec:
        return lambda fields, column: True  # one organism's file: its rows are cut by type (:py:func:`_typed`)
    if spec.get("nodes"):
        if nodes is None:
            raise BuildError(f"A cut of a file of kind {kind!r} by the graph's nodes needs the graph's nodes.")
        if kind == "committee_withdrawn":
            return lambda fields, column: _field(fields, column["id"]).lower() in nodes
        if kind in ("uniprot_secondary", "uniprot_deleted"):
            return lambda fields, column: any(field.lower() in nodes for field in fields)
        raise BuildError(f"A file of kind {kind!r} is not cut by the graph's nodes.")
    raise BuildError(f"{dict(spec)!r} is not a cut IDTrack makes.")


# ---------------------------------------------------------------------------------------------- finding the files


@dataclass(frozen=True)
class Resolved:
    """The files of the sources a build reads, each with where it lies.

    Attributes:
        organism (str): The organism.
        current (bool): The files are the sources' files of today, not the pinned ones.
        files (tuple[SourceFile, ...]): The files, in the manifest's order. For today's files, the cut's fields
            (``file``, ``filtered_bytes``, ``filtered_sha256``, ``rows``) are filled by :py:meth:`prepare`.
        paths (dict[str, str]): A file's name (``file``) to the local cut file; for today's files before
            :py:meth:`prepare`, the original.
        folder (str): Where cut files are written (today's files).
    """

    organism: str
    current: bool
    files: tuple[SourceFile, ...]
    paths: dict[str, str]
    folder: str

    def entries(self) -> tuple[dict[str, Any], ...]:
        """Return the record's sources (:py:meth:`SourceFile.entry`)."""
        return tuple(f.entry() for f in self.files)

    @property
    def sources(self) -> list[str]:
        """The sources of the files, sorted (the table's list of sources)."""
        return sorted({f.source for f in self.files})

    def prepare(self, nodes: Collection[str]) -> Resolved:
        """Return the files cut to the organism (today's files are cut here; pinned files are cut already).

        Args:
            nodes: The names of the graph's nodes in lower case (the cut by nodes).
        """
        if not self.current:
            return self
        files, paths = [], {}
        for f in self.files:
            target = os.path.join(self.folder, f.file)
            done = cut(f.kind, f.cut, self.paths[f.file], target, nodes if f.cut.get("nodes") else None)
            made = dataclasses.replace(
                f,
                filtered_bytes=os.path.getsize(target),
                filtered_sha256=sha256_of(target),
                rows=done.rows,
                left_out_by_type=done.left_out_by_type,
            )
            files.append(made)
            paths[f.file] = target
        return dataclasses.replace(self, files=tuple(files), paths=paths)


def resolve(
    organism: str,
    repository: str,
    *,
    source: str | None = None,
    current: bool = False,
    manifest: Manifest | None = None,
    fetcher: Callable[[str, str], dict[str, Any]] | None = None,
) -> Resolved:
    """Find the files of the sources an organism's build reads (the module's text, "The files").

    Pinned files: each cut file of the manifest is read from ``<repository>/authority_sources/<file>``; a file not
    there is fetched into it from *source* (a folder, a ``file://`` address or an ``https://`` address of a folder),
    else from the manifest's addresses, and kept only when its sha256 is the manifest's. Today's files
    (*current*): each original the manifest names is fetched from its address into
    ``<repository>/authority_sources/current/<today>/`` (once a day; never replaced), and cut in the build.

    Args:
        organism: The organism.
        repository: The build's repository.
        source: A mirror of the cut files.
        current: Read the sources' files of today.
        manifest: The manifest (by default the one shipped).
        fetcher: Fetches an address into a file and returns ``{"last_modified": date or None}`` (by default over
            HTTPS, :py:func:`fetch`).

    Returns:
        Resolved: The files (none for an organism the manifest does not list).

    Raises:
        BuildError: If a cut file is in the repository with other bytes than the manifest's, or no address serves it.
    """
    listed = read_manifest() if manifest is None else manifest
    files = listed.of(organism)
    folder = os.path.join(repository, FOLDER)
    fetcher = fetch if fetcher is None else fetcher
    if not files:
        return Resolved(organism, current, (), {}, folder)
    os.makedirs(folder, exist_ok=True)
    if current:
        return _today(organism, files, folder, fetcher)
    paths: dict[str, str] = {}
    for f in files:
        target = os.path.join(folder, f.file)
        if os.path.isfile(target):
            found = sha256_of(target)
            if found != f.filtered_sha256:
                raise BuildError(
                    f"The repository holds {target} with the sha256 {found}, not the manifest's {f.filtered_sha256}: "
                    "another file, which is not replaced. Move it away, or build in another repository."
                )
            paths[f.file] = target
            continue
        addresses = [source] if source is not None else list(listed.addresses)
        if not addresses:
            raise BuildError(
                f"The file {f.file} of {f.source} ({organism}) is not in {folder}, and this version's manifest lists "
                "no address that serves it (a release attaches the files and names their addresses). Name a folder or "
                "the address of a folder that holds the files: `idtrack build ... --authority-source <folder>` "
                f"(`authority_source=` of `API.build`), or copy them into {folder}."
            )
        failures: list[str] = []
        for base in addresses:
            address = _address(base, f.file)
            try:
                with _atomic.replacing(target) as temporary:
                    fetcher(address, temporary)
                    found = sha256_of(temporary)
                    if found != f.filtered_sha256:
                        raise BuildError(f"its sha256 is {found}, not {f.filtered_sha256}")
            except Exception as error:  # noqa: BLE001 - any failure of one address: the next one is tried
                failures.append(f"{address}: {type(error).__name__}: {error}")
                continue
            paths[f.file] = target
            break
        else:
            raise BuildError(
                f"The file {f.file} of {f.source} ({organism}) could not be had: "
                + "; ".join(failures)
                + f". Name a folder or the address of a folder that holds the files: `idtrack build ... "
                f"--authority-source <folder>` (`authority_source=` of `API.build`), or copy them into {folder}."
            )
    return Resolved(organism, False, files, paths, folder)


def _today(
    organism: str, files: Sequence[SourceFile], folder: str, fetcher: Callable[[str, str], dict[str, Any]]
) -> Resolved:
    """Fetch the originals the manifest names, as their sources serve them today, for a build that cuts them."""
    today = datetime.datetime.now(datetime.UTC)
    day = os.path.join(folder, "current", today.strftime("%Y-%m-%d"))
    os.makedirs(day, exist_ok=True)
    made: list[SourceFile] = []
    paths: dict[str, str] = {}
    fetched: dict[str, SourceFile] = {}
    for f in files:
        original = os.path.join(day, _name_of_address(f.address))
        known = fetched.get(f.address)
        if known is None:
            index = original + ".json"
            if os.path.isfile(original) and os.path.isfile(index):
                with open(index, encoding="utf-8") as handle:
                    about = json.load(handle)
            else:
                with _atomic.replacing(original) as temporary:
                    answer = fetcher(f.address, temporary)
                about = {
                    "retrieved": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "last_modified": answer.get("last_modified"),
                    "bytes": os.path.getsize(original),
                    "sha256": sha256_of(original),
                }
                with _atomic.replacing(index) as temporary, open(temporary, "w", encoding="utf-8") as handle:
                    json.dump(about, handle)
            date = about["last_modified"] or file_date(f.kind, original) or about["retrieved"][:10]
            known = dataclasses.replace(
                f, date=date, retrieved=about["retrieved"], bytes=int(about["bytes"]), sha256=about["sha256"]
            )
            fetched[f.address] = known
        entry = dataclasses.replace(
            f, date=known.date, retrieved=known.retrieved, bytes=known.bytes, sha256=known.sha256,
            filtered_bytes=0, filtered_sha256="", rows=0, left_out_by_type=0,
        )  # fmt: skip
        made.append(entry)
        paths[f.file] = original
    return Resolved(organism, True, tuple(made), paths, day)


def _name_of_address(address: str) -> str:
    """Return the local name of an original: its address without the scheme, ``/`` as ``__``."""
    return re.sub(r"^[a-z]+://", "", address).replace("/", "__")


def _address(base: str, name: str) -> str:
    """Return where a mirror (a folder, a ``file://`` or an ``https://`` address of a folder) serves a file."""
    base = base.strip().removeprefix("file://")
    if "://" in base:
        return base.rstrip("/") + "/" + name
    return os.path.join(base, name)


def fetch(address: str, target: str) -> dict[str, Any]:
    """Copy an address (a local file, or HTTPS with a generic client name) into *target*.

    Returns:
        dict: ``{"last_modified": yyyy-mm-dd or None}``, the server's Last-Modified.
    """
    if "://" not in address:
        if not os.path.isfile(address):
            raise FileNotFoundError(f"no file {address}")
        shutil.copyfile(address, target)
        return {"last_modified": None}
    import email.utils

    import requests

    from idtrack import __version__

    with requests.get(
        address, stream=True, timeout=(15.0, 60.0), headers={"User-Agent": f"idtrack/{__version__}"}
    ) as answer:
        answer.raise_for_status()
        with open(target, "wb") as handle:
            for block in answer.iter_content(chunk_size=1 << 20):
                handle.write(block)
        modified = answer.headers.get("Last-Modified")
    date = None
    if modified:
        date = email.utils.parsedate_to_datetime(modified).date().isoformat()
    return {"last_modified": date}


# ---------------------------------------------------------------------------------------------- the table


def nodes_of_graph(graph: Any) -> set[str]:
    """Return the names, in lower case, of the nodes a build has before it adds the authorities' (the cut by nodes).

    They are the graph's identifiers (its Ensembl ids and the external ids that carry a link) and the nodes its tables
    of keys name (labels and records); a node that only the authorities' table names is left out, so that a graph built
    with that table gives the nodes of the graph built without it.

    Args:
        graph: A loaded graph (:py:class:`idtrack.TheGraph`).
    """
    store = graph._frozen()
    keep = store.identifiers().copy()
    for table, columns in (
        (store.key_labels, ("label", "key")),
        (store.key_holders, ("key",)),
        (store.meanings, ("label", "key")),
    ):
        if table is None:
            continue
        for name in columns:
            numbers = getattr(table, name)
            keep[numbers[numbers >= 0]] = True
    return {name.lower() for name, kept in zip(store.names, keep.tolist()) if kept}


class Plan(NamedTuple):
    """The statements of a build's sources, by strings.

    ``rows`` are ``(source, node, node named, relation, date)``, by strings; ``strings`` are the strings the rows name
    (but the Ensembl stable ids of the pairs), first seen first; ``counts`` is what the files state that the table
    cannot hold, by reason.
    """

    rows: list[tuple[str, str, str | None, str, int]]
    strings: list[str]
    counts: dict[str, int]


def plan(resolved: Resolved, nodes: Collection[str] | None = None) -> Plan:
    """Read every statement of a build's files (prepared: :py:meth:`Resolved.prepare`).

    Args:
        resolved: The files.
        nodes: The names of the nodes of the graph built from Ensembl's tables, in lower case: a file cut by the
            graph's nodes is read again through its cut (the rows a graph of other tables would add are counted,
            ``authority_rows_outside_graph``, and left out).
    """
    rows: list[tuple[str, str, str | None, str, int]] = []
    strings: dict[str, None] = {}
    counts: dict[str, int] = {
        "authority_rows_outside_graph": 0,
        "authority_rows_left_out_by_type": sum(f.left_out_by_type for f in resolved.files),
    }
    for f in resolved.files:
        path = resolved.paths[f.file]
        keep = _keeper(f.kind, f.cut, nodes) if f.cut.get("nodes") else None
        left_out = [0]
        for s in statements(f.kind, path, f.date_number, keep, left_out):
            rows.append((f.source, s.node, s.named, s.relation, s.date))
            strings.setdefault(s.node)
            if s.named is not None and s.relation != _PAIR:
                strings.setdefault(s.named)
        counts["authority_rows_outside_graph"] += left_out[0]
        for reason, n in unexpressed(f.kind, path).items():
            counts[reason] = counts.get(reason, 0) + n
    return Plan(rows, list(strings), counts)


def table(
    built: Plan, node_of: Mapping[str, int], base_of: Mapping[str, int], sources: Sequence[str]
) -> tuple[list[tuple[int, int, str, int, int]], dict[str, int]]:
    """Return the rows of the table ``au_*`` by node numbers, with the counts of the rows left out.

    Args:
        built: The statements (:py:func:`plan`).
        node_of: A string's node (the build's resolution: the module's text, "In the graph"); a string it lacks is
            an Ensembl id, and its rows are left out.
        base_of: An Ensembl gene stable id to its base gene node.
        sources: The sources of the table.

    Returns:
        tuple: ``(rows, counts)``: rows ``(src, dst, source, relation position, date)``, each key ``(src, source,
        relation, dst)`` once with its earliest date; the counts of what was left out, by reason.
    """
    position = {name: i for i, name in enumerate(AUTHORITY_RELATIONS)}
    known = set(sources)
    best: dict[tuple[int, str, int, int], int] = {}
    counts = {"authority_pairs_without_gene": 0, "authority_strings_of_ensembl": 0, "authority_repeated_statements": 0}
    for source, node, named, relation, date in built.rows:
        if source not in known:
            raise IntegrityError(f"A statement of {source} in a table of the sources {list(sources)}.")
        src = node_of.get(node)
        if src is None:
            counts["authority_strings_of_ensembl"] += 1
            continue
        if relation == _PAIR:
            dst = base_of.get(ids.stable_id_of(named)) if named is not None else None
            if dst is None:
                counts["authority_pairs_without_gene"] += 1
                continue
        elif named is None:
            dst = -1
        else:
            found = node_of.get(named)
            if found is None:
                counts["authority_strings_of_ensembl"] += 1
                continue
            dst = found
        key = (src, source, position[relation], dst)
        have = best.get(key)
        if have is not None:
            counts["authority_repeated_statements"] += 1
            if have <= date:
                continue
        best[key] = date
    rows = [(src, dst, source, relation, date) for (src, source, relation, dst), date in best.items()]
    return rows, counts


__all__ = [
    "Cut",
    "FOLDER",
    "KINDS",
    "MANIFEST_FILE",
    "MANIFEST_FORMAT",
    "MGI_GENE_TYPES",
    "Manifest",
    "NCBI_TYPES_LEFT_OUT",
    "Plan",
    "Resolved",
    "SOURCES",
    "SourceFile",
    "Statement",
    "cut",
    "expected_entries",
    "fetch",
    "file_date",
    "kept_rows",
    "nodes_of_graph",
    "notice",
    "open_text",
    "plan",
    "read_manifest",
    "resolve",
    "sha256_of",
    "statements",
    "table",
    "unexpressed",
    "write_manifest",
]
