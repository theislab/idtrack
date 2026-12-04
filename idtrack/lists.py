"""Reading the gene lists people have: a file or a table in, a :py:class:`idtrack.results.GeneList` out, no graph.

:py:func:`read_gene_list` reads a 10x feature file (``genes.tsv`` of Cell Ranger 1 and 2, ``features.tsv.gz`` of
Cell Ranger 3 and later), a 10x matrix folder (its feature file, with each feature's counts summed over cells), a 10x
HDF5 matrix (``.h5``), the ``var`` of an AnnData file (``.h5ad``), a GEO series matrix (its table's row names), a GMT
file of gene sets, a delimited text file with or without a header, a plain list of one identifier per line, a pandas
DataFrame or Series, or a sequence of strings. Every rule is a rule of the file's form, decided without a graph, and
every decision is written in :py:attr:`idtrack.results.GeneList.source`:

1. A file is gzip-compressed when it begins with gzip's magic bytes, whatever its name; an HDF5 file is known by its
   signature, and it is an AnnData file when it holds a group ``var``, a 10x matrix when it holds ``matrix/features``
   (Cell Ranger 3 and later) or a group per genome with ``genes`` and ``gene_names`` (Cell Ranger 2).
2. A text file is a GEO series matrix when it holds a line ``!series_matrix_table_begin``; a GMT file when its lines
   hold three tab-separated fields or more and not all lines as many (each line a gene set: its name, a description,
   its genes), or when its name ends in ``.gmt``; else a table. Lines that begin with ``#`` before the first other line
   are comments.
3. The delimiter of a table is the one of tab, comma and semicolon that splits each of the first
   :py:data:`SNIFFED_LINES` lines into the same number of fields, two or more (tab before comma before semicolon);
   where none does, the one found in most of those lines; in a file in which none is found, a space between fields
   in quotes (R's ``write.table``, whose header names the columns after the row names), else one column. A line that
   holds the delimiter is never one identifier: its fields are the values.
4. The first line is a header when one of its fields is not of the form that the column's other values have (an
   Ensembl id in a column of Ensembl ids, a number in a column of numbers), or when each of its fields is made of
   kinds of character (letters, digits, spaces, others) that no field of the next lines is made of and one of them
   holds a space (a title such as ``Gene name``); ``header=`` decides instead. A one-word title over a column of
   names (``gene``) cannot be told from a name: give ``header=True``.
5. A column holds Ensembl ids when more than :py:data:`ID_COLUMN_SHARE` of its values are Ensembl ids (with or
   without a version); the column of names is the other column of text with the most distinct values. ``column=``
   names the column to read instead (by its header, or by its position counted from 1). An Ensembl id written after a
   genome's name and underscores (``mm10___ENSMUSG00000051951``, as Cell Ranger writes the features of a reference of
   several genomes) is read without that prefix (before the column's form is judged), and so is a name of the same
   row that begins with it.
6. A 10x feature file (tab-separated, two or three fields, no header, Ensembl ids first or a third field of 10x's
   feature types) holds the features' ids in its first field and their names in its second, as 10x writes them, and
   keeps apart every row whose feature type is not ``Gene Expression`` (antibody capture,
   CRISPR guides, multiplexing tags): such rows are listed in :py:attr:`~idtrack.results.GeneList.set_apart`, with
   their type, and are never read as genes.

What a list holds is read as written: a feature with a version, a transgene, a spike-in or a mitochondrial gene is
kept as it is, and what it is becomes plain when it is converted or dated.
"""

from __future__ import annotations

import codecs
import gzip
import os
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from idtrack import ids
from idtrack.errors import ArgumentTypeError, InvalidArgumentError
from idtrack.results import GeneList

#: The share of a column's values that must be Ensembl ids for it to be read as the column of Ensembl ids (rule 5): a
#: few rows of another form (a transgene, a spike-in, a gene the reference had no id for) do not make a column of ids
#: a column of names.
ID_COLUMN_SHARE = 0.9

#: The lines of a text file that its delimiter and header are judged from (rules 3 and 4).
SNIFFED_LINES = 50

#: 10x's feature type of a gene (``features.tsv.gz``, third field): the rows of any other type are kept apart.
TENX_GENE_TYPE = "Gene Expression"

# An Ensembl stable id (gene, transcript, translation; LRG records), with or without a version, and GENCODE's Y copy.
_ENSEMBL = re.compile(rf"(?i)^{ids.STABLE_ID_FORM}(?:\.\d+)?(?:_PAR_Y)?$")
# An Ensembl id after a genome's name and underscores, as Cell Ranger writes the features of a reference of several
# genomes (`GRCh38_ENSG00000243485`, `mm10___ENSMUSG00000051951`): the genome's name, and the id.
_GENOME_PREFIXED = re.compile(rf"(?i)^([A-Za-z0-9][A-Za-z0-9.\-]*?)(_+)({ids.STABLE_ID_FORM}(?:\.\d+)?)$")
# A number as a table writes one (counts, scores, coordinates): no identifier of a gene list is read from such a column.
_NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$|^(?i:nan|inf|-inf|na)$")
_GZIP = b"\x1f\x8b"
_HDF5 = b"\x89HDF\r\n\x1a\n"
_ZIP = b"PK\x03\x04"
_DELIMITERS = (("\t", "tab"), (",", "comma"), (";", "semicolon"))
# A line of R's write.table: values in quotes (numbers without), separated by one space.
_R_LINE = re.compile(r'^(?:"[^"]*"|[^\s"]+)(?: (?:"[^"]*"|[^\s"]+))+$')
_FEATURE_FILES = ("features.tsv.gz", "features.tsv", "genes.tsv.gz", "genes.tsv")
_MATRIX_FILES = ("matrix.mtx.gz", "matrix.mtx")


def is_ensembl_id(text: str) -> bool:
    """Tell whether a string has the form of an Ensembl stable id (with or without a version), in any letter case.

    Args:
        text: The string, as written (surrounding white space is ignored).

    Returns:
        bool: Whether it is an Ensembl gene, transcript or translation id or an LRG record's id (GENCODE's suffix
        ``_PAR_Y`` of a Y copy too), by its form alone.
    """
    return bool(_ENSEMBL.match(text.strip()))


def read_gene_list(
    source: Any,
    *,
    column: str | int | None = None,
    header: bool | None = None,
) -> GeneList:
    """Read a gene list from a file, a folder or a table in memory, by the rules of the module (no graph needed).

    Args:
        source: A path (a file, or a 10x matrix folder), a pandas DataFrame or Series, or a sequence of strings.
        column: The column to read the identifiers from, by its header or by its position counted from 1 (``2`` or
            ``"2"``); ``None``: the column of Ensembl ids where the list has one, else the column of names.
        header: Whether the first line of a text file is a header; ``None``: decided by rule 4.

    Returns:
        GeneList: The identifiers, the column of Ensembl ids and the column of names where found, the columns, the
        kind of file, how it was read (``source``), the counts of a matrix folder or a 10x matrix, and the rows kept
        apart.

    Raises:
        idtrack.errors.ArgumentTypeError: For a source of another type, or a *column* or *header* of the wrong type.
        idtrack.errors.InvalidArgumentError: For a path that does not exist, a file or folder that holds no list (an
            empty file, a compressed HDF5 file, a spreadsheet, a GEO series matrix without rows, a matrix folder
            without a feature file or a matrix, or whose matrix and feature file differ in length), a *column* the
            list does not have, or a *column* for a GMT file.
    """
    if column is not None and (isinstance(column, bool) or not isinstance(column, (str, int))):
        raise ArgumentTypeError(
            f"`column` must be a column's header or its position from 1, got {column!r}.", argument="column"
        )
    if header is not None and not isinstance(header, bool):
        raise ArgumentTypeError(f"`header` must be True, False or None, got {header!r}.", argument="header")
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if os.path.isdir(path):
            return _read_matrix_folder(path, column)
        if not os.path.isfile(path):
            raise InvalidArgumentError(f"There is no file or folder {path!r}.", argument="source", value=path)
        return _read_file(path, column, header)[0]
    frame = _frame_columns(source)
    if frame is not None:
        names, values, kind, what = frame
        return _gene_list(names, values, column, kind, what)[0]
    if isinstance(source, (bytes, bytearray)) or not isinstance(source, Iterable):
        raise ArgumentTypeError(
            "`source` must be a path, a pandas DataFrame or Series, or a sequence of strings, got "
            f"{type(source).__name__}.",
            argument="source",
        )
    items = list(source)
    strings = [item if isinstance(item, str) else "" for item in items]
    missing = sum(not isinstance(item, str) for item in items)
    what = f"{len(items)} identifiers given in memory" + (f", {missing} of them not strings" if missing else "")
    return _gene_list(["1"], [strings], column, "sequence", what, plain=True)[0]


# ----------------------------------------------------------------------------------------------------------------
# Files


def _read_file(path: str, column: str | int | None, header: bool | None) -> tuple[GeneList, list[int]]:
    """Read a file by its form (rules 1 and 2); return the list and the rows of the file it kept."""
    with open(path, "rb") as handle:
        head = handle.read(8)
    if head.startswith(_HDF5):
        return _read_hdf5(path, column)
    if head.startswith(_ZIP):
        raise InvalidArgumentError(
            f"{path!r} is a zip archive (a spreadsheet is one): save the sheet as a CSV or TSV file and read that.",
            argument="source",
            value=path,
        )
    compressed = head.startswith(_GZIP)
    if compressed:
        with gzip.open(path, "rb") as handle:
            inner = handle.read(8)
        if inner.startswith(_HDF5):
            raise InvalidArgumentError(
                f"{path!r} is a gzip-compressed HDF5 file, which cannot be read in place: decompress it first.",
                argument="source",
                value=path,
            )
    data = _decompressed(path) if compressed else _plain_bytes(path)
    named_gmt = path.lower().removesuffix(".gz").endswith(".gmt")
    return _read_text_bytes(
        data, f"{os.path.basename(path)}{' (gzip)' if compressed else ''}", column, header, named_gmt
    )


def _read_text_bytes(
    data: bytes, name: str, column: str | int | None, header: bool | None, named_gmt: bool = False
) -> tuple[GeneList, list[int]]:
    """Read the bytes of a text file (already decompressed) by rules 2 to 6, as from a file of that name.

    The command line reads standard input so (``-f -``).

    Args:
        data: The file's bytes.
        name: The file's name, for :py:attr:`~idtrack.results.GeneList.source` and the messages.
        column: See :py:func:`read_gene_list`.
        header: See :py:func:`read_gene_list`.
        named_gmt: The file is named as a GMT file.

    Returns:
        tuple[GeneList, list[int]]: The list, and the rows of the file it kept.

    Raises:
        idtrack.errors.InvalidArgumentError: For bytes that are no text (NUL bytes, an HDF5 file), or a text that holds
            no list.
    """
    if b"\x00" in data or data.startswith(_HDF5):
        raise InvalidArgumentError(
            f"{name!r} is no text file (it holds NUL bytes) and none of the forms a gene list is read from.",
            argument="source",
            value=name,
        )
    text, encoding = _decode(data)
    where = f"{name}{encoding}"
    lines = text.splitlines()
    if any(line.strip().lower() == "!series_matrix_table_begin" for line in lines):
        return _read_series_matrix(lines, column, where)
    return _read_text(lines, column, header, where, named_gmt)


def _plain_bytes(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def _decompressed(path: str) -> bytes:
    with gzip.open(path, "rb") as handle:
        return handle.read()


def _decode(data: bytes) -> tuple[str, str]:
    """Return a file's text: UTF-8 (a byte-order mark removed), else Latin-1, which the source names."""
    data = data.removeprefix(codecs.BOM_UTF8)
    try:
        return data.decode("utf-8"), ""
    except UnicodeDecodeError:
        return data.decode("latin-1"), ", read as Latin-1 (not UTF-8)"


def _split(line: str, delimiter: str | None) -> list[str]:
    """Split one line of a delimited file into its fields (quotes around a field removed, as CSV writes them)."""
    if delimiter is None:
        return [_unquote(line)]
    if '"' not in line:
        return [_unquote(field) for field in line.split(delimiter)]
    import csv

    try:
        return [_unquote(field) for field in next(csv.reader([line], delimiter=delimiter))]
    except csv.Error:  # a field longer than the csv module reads: the line split as it stands
        return [_unquote(field) for field in line.split(delimiter)]


def _unquote(field: str) -> str:
    field = field.strip()
    if len(field) >= 2 and field[0] == field[-1] and field[0] in "\"'":
        field = field[1:-1].strip()
    return field


def _sniff(lines: list[str]) -> tuple[str | None, str]:
    """Return the delimiter of a table (rule 3) and its name in words."""
    sample = lines[:SNIFFED_LINES]
    for delimiter, name in _DELIMITERS:
        widths = {len(_split(line, delimiter)) for line in sample}
        if len(widths) == 1 and min(widths) >= 2:
            return delimiter, name
    present = [(sum(delimiter in line for line in sample), delimiter, name) for delimiter, name in _DELIMITERS]
    count, delimiter, name = max(present, key=lambda found: found[0])
    if count == 0:
        # R's write.table: fields in quotes, separated by spaces (its header one field short, without the row names')
        body = sample[1:] if len(sample) > 1 else sample
        widths = {len(_split(line, " ")) for line in body}
        if all(_R_LINE.match(line) for line in body) and len(widths) == 1 and min(widths) >= 2:
            return " ", "space (fields in quotes, as R writes a table)"
        return None, "one column"
    return delimiter, f"{name} (lines of unequal length)"


def _form(value: str) -> str:
    """The form of one value of a column: ``id`` (an Ensembl id), ``number``, ``empty`` or ``text``."""
    if not value:
        return "empty"
    if _ENSEMBL.match(value):
        return "id"
    if _NUMBER.match(value):
        return "number"
    return "text"


def _column_form(values: Iterable[str]) -> str:
    """The form of a column: ``id`` or ``number`` where more than :py:data:`ID_COLUMN_SHARE` of its values are."""
    forms = Counter(_form(value) for value in values)
    forms.pop("empty", None)
    total = sum(forms.values())
    for form in ("id", "number"):
        if total and forms[form] / total > ID_COLUMN_SHARE:
            return form
    return "text"


def _has_header(rows: list[list[str]]) -> bool:
    """Tell whether the first row of a table is a header (rule 4)."""
    if len(rows) < 2:
        return False
    first, body = rows[0], rows[1:SNIFFED_LINES]
    width = max(len(row) for row in rows[:SNIFFED_LINES])
    for index in range(width):
        cells = [row[index] for row in body if index < len(row)]
        form = _column_form(cells)
        cell = first[index] if index < len(first) else ""
        if form in ("id", "number") and _form(cell) not in (form, "empty"):
            return True
    # every field of the first line is made of characters no other line's field is made of, one with a space (a title)
    seen = {_shape(cell) for row in body for cell in row}
    return all(cell and _shape(cell) not in seen for cell in first) and any(" " in cell for cell in first)


def _shape(value: str) -> str:
    """The characters a value is made of, as classes (letters, digits, space, other): a coarse form for rule 4."""
    return "".join(sorted({"a" if c.isalpha() else "0" if c.isdigit() else " " if c.isspace() else "." for c in value}))


def _read_text(
    lines: list[str], column: Any, header: bool | None, where: str, named_gmt: bool
) -> tuple[GeneList, list[int]]:
    """Read a text file that is no series matrix: a GMT file, a 10x feature file, a table or a plain list."""
    comments = 0
    while comments < len(lines) and lines[comments].startswith("#"):
        comments += 1
    body = [line for line in lines[comments:] if line.strip()]
    if not body:
        raise InvalidArgumentError(f"{where} holds no line to read.", argument="source", value=where)
    noted = f"; {comments} comment lines skipped" if comments else ""
    tabbed = [line.split("\t") for line in body[:SNIFFED_LINES]]
    if named_gmt or (all(len(fields) >= 3 for fields in tabbed) and len({len(fields) for fields in tabbed}) > 1):
        return _read_gmt(body, column, where + noted)
    delimiter, how = _sniff(body)
    rows = [_split(line, delimiter) for line in body]
    if header is None:
        header = _has_header(rows)
    width = max(len(row) for row in rows)
    if header and delimiter == " " and len(rows[0]) == width - 1:
        # R names the columns after the row names
        names = ["1", *(cell or str(i + 2) for i, cell in enumerate(rows[0]))]
        rows = rows[1:]
    elif header:
        names = [cell or str(i + 1) for i, cell in enumerate(rows[0])] + [
            str(i + 1) for i in range(len(rows[0]), width)
        ]
        rows = rows[1:]
    else:
        names = [str(i + 1) for i in range(width)]
    values = [[row[i] if i < len(row) else "" for row in rows] for i in range(width)]
    what = f"{where}{noted}; {how}, {width} column{'s' if width > 1 else ''}, {'a header' if header else 'no header'}"
    tenx = _tenx_types(values, header)
    if tenx is not None:
        return _gene_list(names, values, column, "10x_features", what + "; a 10x feature file", types=tenx)
    if width == 1:
        return _gene_list([] if not header else names, values, column, "plain", what, plain=not header)
    return _gene_list(names, values, column, "table", what)


def _tenx_types(values: list[list[str]], header: bool) -> list[str] | None:
    """Return the feature types of a 10x feature file (rule 6), ``None`` for a table of another form.

    A 10x feature file has no header and two or three tab-separated fields; its first field is a column of Ensembl
    ids, or its third field holds 10x's feature types (the type of a gene among them). A file of two fields has no
    type: every row is a gene.
    """
    if header or len(values) not in (2, 3):
        return None
    first_ids = _column_form(values[0]) == "id"
    if len(values) == 2:
        return [TENX_GENE_TYPE] * len(values[0]) if first_ids else None
    types = values[2]
    distinct = set(types)
    if TENX_GENE_TYPE in distinct and (first_ids or len(distinct) <= len(values[0]) // 2):
        return list(types)
    return None


def _read_gmt(body: list[str], column: Any, where: str) -> tuple[GeneList, list[int]]:
    """Read a GMT file: its genes, each once, in the order they first appear (the sets' names are no genes)."""
    if column is not None:
        raise InvalidArgumentError(
            "A GMT file has no columns to choose from: its genes are read from every set.", argument="column"
        )
    seen: dict[str, None] = {}
    sets = 0
    for line in body:
        fields = [_unquote(field) for field in line.split("\t")]
        if len(fields) < 3:
            continue
        sets += 1
        for gene in fields[2:]:
            if gene:
                seen.setdefault(gene, None)
    genes = list(seen)
    what = f"{where}; a GMT file of {sets} gene sets (name, description, genes), their {len(genes)} distinct genes"
    return _gene_list(["genes"], [genes], None, "table", what)


def _read_series_matrix(lines: list[str], column: Any, where: str) -> tuple[GeneList, list[int]]:
    """Read the row names (the first column, ``ID_REF``) of a GEO series matrix's table."""
    begin = next(i for i, line in enumerate(lines) if line.strip().lower() == "!series_matrix_table_begin")
    end = next(
        (i for i, line in enumerate(lines) if i > begin and line.strip().lower() == "!series_matrix_table_end"),
        len(lines),
    )
    table = [line for line in lines[begin + 1 : end] if line.strip()]
    if len(table) < 2:
        raise InvalidArgumentError(
            f"{where} is a GEO series matrix whose table holds no row: its data are in the series' supplementary "
            "files.",
            argument="source",
            value=where,
        )
    rows = [_split(line, "\t") for line in table]
    names = [cell or str(i + 1) for i, cell in enumerate(rows[0])]
    first = [row[0] if row else "" for row in rows[1:]]
    what = f"{where}; a GEO series matrix, its table's {len(first)} row names (column {names[0]!r})"
    return _gene_list(names[:1], [first], column, "table", what)


# ----------------------------------------------------------------------------------------------------------------
# A 10x matrix folder and HDF5 files


def _read_matrix_folder(path: str, column: Any) -> GeneList:
    """Read a 10x matrix folder: its feature file, with each feature's counts summed over the cells of the matrix."""
    present = set(os.listdir(path))
    features = next((name for name in _FEATURE_FILES if name in present), None)
    if features is None:
        raise InvalidArgumentError(
            f"The folder {path!r} holds no 10x feature file ({', '.join(_FEATURE_FILES)}).",
            argument="source",
            value=path,
        )
    listed, kept = _read_file(os.path.join(path, features), column, header=False)
    matrix = next((name for name in _MATRIX_FILES if name in present), None)
    if matrix is None:
        raise InvalidArgumentError(
            f"The folder {path!r} holds a feature file but no matrix ({', '.join(_MATRIX_FILES)}): read the feature "
            "file itself for a list without counts.",
            argument="source",
            value=path,
        )
    sums = _mtx_row_sums(os.path.join(path, matrix))
    if len(sums) != len(kept) + len(listed.set_apart):
        raise InvalidArgumentError(
            f"The matrix of {path!r} has {len(sums)} features and its feature file {len(kept) + len(listed.set_apart)}.",
            argument="source",
            value=path,
        )
    counts = tuple(float(sums[row]) for row in kept)
    source = f"{os.path.basename(os.path.normpath(path))}/ (a 10x matrix folder: {listed.source}; counts of {matrix})"
    return GeneList(
        identifiers=listed.identifiers,
        symbols=listed.symbols,
        ids=listed.ids,
        columns=listed.columns,
        source=source,
        kind="matrix_folder",
        counts=counts,
        set_apart=listed.set_apart,
    )


def _mtx_row_sums(path: str) -> np.ndarray:
    """Sum the values of each row of a Matrix Market coordinate file (a 10x matrix: rows are features)."""
    opener = gzip.open if _is_gzip(path) else open
    with opener(path, "rb") as handle:
        line = handle.readline()
        if not line.startswith(b"%%MatrixMarket") or b"coordinate" not in line:
            raise InvalidArgumentError(f"{path!r} is no Matrix Market coordinate file.", argument="source", value=path)
        line = handle.readline()
        while line.startswith(b"%"):
            line = handle.readline()
        rows, _columns, _entries = (int(x) for x in line.split()[:3])
        sums = np.zeros(rows + 1, dtype=np.float64)
        while True:
            block = handle.read(1 << 24)
            if not block:
                break
            block += handle.readline()
            values = np.array(block.split(), dtype=np.float64).reshape(-1, 3)
            np.add.at(sums, values[:, 0].astype(np.int64), values[:, 2])
    return sums[1:]


def _is_gzip(path: str) -> bool:
    with open(path, "rb") as handle:
        return handle.read(2) == _GZIP


def _text(values: Any) -> list[str]:
    """Return an HDF5 array of strings as Python strings."""
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.asarray(values).tolist()]


def _read_hdf5(path: str, column: Any) -> tuple[GeneList, list[int]]:
    """Read an AnnData file's ``var`` or a 10x HDF5 matrix's features (rule 1), with h5py alone."""
    import h5py

    name = os.path.basename(path)
    with h5py.File(path, "r") as handle:
        if "var" in handle:
            names, values, what = _anndata_var(handle["var"])
            return _gene_list(names, values, column, "h5ad", f"{name}; an AnnData file, `var`: {what}")
        if "matrix" in handle and "features" in handle["matrix"]:
            group = handle["matrix"]
            features = group["features"]
            ids_ = _text(features["id"][()])
            symbols = _text(features["name"][()]) if "name" in features else [""] * len(ids_)
            types = _text(features["feature_type"][()]) if "feature_type" in features else None
            sums = _csc_row_sums(group, len(ids_))
            what = f"{name}; a 10x HDF5 matrix (matrix/features: id, name, feature_type), counts summed over cells"
            return _gene_list(["id", "name"], [ids_, symbols], column, "10x_h5", what, types=types, counts=sums)
        for genome in handle:
            group = handle[genome]
            if isinstance(group, h5py.Group) and "genes" in group and "gene_names" in group:
                ids_ = _text(group["genes"][()])
                symbols = _text(group["gene_names"][()])
                sums = _csc_row_sums(group, len(ids_))
                what = f"{name}; a 10x HDF5 matrix of Cell Ranger 2 (genome {genome}), counts summed over cells"
                return _gene_list(["genes", "gene_names"], [ids_, symbols], column, "10x_h5", what, counts=sums)
    raise InvalidArgumentError(
        f"{path!r} is an HDF5 file that is neither an AnnData file (no `var`) nor a 10x matrix.",
        argument="source",
        value=path,
    )


def _csc_row_sums(group: Any, rows: int) -> np.ndarray | None:
    """Sum a 10x HDF5 matrix's values per feature (``data`` at the feature rows ``indices``)."""
    if "data" not in group or "indices" not in group:
        return None
    data = np.asarray(group["data"][()], dtype=np.float64)
    indices = np.asarray(group["indices"][()], dtype=np.int64)
    return np.bincount(indices, weights=data, minlength=rows)[:rows]


def _anndata_var(var: Any) -> tuple[list[str], list[list[str]], str]:
    """Return the index and the text columns of an AnnData ``var`` (any of its encodings) as columns of strings."""
    import h5py

    if isinstance(var, h5py.Dataset):  # the compound table of AnnData before 0.7
        table = var[()]
        fields = [field for field in table.dtype.names if table.dtype[field].kind in "SOU"]
        return fields, [_text(table[field]) for field in fields], f"{len(fields)} text columns of its table"
    index_key = var.attrs.get("_index", "_index")
    index_key = index_key.decode() if isinstance(index_key, bytes) else str(index_key)
    order = [index_key] + [
        (c.decode() if isinstance(c, bytes) else str(c))
        for c in var.attrs.get("column-order", [key for key in var if key != index_key])
    ]
    names: list[str] = []
    values: list[list[str]] = []
    for key in order:
        if key not in var or key in names:
            continue
        column = _anndata_text(var[key])
        if column is not None:
            names.append(key)
            values.append(column)
    return names, values, f"the index {index_key!r} and {len(names) - 1} text columns"


def _anndata_text(element: Any) -> list[str] | None:
    """Return a column of AnnData's ``var`` as strings: a string array or a categorical of strings; else ``None``."""
    import h5py

    if isinstance(element, h5py.Dataset):
        if element.dtype.kind in "SOU":
            return _text(element[()])
        return None
    if isinstance(element, h5py.Group) and "categories" in element and "codes" in element:
        categories = element["categories"]
        if not isinstance(categories, h5py.Dataset) or categories.dtype.kind not in "SOU":
            return None
        labels = _text(categories[()])
        return ["" if code < 0 else labels[code] for code in np.asarray(element["codes"][()]).tolist()]
    return None


# ----------------------------------------------------------------------------------------------------------------
# Tables in memory


def _frame_columns(source: Any) -> tuple[list[str], list[list[str]], str, str] | None:
    """Return the columns of text of a pandas DataFrame or Series (its index too, unless a plain range)."""
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover - pandas is a dependency
        return None
    if isinstance(source, pd.Series):
        texts = [v if isinstance(v, str) else "" for v in source.tolist()]
        return [str(source.name) if source.name is not None else "1"], [texts], "frame", "a pandas Series"
    if not isinstance(source, pd.DataFrame):
        return None
    names: list[str] = []
    values: list[list[str]] = []
    if not isinstance(source.index, pd.RangeIndex):
        names.append(str(source.index.name) if source.index.name is not None else "index")
        values.append([v if isinstance(v, str) else "" for v in source.index.tolist()])
    for key in source.columns:
        series = source[key]
        cells = series.tolist()
        if any(isinstance(v, str) for v in cells):
            names.append(str(key))
            values.append([v if isinstance(v, str) else "" for v in cells])
    return names, values, "frame", f"a pandas DataFrame ({len(source.columns)} columns)"


# ----------------------------------------------------------------------------------------------------------------
# Which column holds what (rules 5 and 6)


def _genome_prefixes(cells: list[list[str]]) -> dict[int, str]:
    """Remove the genomes' names from a reference of several genomes (rule 5), in place; return each row's prefix.

    A value that is an Ensembl id after a genome's name and underscores is no name of any gene, so the first column
    that holds one is read so: each such value loses its prefix, and in its row a value of another column that begins
    with the same prefix loses it too. The rows of a genome whose ids are of another scheme keep theirs.
    """
    found: dict[int, str] = {}
    for column in cells:
        matched = [_GENOME_PREFIXED.match(value) for value in column]
        if not any(matched):
            continue
        for row, match in enumerate(matched):
            if match is not None:
                found[row] = match.group(1) + match.group(2)
                column[row] = match.group(3)
        break
    for column in cells:
        for row, prefix in found.items():
            if column[row].startswith(prefix) and len(column[row]) > len(prefix):
                column[row] = column[row][len(prefix) :]
    return found


def _choose(names: Sequence[str], column: str | int) -> int:
    """Return the position of the column a caller names (by header or by its position from 1)."""
    if isinstance(column, str) and column in names:
        return list(names).index(column)
    position = column if isinstance(column, int) else (int(column) if column.isdigit() else None)
    if position is not None and 1 <= position <= len(names):
        return position - 1
    raise InvalidArgumentError(
        f"`column`={column!r} is not a column of the list; its columns: {list(names)} (or a position from 1 to "
        f"{len(names)}).",
        argument="column",
        value=column,
        allowed=tuple(names),
    )


def _gene_list(
    names: Sequence[str],
    values: list[list[str]],
    column: str | int | None,
    kind: str,
    what: str,
    *,
    types: Sequence[str] | None = None,
    counts: np.ndarray | None = None,
    plain: bool = False,
) -> tuple[GeneList, list[int]]:
    """Decide which column holds what; return the list (identifiers, ids and names, rows set apart) and the rows kept."""
    labels = list(names) if names else [str(i + 1) for i in range(len(values))]
    if not values or not values[0]:
        raise InvalidArgumentError(f"{what}: the list holds no row.", argument="source")
    rows = len(values[0])
    cells = [[cell.strip() for cell in col] for col in values]
    prefixes = _genome_prefixes(cells)
    forms = [_column_form(col) for col in cells]
    type_column = len(cells) - 1 if types is not None and len(cells) == 3 else None
    id_column = next((i for i, form in enumerate(forms) if form == "id"), None)
    texts = [i for i, form in enumerate(forms) if form == "text" and i != type_column and i != id_column]
    name_column = max(texts, key=lambda i: (len(set(cells[i]) - {""}), -i)) if texts else None
    if kind in ("10x_features", "10x_h5") and len(cells) >= 2:
        # 10x's format: the features' ids, then their names, whatever their form (a reference of another annotation,
        # or of several genomes, holds ids of other schemes)
        id_column, name_column = 0, 1
    chosen = None
    if column is not None:
        chosen = _choose(labels, column)
        if forms[chosen] == "id":
            id_column = chosen
            if name_column == chosen:
                name_column = None
        else:
            name_column = chosen
            if id_column == chosen:
                id_column = None
    read = chosen if chosen is not None else (id_column if id_column is not None else name_column)
    if read is None:
        read = 0  # a column of numbers only: read as written, and found or not when converted
    kept: list[int] = []
    set_apart: list[tuple[str, str]] = []
    for row in range(rows):
        value = cells[read][row]
        if not value and read != name_column and name_column is not None:
            value = cells[name_column][row]
        feature_type = types[row] if types is not None else TENX_GENE_TYPE
        if feature_type != TENX_GENE_TYPE:
            set_apart.append((value, f"10x feature type {feature_type!r}"))
        elif not value:
            set_apart.append(("", "no identifier in the column read"))
        else:
            kept.append(row)
    if not kept:
        raise InvalidArgumentError(f"{what}: no row holds an identifier to read.", argument="source")

    def pick(index: int | None) -> tuple[str, ...] | None:
        return None if index is None else tuple(cells[index][row] for row in kept)

    identifiers = tuple(
        cells[read][row] or (cells[name_column][row] if name_column is not None else "") for row in kept
    )
    ids_ = pick(id_column)
    symbols = pick(name_column)
    told = [what]
    if id_column is not None:
        found = sum(bool(_ENSEMBL.match(v)) for v in cells[id_column] if v)
        told.append(
            f"Ensembl ids in column {labels[id_column]!r} ({found} of {sum(bool(v) for v in cells[id_column])})"
        )
    if name_column is not None:
        told.append(f"names in column {labels[name_column]!r} ({len(set(cells[name_column]) - {''})} distinct)")
    if chosen is not None:
        told.append(f"identifiers read from column {labels[chosen]!r} as asked")
    elif read is not None and id_column is None and name_column is None:
        told.append(f"identifiers read from column {labels[read]!r}")
    if prefixes:
        counted = Counter(prefixes.values())
        told.append("genome prefixes removed: " + ", ".join(f"{p!r} ({n} rows)" for p, n in counted.most_common()))
    if set_apart:
        told.append(f"{len(set_apart)} rows set apart")
    result = GeneList(
        identifiers=identifiers,
        symbols=symbols,
        ids=ids_,
        columns=() if plain else tuple(labels),
        source="; ".join(told),
        kind=kind,
        counts=None if counts is None else tuple(float(counts[row]) for row in kept),
        set_apart=tuple(set_apart),
    )
    return result, kept


__all__ = ["ID_COLUMN_SHARE", "SNIFFED_LINES", "TENX_GENE_TYPE", "is_ensembl_id", "read_gene_list"]
