"""The outputs of a conversion table (:py:mod:`idtrack.output`): the standard columns, the provenance, the writers.

On the graph of pig built from its cut tables: every writer reads back what it wrote, ``target`` is never a gene id
standing in, and every file carries the provenance of the call.
"""

from __future__ import annotations

import copy
import io
import json
import pickle  # noqa: S403 - the test pickles its own table
import xml.etree.ElementTree as ElementTree  # noqa: S405 - it reads the workbook this test wrote
import zipfile

import pytest

import idtrack
from idtrack import output
from idtrack.errors import IntegrityError
from idtrack.results import STANDARD_COLUMNS, ConversionTable, Provenance
from tests._real_tables import SNAPSHOT, tables_path

PIG = "sus_scrofa"
needs_pig_tables = pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
_SHEET = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


@pytest.fixture
def pig(real_world):
    """The API of the cut pig graph."""
    return idtrack.API.load(idtrack.API.graph_path(PIG, SNAPSHOT, real_world(PIG).repository))


@pytest.fixture
def table(pig) -> ConversionTable:
    """Every gene id of the cut pig graph's snapshot, and a string that is no identifier, converted to VGNC symbols."""
    genes = sorted(node for node in pig.graph.nodes if pig.graph.node_type(node) == idtrack.ids.BASE_GENE)
    return pig.convert_many([*genes, "NOT_A_GENE"], to_database="VGNC Symbol")


def test_the_columns_are_the_standard_columns_in_order() -> None:
    """One vocabulary: the writers' columns are :py:data:`idtrack.results.STANDARD_COLUMNS`."""
    assert output.COLUMNS == tuple(STANDARD_COLUMNS)


@needs_pig_tables
def test_target_is_empty_without_an_id_in_the_database_asked(table) -> None:
    """A ``no_target`` row keeps its gene and has no target: never a gene id standing in for one."""
    rows = list(output.rows(table))
    by_status: dict[str, list[dict]] = {}
    for values in rows:
        by_status.setdefault(values["status"], []).append(values)
    assert by_status.get("no_target"), "the test needs a gene without a VGNC symbol"
    for values in by_status["no_target"]:
        assert values["gene"] and values["target"] == "" and values["notes"].split(";")[0] == "no_id_in_final_database"
    for values in by_status["converted"]:
        assert values["target"] and not values["target"].startswith("ENSSSCG")
    (missing,) = by_status["not_found"]
    assert missing == {
        "query": "NOT_A_GENE",
        "read_as": "",
        "match": "",
        "read_at": "",
        "status": "not_found",
        "gene": "",
        "target": "",
        "symbol": "",
        "route": "",
        "change": "",
        "class": "",
        "record_answer": "",
        "candidates": 0,
        "notes": "not_in_graph",
        "note": table[-1].notes[0].text,
    }
    assert missing["note"].startswith("NOT_A_GENE is not an identifier of this graph")


@needs_pig_tables
def test_the_symbol_is_the_authoritys_name_of_the_gene_at_the_target(pig, table) -> None:
    """``symbol`` is VGNC's (pig's first symbol database) where it names the gene; to VGNC symbols it is the target.

    The table of :py:meth:`idtrack.API.convert_many` gives the same symbols itself; a table of its results alone has
    none. Fails if the column of an API's table is empty without ``symbols``.
    """
    symbols = output.authority_symbols(pig, table)
    assert symbols
    for values in output.rows(table, symbols):
        if values["status"] == "converted" and values["symbol"]:
            assert values["symbol"] == values["target"]
    assert list(output.rows(table)) == list(output.rows(table, symbols))  # the API's table fills the column itself
    alone = ConversionTable(table.results, table.provenance)  # a table of results alone has no source of symbols
    assert {values["symbol"] for values in output.rows(alone)} == {""}


@needs_pig_tables
def test_tsv_starts_with_the_provenance_and_reads_back(pig, table, tmp_path) -> None:
    """The comment lines hold the version, the graph and its digest, the options and the time; the rows read back."""
    symbols = output.authority_symbols(pig, table)
    path = tmp_path / "out.tsv"
    table.to_tsv(str(path), symbols)
    lines = path.read_text().splitlines()
    record = pig.graph.record
    assert lines[0] == f"# IDTrack {idtrack.__version__}"
    assert lines[1] == (
        f"# graph sus_scrofa {record.first_release}-{record.snapshot_release} format "
        f"{idtrack.graph.GRAPH_FORMAT_VERSION} digest {record.content_digest}"
    )
    assert (
        lines[2].startswith("# options {") and json.loads(lines[2][len("# options ") :])["to_database"] == "VGNC Symbol"
    )
    assert lines[3].startswith("# written ") and lines[3].endswith("Z")
    assert lines[4] == "\t".join(STANDARD_COLUMNS)
    frame, provenance = output.read_tsv(str(path))
    assert provenance == table.provenance
    assert frame.equals(table.to_frame(symbols))
    buffer = io.StringIO()
    output.to_tsv(table, buffer, symbols)
    assert buffer.getvalue() == path.read_text()


@needs_pig_tables
def test_json_holds_every_result_whole_and_reads_back(table, tmp_path) -> None:
    """``read_json`` gives an equal table, its provenance included."""
    path = tmp_path / "out.json"
    table.to_json(str(path))
    back = output.read_json(str(path))
    assert back == table and back.provenance == table.provenance
    assert set(json.loads(path.read_text())) == {"provenance", "results"}


@needs_pig_tables
def test_xlsx_holds_text_cells_and_a_sheet_of_provenance(pig, table, tmp_path) -> None:
    """The workbook's first sheet holds the rows as text (``candidates`` a number), the second the provenance."""
    symbols = output.authority_symbols(pig, table)
    path = tmp_path / "out.xlsx"
    table.to_xlsx(str(path), symbols)
    with zipfile.ZipFile(path) as archive:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))  # noqa: S314
        sheets = [sheet.get("name") for sheet in workbook.iter(f"{_SHEET}sheet")]
        cells = [_cells(archive.read(f"xl/worksheets/sheet{i}.xml")) for i in (1, 2)]
    assert sheets == ["conversion", "provenance"]
    expected = [list(STANDARD_COLUMNS)] + [
        [values[c] for c in STANDARD_COLUMNS] for values in output.rows(table, symbols)
    ]
    assert cells[0] == [[str(value) for value in values] for values in expected]
    provenance = dict(cells[1][1:])
    assert provenance["graph_digest"] == pig.graph.record.content_digest
    assert json.loads(provenance["options"])["to_database"] == "VGNC Symbol"


def _cells(xml: bytes) -> list[list[str]]:
    """Return the values of a sheet's cells, row by row (text of inline strings, numbers as written)."""
    rows = []
    for row in ElementTree.fromstring(xml).iter(f"{_SHEET}row"):  # noqa: S314
        values = []
        for cell in row:
            text = cell.find(f"{_SHEET}is/{_SHEET}t")
            if text is None:
                text = cell.find(f"{_SHEET}v")
            assert text is not None
            values.append(text.text or "")
        rows.append(values)
    return rows


def test_a_text_cell_keeps_what_xml_cannot_hold_as_an_escape() -> None:
    """A control character becomes SpreadsheetML's ``_xHHHH_``; a literal ``_x0041_`` is escaped in its turn."""
    assert output._cell_text("A\x01<B>") == "A_x0001_&lt;B&gt;"
    assert output._cell_text("_x0041_") == "_x005F_x0041_"


def test_a_provenance_of_a_graph_in_memory_reads_back() -> None:
    """A graph without a record has no digest and no format: written ``none``, read back as ``None``."""
    provenance = Provenance(
        "0.2.0", None, "sus_scrofa", 56, 115, None, {"from_release": "74-75"}, None, "2026-12-01T00:00:00Z"
    )
    lines = output.header_lines(provenance)
    assert lines[1] == "# graph sus_scrofa 56-115 format none digest none"
    assert output.read_header(lines) == provenance
    assert output.header_lines(None) == [] and output.read_header([]) is None
    with pytest.raises(IntegrityError, match="not the provenance"):
        output.read_header(["# IDTrack 0.2.0", "# something else"])


@needs_pig_tables
def test_a_file_that_is_no_regular_file_is_written_in_place(table) -> None:
    """``/dev/null`` (a device) is written to directly: no temporary file can be made beside it."""
    table.to_tsv("/dev/null")
    table.to_xlsx("/dev/null")


@needs_pig_tables
def test_the_frame_of_a_batch_has_the_symbols_of_the_command_lines_table(real_world, pig, capsys) -> None:
    """``convert_many(...).to_frame()`` fills ``symbol`` as ``idtrack convert`` does, for both strategies.

    Fails if a table made by the API leaves its standard column ``symbol`` empty without ``symbols``, or fills it with
    other symbols than the command line's table, or with the best answer's where every candidate's is asked.
    """
    from idtrack import __main__ as idtrack_main

    genes = sorted(node for node in pig.graph.nodes if pig.graph.node_type(node) == idtrack.ids.BASE_GENE)[:60]
    graph = idtrack.API.graph_path(PIG, SNAPSHOT, real_world(PIG).repository)
    for strategy, flags in (("best", []), ("all", ["--all"])):
        assert idtrack_main.main(["convert", graph, *genes, *flags]) == 0
        lines = [line.split("\t") for line in capsys.readouterr().out.splitlines() if not line.startswith("#")]
        column = lines[0].index("symbol")
        printed = [line[column] for line in lines[1:]]
        frame = pig.convert_many(genes).to_frame(strategy=strategy)
        assert list(frame["symbol"]) == printed and any(printed)


@needs_pig_tables
def test_a_slice_keeps_its_symbols_a_table_read_back_has_none_and_given_symbols_are_used(pig, table, tmp_path) -> None:
    """A slice of an API's table fills ``symbol``; a table read back from JSON leaves it empty; given ones are used.

    Fails if a slice loses what gives the symbols, if the source is written to (or read back from) JSON, or if
    explicit ``symbols`` are replaced by the table's own.
    """
    full = table.to_frame()
    assert list(table[:20].to_frame()["symbol"]) == list(full["symbol"][:20]) and any(full["symbol"][:20])
    path = tmp_path / "table.json"
    table.to_json(str(path))
    assert "symbols_from" not in json.loads(path.read_text())["results"][0]
    back = output.read_json(str(path))
    assert back == table and back.symbols_from is None and set(back.to_frame()["symbol"]) == {""}
    gene = next(values["gene"] for values in output.rows(table) if values["gene"] and ";" not in values["gene"])
    assert set(table.to_frame({gene: "GIVEN"})["symbol"]) == {"", "GIVEN"}
    assert back.to_frame(output.authority_symbols(pig, back)).equals(full)


@needs_pig_tables
def test_a_copy_shares_the_source_of_symbols_and_a_pickle_leaves_it_out(pig, table) -> None:
    """A deep copy of an API's table fills ``symbol`` through the same source, the graph not copied; a pickle has none.

    Fails if a deep copy copies the graph the source holds (or loses the source), or if pickling a table pickles the
    graph: the pickle of the table is then far larger than that of its results.
    """
    copied = copy.deepcopy(table)
    assert copied == table and copied.symbols_from is table.symbols_from
    assert copied.symbols_from.function.args[0].graph is pig.graph
    assert copied.to_frame().equals(table.to_frame()) and any(copied.to_frame()["symbol"])
    shipped = pickle.dumps(table)
    assert len(shipped) < len(pickle.dumps(table.results)) + 2_000
    back = pickle.loads(shipped)  # noqa: S301 - the test's own pickle
    assert back == table and back.symbols_from is None and set(back.to_frame()["symbol"]) == {""}
