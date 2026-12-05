"""Two gene lists joined (:py:mod:`idtrack.join`, :py:mod:`idtrack.report`): the classes, the methods, the page.

A graph written by hand holds every class at a known place (:py:mod:`tests._report_graph`); the graph of human built
from the cut tables holds a join of two releases' gene ids, checked against rules a reader can apply to its table;
the command runs on the graph of pig. Each test says the plausible wrong version it fails under.
"""

from __future__ import annotations

import html.parser
import json
import xml.etree.ElementTree as ElementTree  # noqa: S405 - the page this package wrote

import pytest

import idtrack
import idtrack.__main__ as idtrack_main
from idtrack import API, ids, join, report
from idtrack.errors import ArgumentTypeError, InvalidArgumentError
from idtrack.results import JOIN_METHODS, REPORT_CLASSES, ROUTES, STANDARD_COLUMNS, GeneList, JoinReport
from tests._real_tables import SNAPSHOT, tables_path
from tests._report_graph import e, report_graph, v

#: The first list, read at 3: (gene id, symbol), and its counts.
A = [
    (e(1), "KEEP"),
    (e(2), "OLDR"),
    (e(4), "SWAP"),
    (e(6), "MRG"),
    (e(7), "MRG7"),
    (e(8), "SPL"),
    (e(11), "GONE"),
    ("ENSG00000000099", "NOPE"),
    (e(12), "ONLYA"),
]
COUNTS_A = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0]
#: The second list, read at 8.
B = [(e(1), "KEEP"), (e(3), "NEWR"), (e(5), "SWAP"), (e(6), "MRG"), (e(9), "SPLA"), (e(13), "ONLYB")]


def gene_list(rows: list[tuple[str, str]]) -> GeneList:
    """A list of gene ids with their symbols, as a two-column table is read."""
    return GeneList(
        identifiers=tuple(i for i, _ in rows),
        symbols=tuple(s for _, s in rows),
        ids=tuple(i for i, _ in rows),
        columns=("id", "symbol"),
        source="a table written by hand",
        kind="table",
    )


@pytest.fixture(scope="module")
def api() -> API:
    """The API over the reports' graph."""
    return API(report_graph())


@pytest.fixture(scope="module")
def joined(api) -> JoinReport:
    """The two lists joined, the first read at 3, the second at 8, with the first's counts."""
    return api.join(gene_list(A), gene_list(B), from_release_a=3, from_release_b=8, counts_a=COUNTS_A)


def classes(report_: JoinReport, side: str) -> dict[str, str]:
    """The class of each feature of a side, by its query."""
    table = report_.table[report_.table["side"] == side]
    return dict(zip(table["query"], table["report_class"]))


def test_every_class_stands_where_its_rule_puts_it(joined):
    """Each feature's class is the one its rule gives, in its order.

    Fails if a merged feature is called kept (several features of one list on one gene), if a swap by symbol is called
    kept or lost, if a feature that history joins and exact matching loses is not restored, or if a status is
    overruled by a join.
    """
    assert classes(joined, "a") == {
        e(1): "kept",
        e(2): "restored",
        e(4): "another_gene_by_symbol",
        e(6): "merged_in_list",
        e(7): "merged_in_list",
        e(8): "tie",
        e(11): "unresolved",
        "ENSG00000000099": "not_found",
        e(12): "lost_by_id",
    }
    assert classes(joined, "b") == {
        e(1): "kept",
        e(3): "restored",
        e(5): "another_gene_by_symbol",
        e(6): "kept",
        e(9): "restored",
        e(13): "lost_by_id",
    }


def test_each_method_is_computed_by_its_stated_rule(joined):
    """By gene id, by symbol, by id then symbol, the release-aware walk and the history, per feature.

    Fails if a version or the reading's genes enter exact matching, if a join by symbol to another gene counts as
    kept, or if the release-aware baseline reads anything but Ensembl's gene record.
    """
    table = joined.table.set_index(["side", "query"])
    outcomes = {
        e(1): ("kept", "kept", "kept", "kept", "kept"),
        e(2): ("lost", "lost", "lost", "kept", "kept"),
        e(4): ("lost", "another_gene", "another_gene", "lost", "lost"),
        e(8): ("lost", "lost", "lost", "kept", "kept"),
        e(12): ("lost", "lost", "lost", "lost", "lost"),
    }
    for query, expected in outcomes.items():
        assert tuple(table.loc[("a", query), list(JOIN_METHODS)]) == expected, query
    assert table.loc[("a", e(2)), "partner"] == e(3)
    assert table.loc[("a", e(8)), "partner"] == e(9)
    assert table.loc[("b", e(6)), "partner"] == f"{e(6)};{e(7)}"
    assert table.loc[("a", e(1)), "exact_id"] == e(1) and table.loc[("a", e(1)), "exact_symbol"] == "KEEP"


def test_the_table_holds_the_standard_columns_of_every_conversion(api, joined):
    """Each row carries the conversion's standard columns, the same as the list converted alone.

    Fails if the join converts a feature in another way than :py:meth:`idtrack.API.convert_many` does.
    """
    columns = list(joined.table.columns)
    assert columns[:3] == ["side", "position", "written_symbol"]
    assert columns[3 : 3 + len(STANDARD_COLUMNS)] == list(STANDARD_COLUMNS)
    assert columns[3 + len(STANDARD_COLUMNS) :] == list(join.JOIN_COLUMNS)
    alone = api.convert_many([i for i, _ in A], 3)
    rows = joined.table[joined.table["side"] == "a"]
    assert list(rows["gene"]) == [";".join(r.genes) if r.status != "tie" else ";".join(r.genes) for r in alone]
    assert list(rows["status"]) == [r.status for r in alone]
    assert list(rows["counts"]) == COUNTS_A
    assert rows["counts"].dtype.kind == "f" and joined.table[joined.table["side"] == "b"]["counts"].isna().all()


def test_the_summary_counts_by_features_and_by_counts(joined):
    """Per class, route and method, by features and by molecules; a list without counts has no counts.

    Fails if counts are not summed per class, or if a list without counts is given zeros.
    """
    summary = joined.summary
    a, b = summary["classes"]["a"], summary["classes"]["b"]
    assert list(a) == list(REPORT_CLASSES["join"])
    assert a["merged_in_list"] == {"features": 2, "counts": 90.0} and a["kept"] == {"features": 1, "counts": 10.0}
    assert a["another_gene_by_symbol"]["counts"] == 30.0 and a["lost_by_id"]["counts"] == 90.0
    assert sum(entry["features"] for entry in a.values()) == len(A)
    assert all("counts" not in entry for entry in b.values()) and b["restored"]["features"] == 2
    assert list(summary["routes"]["a"]) == list(ROUTES)
    assert summary["restored"]["a"]["gene_record"]["features"] == 1
    assert summary["methods"]["by_id"]["a"]["kept"]["features"] == 2
    assert summary["methods"]["by_symbol"]["b"]["another_gene"] == {"features": 1}
    assert summary["sides"]["a"]["read_at"] == "3" and summary["sides"]["b"]["read_at"] == "8"
    assert summary["to_release"] == 9 and summary["genes"]["both"] == 4
    json.dumps(summary, allow_nan=False)


def test_the_most_counted_of_each_class_with_what_their_answers_rest_on(joined):
    """The top of each class is ordered by counts and says what the answer rests on, in one line.

    Fails if the top is not sorted by counts, or the line does not name the events of Ensembl's history.
    """
    merged = joined.top["merged_in_list"]
    assert list(merged["query"]) == [e(7), e(6)]
    assert list(merged.columns) == ["side", "query", "counts", "gene", "symbol", "route", "rests_on"]
    restored = joined.top["restored"]
    line = restored[restored["query"] == e(2)]["rests_on"].item()
    assert line == f"{v(2)} (3): {v(2)} → {v(3)} (4→5, 0.9)"
    assert set(joined.top) == set(REPORT_CLASSES["join"])


def test_symbols_alone_are_joined_by_symbol_and_a_tool_s_suffix_is_removed(api):
    """Two lists of symbols: exact matching by symbol only, a made-unique copy read as its name, a real name kept.

    Fails if a made-unique copy (``UNQ-1``) is compared as written, if a name of its own (``UNQ-2``) loses its suffix,
    or if a list without gene ids is judged by gene id.
    """
    report_ = api.join(["KEEP", "ONLYA", "UNQ", "UNQ-1", "UNQ-2"], ["KEEP", "UNQ", "UNQ-2"], from_release_a=3,
                       from_release_b=8)  # fmt: skip
    table = report_.table.set_index(["side", "query"])
    assert list(table.loc["a", "exact_symbol"]) == ["KEEP", "ONLYA", "UNQ", "UNQ", "UNQ-2"]
    assert table.loc[("a", "ONLYA"), "report_class"] == "lost_by_symbol"
    assert table.loc[("a", "KEEP"), "report_class"] == "kept"
    assert set(table["by_id"]) == {""} and report_.summary["methods"]["by_id"]["a"] is None
    assert table.loc[("a", "UNQ-1"), "by_symbol"] == "kept"
    assert table.loc[("a", "UNQ-2"), "report_class"] == "kept"


def test_a_list_is_dated_from_its_own_identifiers_by_default(api):
    """Without a release, each list is read at the range its identifiers date it to; the sentence says so.

    Fails if a list is read at the target release, or the provenance does not name the dating.
    """
    report_ = api.join([e(2), e(7), e(8), e(11), e(16)], [e(3), e(9), e(17), e(19)])
    sides = report_.summary["sides"]
    assert sides["a"]["from_release"] == "infer" and sides["a"]["read_at"] == "1-4"
    assert sides["b"]["read_at"] == "5-9"
    assert report_.provenance.options["read_at_a"] == "1-4"
    assert "as their identifiers date them" in report.methods_sentence(report_)


def test_the_methods_sentence_states_the_version_the_graph_and_the_counts(joined):
    """The sentence names the version, the graph, how each list was read, the target and the counts by route.

    Fails if a count of the sentence disagrees with the summary.
    """
    assert report.methods_sentence(joined) == (
        f"Gene lists were joined with IDTrack {idtrack.__version__} (graph homo_sapiens 1-9, content digest none (a "
        "graph made in memory)): the first list (9 features) was read at Ensembl 3 and the second (6 features) at "
        "Ensembl 8, and each feature was carried to Ensembl 9 through the identifier history; of the features with "
        "one gene, 12 on the identifier itself or Ensembl's gene id history and 0 on IDTrack's inference (the "
        "identical place, or an identifier two genes carried); 1 feature was a tie of several genes, 2 had no gene "
        "at Ensembl 9, and 3 features that exact matching lost were joined through identifier history."
    )


class _Tags(html.parser.HTMLParser):
    """Collect the tags and attributes of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.attributes: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attributes.extend(attrs)


def test_the_page_is_one_well_formed_file_with_no_script_and_no_reference_outside(joined, tmp_path):
    """The page parses as XML and as HTML, holds no script, link or address, and states the sentence and provenance.

    Fails if the page loads anything (a script, a style sheet, a font, an image) or is not well formed.
    """
    path = tmp_path / "join.html"
    report.write_join_html(joined, str(path))
    page = path.read_text(encoding="utf-8")
    ElementTree.fromstring(page.split("\n", 1)[1])  # noqa: S314 - well formed after the doctype
    tags = _Tags()
    tags.feed(page)
    assert "script" not in tags.tags and "link" not in tags.tags and "img" not in tags.tags
    assert not [a for a in tags.attributes if a[0] in ("src", "href")]
    assert "http" not in page and "url(" not in page and "@import" not in page
    assert report.methods_sentence(joined).replace("'", "&#x27;") in page
    assert "<h3>merged_in_list</h3>" in page and joined.provenance.written in page


def test_the_table_is_written_with_its_provenance_and_read_back(joined, tmp_path):
    """TSV: the comment lines of provenance, the header, every row; read back equal.

    Fails if the provenance is lost or a column changes on the way.
    """
    path = tmp_path / "join.tsv"
    report.write_table(joined.table, joined.provenance, str(path))
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == f"# IDTrack {idtrack.__version__}" and lines[1].startswith("# graph homo_sapiens 1-9 ")
    frame, provenance = report.read_table(str(path))
    assert provenance == joined.provenance
    assert list(frame.columns) == list(joined.table.columns) and len(frame) == len(joined.table)
    assert list(frame["report_class"]) == list(joined.table["report_class"])


def test_parquet_where_pyarrow_is_installed(joined, tmp_path):
    """Parquet holds the table and the provenance in its metadata.

    Fails if the provenance is not in the file.
    """
    pytest.importorskip("pyarrow")
    path = tmp_path / "join.parquet"
    report.write_table(joined.table, joined.provenance, str(path))
    frame, provenance = report.read_table(str(path))
    assert provenance == joined.provenance and len(frame) == len(joined.table)


def test_parquet_without_pyarrow_names_the_extra(joined, tmp_path, monkeypatch):
    """Without pyarrow, writing Parquet raises an ImportError that names the extra to install."""
    import builtins

    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name.startswith("pyarrow"):
            raise ImportError(name)
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match=r"idtrack\[parquet\]"):
        report.write_table(joined.table, joined.provenance, str(tmp_path / "join.parquet"))


def test_wrong_arguments_are_refused(api):
    """Counts of another length, and an empty path, are refused with the argument named."""
    with pytest.raises(InvalidArgumentError, match="counts_a"):
        api.join(gene_list(A), gene_list(B), from_release_a=3, from_release_b=8, counts_a=[1.0])
    with pytest.raises(InvalidArgumentError, match="`a`"):
        api.join("", gene_list(B))


@pytest.mark.wrong_argument_type
def test_counts_that_are_not_numbers_are_refused(api):
    """Counts that are not numbers, or a string, are refused with the argument named."""
    with pytest.raises(ArgumentTypeError, match="counts_b"):
        api.join(gene_list(A), gene_list(B), from_release_a=3, from_release_b=8, counts_b=["x"] * len(B))
    with pytest.raises(ArgumentTypeError, match="counts_a"):
        api.join(gene_list(A), gene_list(B), counts_a="10")


def test_the_class_rule_in_its_order():
    """The rule of :py:func:`idtrack.report.join_class` and of the methods' outcome, case by case."""
    assert report.method_outcome(frozenset({"g"}), []) == "lost"
    assert report.method_outcome(frozenset({"g"}), [frozenset({"h"})]) == "another_gene"
    assert report.method_outcome(frozenset({"g"}), [frozenset({"h"}), frozenset({"g"})]) == "kept"
    assert report.method_outcome(frozenset({"g"}), [frozenset()]) == "kept"  # a partner without an answer
    assert report.method_outcome(frozenset(), [frozenset({"h"})]) == "kept"


# --------------------------------------------------------------------------------------- the graph of real organisms


needs_tables = pytest.mark.skipif(
    not tables_path("homo_sapiens").is_file(), reason="the cut human tables are not available"
)


@needs_tables
def test_a_join_of_two_releases_gene_ids_on_the_graph_of_human(real_world):
    """The gene ids of 75 joined with those of 98: every class's rule holds on its row, the summary sums the table.

    Fails if a class contradicts its own columns (a kept feature without a partner, a restored one that exact
    matching joins), if a feature is joined to a partner of another gene, or if the counts of the summary are not
    those of the table.
    """
    api = real_world("homo_sapiens").api
    graph = api.graph
    genes = [n for n in graph.nodes if graph.node_type(n) == ids.GENE and ids.split(n)[1] not in ids.SENTINEL_VERSIONS]
    old = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 75)})
    new = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 98)})
    report_ = api.join(old, new)
    table = report_.table
    assert len(table) == len(old) + len(new)
    for row in table.itertuples(index=False):
        if row.report_class == "kept":
            assert row.history == "kept" and row.by_id_then_symbol == "kept" and row.partner
        if row.report_class == "restored":
            assert row.history == "kept" and row.by_id_then_symbol == "lost"
        if row.report_class in ("lost_by_id", "lost_by_symbol"):
            assert row.history == "lost" and not row.partner
        if row.status == "tie":
            assert row.report_class == "tie"
    by_query = {(r.side, r.query): set(r.gene.split(";")) for r in table.itertuples(index=False)}
    for row in table.itertuples(index=False):
        for partner in filter(None, row.partner.split(";")):
            other = "b" if row.side == "a" else "a"
            assert by_query[(row.side, row.query)] & by_query[(other, partner)]
    for side in ("a", "b"):
        counted = table[table["side"] == side]["report_class"].value_counts().to_dict()
        assert {k: v["features"] for k, v in report_.summary["classes"][side].items() if v["features"]} == counted
    assert {"kept", "restored", "lost_by_id"} <= set(table["report_class"])


# --------------------------------------------------------------------------------------------------- the command


PIG = "sus_scrofa"


@pytest.fixture(scope="module")
def pig_graph(real_world) -> str:
    """The file of the graph of pig, built from its cut tables."""
    world = real_world(PIG)
    return idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)


@pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
def test_the_command_prints_the_summary_and_writes_the_table_and_the_page(pig_graph, tmp_path, capsys):
    """``idtrack join`` prints the provenance and the summary (or JSON), and writes the table and the page.

    Fails if the command is not wired to the join, or the files lack the provenance of the command line.
    """
    api = idtrack.API.load(pig_graph)
    graph = api.graph
    genes = [n for n in graph.nodes if graph.node_type(n) == ids.GENE and ids.split(n)[1] not in ids.SENTINEL_VERSIONS]
    first = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 90)})
    second = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 110)})
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("".join(f"{g}\n" for g in first))
    b.write_text("".join(f"{g}\n" for g in second))
    table, page = tmp_path / "join.tsv", tmp_path / "join.html"
    argv = ["join", pig_graph, str(a), str(b), "--table", str(table), "--report", str(page)]
    assert idtrack_main.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("# IDTrack ") and any(line.startswith("# command idtrack join ") for line in out)
    assert any(line.startswith("Methods: Gene lists were joined with IDTrack") for line in out)
    assert any(line.startswith("kept\t") for line in out)
    frame, provenance = report.read_table(str(table))
    assert len(frame) == len(first) + len(second) and provenance.command.startswith("idtrack join ")
    assert "<h1>Two gene lists joined</h1>" in page.read_text(encoding="utf-8")
    assert idtrack_main.main(["join", pig_graph, str(a), str(b), "--format", "json", "--from-release-b", "110"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["summary"]["sides"]["b"]["read_at"] == "110" and printed["methods_sentence"].startswith("Gene lists")


def test_a_class_outside_the_vocabulary_is_a_fault_of_the_package():
    """A report that would hold a class outside ``REPORT_CLASSES`` raises an IntegrityError, never a caller's error."""
    with pytest.raises(idtrack.errors.IntegrityError, match="outside its vocabulary"):
        report.check_classes("join", ["kept", "swapped"])


def test_the_report_s_methods_write_what_the_module_s_functions_write(joined, tmp_path):
    """``methods_sentence``, ``to_html`` and ``to_tsv`` of a join's report are the functions of :py:mod:`idtrack.report`."""
    assert joined.methods_sentence() == report.methods_sentence(joined)
    joined.to_html(str(tmp_path / "a.html"))
    report.write_join_html(joined, str(tmp_path / "b.html"))
    assert (tmp_path / "a.html").read_text() == (tmp_path / "b.html").read_text()
    joined.to_tsv(str(tmp_path / "a.tsv"))
    frame, provenance = report.read_table(str(tmp_path / "a.tsv"))
    assert provenance == joined.provenance and len(frame) == len(joined.table)


@pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
def test_the_report_is_written_as_json_and_read_back_and_the_command_prints_it(pig_graph, tmp_path, capsys):
    """A join with counts on one list only is written as JSON and read back; the command prints its ``to_dict()``.

    The JSON is strict and the frames come back with their columns, order and dtypes.

    Fails if a missing count is written as NaN (refused by strict JSON) or read back as anything but missing, if a
    number is written as text or text as a number, if a frame comes back with other columns, order or dtypes, or if
    ``idtrack join --format json`` prints another serialisation than the report's own.
    """
    import pandas as pd

    api = idtrack.API.load(pig_graph)
    graph = api.graph
    genes = [n for n in graph.nodes if graph.node_type(n) == ids.GENE and ids.split(n)[1] not in ids.SENTINEL_VERSIONS]
    first = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 90)})[:40]
    second = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 110)})[:30]
    joined = api.join(first, second, counts_a=[float(i + 1) for i in range(len(first))])
    data = json.loads(json.dumps(joined.to_dict(), allow_nan=False))
    assert list(data) == ["table", "summary", "top", "provenance", "methods_sentence"]
    assert list(data["table"][0]) == list(join.TABLE_COLUMNS) == list(joined.table.columns)
    assert {row["counts"] for row in data["table"] if row["side"] == "b"} == {None}
    assert all(isinstance(row["position"], int) and isinstance(row["candidates"], int) for row in data["table"])
    assert all(isinstance(row["query"], str) for row in data["table"])
    back = JoinReport.from_dict(data)
    pd.testing.assert_frame_equal(back.table, joined.table)
    assert back.top.keys() == joined.top.keys()
    for name, frame in joined.top.items():
        pd.testing.assert_frame_equal(back.top[name], frame)
    assert back.summary == joined.summary and back.provenance == joined.provenance
    assert back.methods_sentence() == data["methods_sentence"]
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("".join(f"{g}\n" for g in first))
    b.write_text("".join(f"{g}\n" for g in second))
    assert idtrack_main.main(["join", pig_graph, str(a), str(b), "--format", "json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    read = [idtrack.read_gene_list(str(path)) for path in (a, b)]
    expected = json.loads(json.dumps(api.join(*read).to_dict(), allow_nan=False))
    expected["provenance"] = printed["provenance"]  # the command's line and the time of the call
    assert printed == expected
