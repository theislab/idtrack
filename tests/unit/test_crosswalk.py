"""The whole-release table (:py:mod:`idtrack.crosswalk`): every gene id of one release with its class at another.

The graph written by hand of :py:mod:`tests._report_graph` holds every class at a known place; the graph of human
built from the cut tables is checked against Ensembl's tables (which ids are active where); the command and the tool
run on the graph of pig. Each test says the plausible wrong version it fails under.
"""

from __future__ import annotations

import hashlib
import json

import pytest

import idtrack
import idtrack.__main__ as idtrack_main
from idtrack import API, crosswalk, report
from idtrack.errors import ArgumentTypeError, UnknownReleaseError
from idtrack.results import REPORT_CLASSES, Crosswalk
from tests._real_tables import SNAPSHOT, tables_path
from tests._report_graph import e, report_graph, v
from tests._tools import TOOLS, load_tool


@pytest.fixture(scope="module")
def api() -> API:
    """The API over the reports' graph."""
    return API(report_graph())


def by_id(table) -> dict:
    """The rows of a crosswalk by old id."""
    return {row["old_id"]: row for row in table.to_dict(orient="records")}


def test_every_class_stands_where_its_rule_puts_it(api):
    """From 3 to 9, the ids not active at 9: each class by the fields of its conversion.

    Fails if a split is called a tie (the record names several genes), a gene the content decided is called inferred
    or replaced, a successor already present is called replaced, or a retired id gets a gene.
    """
    walked = by_id(api.crosswalk(3, 9).table)
    assert {old: row["report_class"] for old, row in walked.items()} == {
        e(2): "replaced",
        e(7): "merged_into_present",
        e(8): "split",
        e(11): "retired",
        e(16): "restored_by_transcript",
        e(18): "tie",
        e(21): "inferred",
    }
    assert walked[e(21)]["inferred_by"] == "shared_identifier" and walked[e(21)]["decided_by"] == "shared_identifier"
    assert walked[e(16)]["decided_by"] == "content" and walked[e(16)]["new_ids"] == v(17)
    assert walked[e(8)]["new_ids"] == f"{v(9)};{v(10)}" and walked[e(8)]["new_symbols"] == "SPLA;SPLB"
    assert walked[e(7)]["new_at_old_release"] == "yes" and walked[e(2)]["new_at_old_release"] == "no"
    assert walked[e(11)]["new_ids"] == "" and walked[e(11)]["status"] == "unresolved"


def test_every_id_with_all_ids_and_the_ids_that_stay_are_the_same(api):
    """With ``all_ids`` every id active at the earlier release is listed; one still active at the later is ``same``.

    Fails if an id active at both releases is left out, or is called replaced.
    """
    table = api.crosswalk(3, 9, all_ids=True).table
    walked = by_id(table)
    active_at_3 = {e(n) for n in (1, 2, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 18, 21)}
    assert set(walked) == active_at_3
    assert walked[e(1)]["report_class"] == "same" and walked[e(1)]["old_symbol"] == "KEEP"
    assert walked[e(4)]["report_class"] == "same" and (walked[e(4)]["old_symbol"], walked[e(4)]["new_symbols"]) == (
        "SWAP",
        "",
    )
    assert list(table["old_id"]) == sorted(active_at_3)


def test_the_columns_say_what_each_answer_rests_on_and_the_scores_are_listed_never_multiplied(api):
    """The record's event scores are listed as Ensembl gave them; the path names the events; the columns are fixed.

    Fails if scores are multiplied along a path, or the columns are another set or order.
    """
    table = api.crosswalk(3, 9).table
    assert list(table.columns) == list(crosswalk.CROSSWALK_COLUMNS)
    walked = by_id(table)
    assert walked[e(2)]["ensembl_scores"] == "0.9" and walked[e(8)]["ensembl_scores"] == "0.6;0.4"
    assert walked[e(2)]["path"] == f"{v(2)} (3): {v(2)} → {v(3)} (4→5, 0.9)"
    assert walked[e(2)]["route"] == "gene_record" and walked[e(2)]["links"].startswith("gene_record")
    assert walked[e(2)]["old_version"] == "1" and walked[e(2)]["old_release"] == 3 and walked[e(2)]["new_release"] == 9
    assert walked[e(2)]["record_answer"] == v(3) and walked[e(2)]["class"].startswith("record/")


def test_a_later_release_walks_the_history_backwards(api):
    """From 9 to 3, the successor of a replaced id is carried back to it."""
    walked = by_id(api.crosswalk(9, 3).table)
    assert walked[e(3)]["new_ids"] == v(2) and walked[e(3)]["report_class"] == "replaced"


def test_the_class_rule_of_a_conversion_alone(api):
    """:py:func:`idtrack.report.crosswalk_class` reads only the result's fields and the ids active before."""
    result = api.convert(e(7), 3, 9)
    assert report.crosswalk_class(result, e(7), {v(6): True}) == "merged_into_present"
    assert report.crosswalk_class(result, e(7), {v(6): False}) == "replaced"
    assert report.crosswalk_class(api.convert(e(1), 3, 9), e(1), {v(1): True}) == "same"
    assert set(REPORT_CLASSES["crosswalk"]) == {
        "same", "replaced", "merged_into_present", "split", "restored_by_transcript", "inferred", "retired", "tie",
        "error",
    }  # fmt: skip


def test_wrong_releases_are_refused(api):
    """A release outside the graph is refused with the argument named."""
    with pytest.raises(UnknownReleaseError, match="from_release"):
        api.crosswalk(0, 9)
    with pytest.raises(UnknownReleaseError, match="to_release"):
        api.crosswalk(3, 99)


@pytest.mark.wrong_argument_type
def test_all_ids_that_is_not_a_boolean_is_refused(api):
    """``all_ids`` that is not a boolean is refused with the argument named."""
    with pytest.raises(ArgumentTypeError, match="all_ids"):
        api.crosswalk(3, 9, all_ids="yes")


def test_the_table_is_written_with_its_provenance(api, tmp_path):
    """TSV with the comment lines of provenance (the releases and ``all_ids`` among the options), read back equal."""
    walked = api.crosswalk(3, 9)
    path = tmp_path / "crosswalk.tsv"
    report.write_table(walked.table, walked.provenance, str(path))
    frame, provenance = report.read_table(str(path))
    assert provenance == walked.provenance
    assert provenance.options == {"from_release": 3, "to_release": 9, "all_ids": False, "inference": True}
    assert list(frame["old_id"]) == list(walked.table["old_id"]) and list(frame.columns) == list(walked.table.columns)


# --------------------------------------------------------------------------------------- the graph of real organisms


@pytest.mark.skipif(not tables_path("homo_sapiens").is_file(), reason="the cut human tables are not available")
def test_the_ids_listed_are_those_ensembl_lists_at_one_release_and_not_at_the_other(real_world):
    """The crosswalk of 75 to 76 lists exactly the gene ids Ensembl's tables list at 75 and not at 76.

    Fails if an id of a patch, of another form or of another release is listed, or one is left out.
    """
    world = real_world("homo_sapiens")
    api = world.api
    listed = {release: set(world.genes_at(release)) for release in (75, 76)}
    table = api.crosswalk(75, 76).table
    assert set(table["old_id"]) == listed[75] - listed[76]
    assert set(table["report_class"]) <= set(REPORT_CLASSES["crosswalk"])
    for row in table.to_dict(orient="records"):
        if row["report_class"] in ("replaced", "merged_into_present", "same"):
            assert row["decided_by"] in ("record", "same_release") and row["status"] == "converted"
        if row["report_class"] == "retired":
            assert row["new_ids"] == ""


# --------------------------------------------------------------------------------------- the command and the tool


PIG = "sus_scrofa"
needs_pig = pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")


@pytest.fixture(scope="module")
def pig_graph(real_world) -> str:
    """The file of the graph of pig, built from its cut tables."""
    world = real_world(PIG)
    return idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)


@needs_pig
def test_the_command_writes_the_table_or_prints_it(pig_graph, tmp_path, capsys):
    """``idtrack crosswalk`` prints the table with its provenance, or writes it and prints the counts per class."""
    assert idtrack_main.main(["crosswalk", pig_graph, "89", "90"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("# IDTrack ") and any(line.startswith("# command idtrack crosswalk ") for line in out)
    header = next(line for line in out if not line.startswith("#"))
    assert header.split("\t") == list(crosswalk.CROSSWALK_COLUMNS)
    path = tmp_path / "walk.tsv"
    assert idtrack_main.main(["crosswalk", pig_graph, "89", "90", "--out", str(path), "--all-ids"]) == 0
    printed = capsys.readouterr().out.splitlines()
    frame, provenance = report.read_table(str(path))
    assert printed[0] == f"{path}\t{len(frame)} gene ids of 89 at 90" and provenance.options["all_ids"] is True


needs_tools = pytest.mark.skipif(not TOOLS.is_dir(), reason="tools/ is not beside the tests")


@needs_tools
@needs_pig
def test_the_tool_writes_each_pair_and_a_manifest(pig_graph, tmp_path):
    """The tool writes one file per pair and the manifest with rows, bytes and checksums; a second run is identical.

    Fails if a file differs from the crosswalk of its pair, or the manifest does not describe the files written.
    """
    tool = load_tool("make_crosswalks")
    out = tmp_path / "walks"
    assert tool.main([pig_graph, "--out", str(out), "--pairs", "89:90,110:114", "--all-ids-pairs", "89:90"]) == 0
    manifest = json.loads((out / "crosswalk_sus_scrofa_manifest.json").read_text())
    files = {entry["file"]: entry for entry in manifest["files"]}
    assert set(files) == {
        "crosswalk_sus_scrofa_89_90.tsv",
        "crosswalk_sus_scrofa_110_114.tsv",
        "crosswalk_sus_scrofa_89_90_all_ids.tsv",
    }
    api = idtrack.API.load(pig_graph)
    frame, _ = report.read_table(str(out / "crosswalk_sus_scrofa_110_114.tsv"))
    assert list(frame["old_id"]) == list(api.crosswalk(110, 114).table["old_id"])
    assert files["crosswalk_sus_scrofa_110_114.tsv"]["rows"] == len(frame)
    for name, entry in files.items():
        data = (out / name).read_bytes()
        assert entry["bytes"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["graph"]["organism"] == "sus_scrofa" and manifest["graph"]["digest"]
    sums = {name: entry["table_sha256"] for name, entry in files.items()}
    assert tool.main([pig_graph, "--out", str(out), "--pairs", "89:90,110:114", "--all-ids-pairs", "89:90"]) == 0
    again = json.loads((out / "crosswalk_sus_scrofa_manifest.json").read_text())
    assert {entry["file"]: entry["table_sha256"] for entry in again["files"]} == sums


def test_the_crosswalk_s_methods_write_its_table(api, tmp_path):
    """``to_tsv`` writes the table with its provenance; ``to_parquet`` names the extra or writes Parquet."""
    walked = api.crosswalk(3, 9)
    walked.to_tsv(str(tmp_path / "w.tsv"))
    frame, provenance = report.read_table(str(tmp_path / "w.tsv"))
    assert provenance == walked.provenance and list(frame["old_id"]) == list(walked.table["old_id"])
    with pytest.raises(idtrack.errors.InvalidArgumentError, match=".parquet"):
        walked.to_parquet(str(tmp_path / "w.tsv"))


@pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
def test_the_table_is_written_as_json_and_read_back_with_its_dtypes(pig_graph):
    """A crosswalk of the cut pig graph writes strict JSON, its releases as integers, and reads back equal.

    Fails if a release is written as text, a cell of text as a number, or if the table comes back with other columns,
    order or dtypes.
    """
    import pandas as pd

    walked = API.load(pig_graph).crosswalk(100, 115, all_ids=True)
    data = json.loads(json.dumps(walked.to_dict(), allow_nan=False))
    assert list(data) == ["table", "provenance"] and data["table"]
    assert list(data["table"][0]) == list(crosswalk.CROSSWALK_COLUMNS)
    assert all(isinstance(row["old_release"], int) and isinstance(row["old_id"], str) for row in data["table"])
    back = Crosswalk.from_dict(data)
    pd.testing.assert_frame_equal(back.table, walked.table)
    assert back.provenance == walked.provenance
