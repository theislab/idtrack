"""The harmonizer's reading of each dataset at its own date, its ties by a written rule, the mask and the provenance.

Graphs written by hand (:py:class:`tests.unit.test_track.GraphBuilder`, releases 1 to 9 on one assembly) give the two
kinds of tie the options act on: the first exception (an id still listed whose transcripts of the release read are
mostly another gene's) and a tie of recorded successors with the old gene's place beside them. The harmonizer runs on
them as on a real graph, through :py:meth:`idtrack.API.convert_many`; the fake engine of
:py:mod:`tests.unit._fake_engine` serves the statuses and the cache.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")
pytest.importorskip("scipy")
from scipy.sparse import csr_matrix  # noqa: E402

from idtrack import API  # noqa: E402
from idtrack.errors import ArgumentTypeError, InvalidArgumentError  # noqa: E402
from idtrack.harmonize import (  # noqa: E402
    TIE_OPTIONS,
    TIE_RULES,
    HarmonizeFeatures,
    feature_table,
    taken_gene,
    tie_rule,
)
from idtrack.releases import ReleaseRange  # noqa: E402
from tests.unit._fake_engine import fake_api  # noqa: E402
from tests.unit.test_engine_decide import kept_id_content_moved, split_at_places  # noqa: E402
from tests.unit.test_track import GraphBuilder  # noqa: E402

GENE = "ensembl_gene"


def _write(folder: pathlib.Path, name: str, features: list[str], dense: bool = False) -> str:
    """Write a dataset of two cells whose counts are 1, 2, 3, ... by feature; sparse unless *dense*."""
    folder.mkdir(parents=True, exist_ok=True)
    x = np.arange(1, 2 * len(features) + 1, dtype=np.float32).reshape(2, len(features))
    adata = ad.AnnData(
        X=x if dense else csr_matrix(x),
        obs=pd.DataFrame(index=[f"{name}_c{i}" for i in range(2)]),
        var=pd.DataFrame(index=features),
    )
    adata.layers["counts"] = (x if dense else csr_matrix(x)) * 10
    path = folder / f"{name}.h5ad"
    adata.write_h5ad(path)
    return str(path)


def _harmonized(builder: GraphBuilder, tmp_path, datasets: dict, **options) -> HarmonizeFeatures:
    """Harmonize datasets ``{name: features}`` (``{name: (features, dense)}``) on a made-up graph, to release 9."""
    builder.track()
    paths = {
        name: _write(tmp_path / "data", name, *(value if isinstance(value, tuple) else (value,)))
        for name, value in datasets.items()
    }
    return HarmonizeFeatures(
        "ties", paths, str(tmp_path / "project"), str(tmp_path / "repository"), 9,
        to_database=GENE, api=API(builder.graph), verbosity=0, **options,
    )  # fmt: skip


def two_successors_without_places() -> GraphBuilder:
    """A (1-4) splits at 4 into B and C with equal scores; no gene has a place."""
    builder = GraphBuilder(range(1, 10))
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    return builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)


# ---------------------------------------------------------------------------------------------------------------------
# The rule of a tie and the options, from the rows of evidence


def test_the_first_exception_is_a_tie_kept_unconverted_and_named_by_its_rule(tmp_path):
    """The id kept while its transcripts moved, read at release 2: a tie of A and B, kept, with the rule's name.

    Fails where the harmonizer takes one gene of the tie silently (the id, or the holder), or names no rule.
    """
    h = _harmonized(kept_id_content_moved(), tmp_path, {"d": ["A.1"]}, from_release_by_dataset={"d": 2})
    row = h.feature_table("d").loc["A.1"]
    assert (row["status"], row["tie"], row["taken_by"]) == ("tie", "first_exception", None)
    assert row["reason"] == "a tie of 2 genes (first_exception): A.1;B.1" and pd.isna(row["ensembl_gene"])
    assert (row["decided_by"], row["read_at"], row["record_answer"]) == ("tie", "2", "A.1")
    adata, _, _ = h.feature_harmonizer("d")
    assert adata.var.loc["A.1", "idtrack_status"] == "unconverted_tie"
    assert adata.var.loc["A.1", "idtrack_tie"] == "first_exception"


def test_take_transcript_holder_takes_the_gene_that_holds_the_transcripts(tmp_path):
    """With the option, the first exception's tie gives the gene that holds two of the id's three transcripts.

    Fails where the option takes the id, acts on another kind of tie, or does not say that it took the gene.
    """
    h = _harmonized(
        kept_id_content_moved(), tmp_path, {"d": ["A.1"]}, from_release_by_dataset={"d": 2}, take_transcript_holder=True
    )
    row = h.feature_table("d").loc["A.1"]
    assert (row["status"], row["ensembl_gene"], row["tie"], row["taken_by"]) == (
        "converted",
        "B.1",
        "first_exception",
        "take_transcript_holder",
    )
    assert row["reason"].startswith("the tie of the id A.1 and B.1, which holds more of its transcripts")
    adata, _, _ = h.feature_harmonizer("d")
    assert adata.var_names.tolist() == ["B.1"] and adata.var.loc["B.1", "idtrack_taken_by"] == "take_transcript_holder"
    other = _harmonized(
        kept_id_content_moved(), tmp_path / "other", {"d": ["A.1"]}, from_release_by_dataset={"d": 2},
        take_nearest_successor=True,
    )  # fmt: skip
    assert other.feature_table("d").loc["A.1", "status"] == "tie"  # the other option does not act on this tie


def test_take_nearest_successor_takes_the_successor_at_the_old_place(tmp_path):
    """A split into B (half A's place) and C (apart): a tie of the record; the option takes B, the nearest.

    Fails where the option takes a successor without a row of place, or where the first option acts on this tie.
    """
    plain = _harmonized(split_at_places(), tmp_path / "plain", {"d": ["A.1"]}, from_release_by_dataset={"d": 2})
    assert plain.feature_table("d").loc["A.1", ["status", "tie"]].tolist() == ["tie", "record"]
    holder = _harmonized(
        split_at_places(), tmp_path / "holder", {"d": ["A.1"]}, from_release_by_dataset={"d": 2},
        take_transcript_holder=True,
    )  # fmt: skip
    assert holder.feature_table("d").loc["A.1", "status"] == "tie"
    h = _harmonized(
        split_at_places(), tmp_path, {"d": ["A.1"]}, from_release_by_dataset={"d": 2}, take_nearest_successor=True
    )
    row = h.feature_table("d").loc["A.1"]
    assert (row["status"], row["ensembl_gene"], row["taken_by"]) == ("converted", "B.1", "take_nearest_successor")
    assert row["reason"].endswith("took B.1, the one nearest the old gene's place (half)")


def test_take_nearest_successor_takes_nothing_without_a_place_compared(tmp_path):
    """Two recorded successors and no place: the tie stays with the option on."""
    h = _harmonized(
        two_successors_without_places(), tmp_path, {"d": ["A.1"]}, from_release_by_dataset={"d": 2},
        take_nearest_successor=True, take_transcript_holder=True,
    )  # fmt: skip
    row = h.feature_table("d").loc["A.1"]
    assert (row["status"], row["tie"], row["taken_by"]) == ("tie", "record", None)


def test_the_rule_and_the_option_are_functions_of_the_result_alone(tmp_path):
    """``tie_rule`` and ``taken_gene`` read the result's fields and rows; a result read back from JSON gives the same."""
    builder = kept_id_content_moved()
    builder.track()
    result = API(builder.graph).convert("A.1", from_release=2)
    again = type(result).from_dict(json.loads(json.dumps(result.to_dict())))
    for each in (result, again):
        assert tie_rule(each) == "first_exception"
        assert taken_gene(each) is None and taken_gene(each, take_nearest_successor=True) is None
        assert taken_gene(each, take_transcript_holder=True)[:2] == ("B.1", "take_transcript_holder")
    one = API(builder.graph).convert("A.1")  # without a release the id labels itself: no tie
    assert tie_rule(one) is None and taken_gene(one, True, True) is None
    assert set(TIE_OPTIONS) == {"take_transcript_holder", "take_nearest_successor"}
    assert {"first_exception", "record", "range"} <= set(TIE_RULES)


def test_a_tie_of_a_range_s_releases_is_no_tie_an_option_acts_on(tmp_path):
    """Read at 1 to 9, A's answer differs between the releases (the first exception before 5): the rule is ``range``."""
    h = _harmonized(
        kept_id_content_moved(), tmp_path, {"d": ["A.1"]}, from_release_by_dataset={"d": ReleaseRange(2, 9)},
        take_transcript_holder=True,
    )  # fmt: skip
    row = h.feature_table("d").loc["A.1"]
    assert (row["status"], row["tie"], row["read_at"]) == ("tie", "range", "2-9")
    assert "answers_differ_in_range" in row["notes"]


# ---------------------------------------------------------------------------------------------------------------------
# Each dataset read at its own date


def test_each_dataset_is_read_as_it_says_and_infer_is_the_default(tmp_path):
    """A release, a range, a year and the default ``"infer"`` per dataset; the provenance names each.

    Fails where a dataset without a reading is read without a release, or where one dataset's reading reaches another.
    """
    h = _harmonized(
        kept_id_content_moved(), tmp_path, {"d": ["A.1"], "e": ["A.1"], "f": ["A.1"]},
        from_release_by_dataset={"d": 2, "e": "5-9"},
    )  # fmt: skip
    assert h.readings == {"d": 2, "e": ReleaseRange(5, 9), "f": "infer"}
    tables = {name: h.feature_table(name).loc["A.1"] for name in h.readings}
    assert tables["d"]["status"] == "tie" and tables["e"]["status"] == "converted"
    datasets = h.provenance()["datasets"]
    assert (datasets["d"]["from_release"], datasets["d"]["read_at"]) == ("2", "2")
    assert (datasets["e"]["from_release"], datasets["e"]["read_at"]) == ("5-9", "5-9")
    # the made-up releases have no dates, so the dataset cannot be dated: it is read as without a release
    assert datasets["f"]["from_release"] == "infer" and "cannot tell" in datasets["f"]["dating"]
    assert "read_at" not in datasets["f"] and tables["f"]["status"] == "converted" and tables["f"]["read_at"] == "9"
    assert datasets["d"]["by_status"] == {"tie": 1} and datasets["d"]["ties_by_rule"] == {"first_exception": 1}
    every = _harmonized(kept_id_content_moved(), tmp_path / "every", {"d": ["A.1"], "e": ["A.1"]},
                        from_release_by_dataset=2)  # fmt: skip
    assert every.readings == {"d": 2, "e": 2}


def test_a_dataset_read_by_its_year_is_dated_within_the_releases_in_use_then(tmp_path):
    """A year of writing is recorded as given and the provenance holds the releases read and the dating."""
    api = fake_api(tmp_path / "repository", {"G": {"ENSG1.1": {GENE: ["ENSG1.1"]}}}, releases=(100, 101))
    paths = {"d": _write(tmp_path / "data", "d", ["G"])}
    h = HarmonizeFeatures("y", paths, str(tmp_path / "p"), str(tmp_path / "repository"), 101, to_database=GENE,
                          api=api, verbosity=0, from_release_by_dataset={"d": "2020"})  # fmt: skip
    assert h.readings == {"d": "2020"}
    options = h.matchings["d"].provenance.options
    assert options["written"] == "2020" and options["read_at"] == "100-101" and "dating" in options
    assert h.provenance()["datasets"]["d"]["from_release"] == "2020"


def _refused(tmp_path, **arguments):
    """Construct a harmonizer with *arguments* and return the fake engine (it must not have been asked)."""
    api = fake_api(tmp_path / "repository", {"G": {"ENSG1.1": {GENE: ["ENSG1.1"]}}})
    paths = {"d": _write(tmp_path / "data", "d", ["G"])}
    HarmonizeFeatures("y", paths, str(tmp_path / "p"), str(tmp_path / "r"), 101, to_database=GENE, api=api,
                      verbosity=0, **arguments)  # fmt: skip
    return api


@pytest.mark.parametrize("reading", ["soon", "74-", "2014-6-1"])
def test_a_reading_that_is_none_of_the_four_is_refused_before_any_conversion(tmp_path, reading):
    """Not a release, a range, ``"infer"`` or a time of writing: the error names the dataset."""
    with pytest.raises(InvalidArgumentError, match=r"from_release_by_dataset\['d'\]"):
        _refused(tmp_path, from_release_by_dataset={"d": reading})


@pytest.mark.wrong_argument_type
@pytest.mark.parametrize("reading", [None, 2.5, ["infer"]])
def test_a_reading_of_another_type_is_refused(tmp_path, reading):
    """A reading of another type is refused with the dataset named; an option of ties must be a boolean."""
    with pytest.raises(InvalidArgumentError, match=r"from_release_by_dataset\['d'\]"):
        _refused(tmp_path, from_release_by_dataset={"d": reading})
    with pytest.raises(ArgumentTypeError, match="take_transcript_holder"):
        _refused(tmp_path / "option", take_transcript_holder="yes")


# ---------------------------------------------------------------------------------------------------------------------
# The statuses, the mask, the provenance and the report


def test_each_status_of_an_input_feature(tmp_path):
    """Converted, without a final id, a tie, unresolved, not in the graph, a missing value and an error."""
    answers = {
        "ONE": {"ENSG1.1": {"HGNC Symbol": ["ONE"]}},
        "NONAME": {"ENSG2.1": {}},
        "TWO": {"ENSG3.1": {"HGNC Symbol": ["X"]}, "ENSG4.1": {}},
        "GONE": {},
        "ERR": {"ENSG5.1": {}},
        **{gene: {gene: {"HGNC Symbol": names}} for gene, names in (("ENSG1.1", ["ONE"]), ("ENSG3.1", ["X"]))},
    }
    from idtrack.errors import SearchBudgetExceededError

    api = fake_api(
        tmp_path / "repository", answers, errors={"ERR": SearchBudgetExceededError("ERR", 201, 1.5, 200, 30.0)}
    )
    names = ["ONE", "NONAME", "TWO", "GONE", "ABSENT", "nan", "ERR"]
    table = api.convert_many(names, to_database=GENE)
    gene_names = {"ENSG1.1": ["ONE"], "ENSG2.1": [], "ENSG3.1": ["X"], "ENSG4.1": []}
    statuses = feature_table(names, table, gene_names)["status"].tolist()
    assert statuses == ["converted", "converted_no_final_id", "tie", "unresolved", "not_in_graph", "missing_value",
                        "error"]  # fmt: skip


def test_the_mask_the_provenance_and_a_round_trip_through_a_file(tmp_path):
    """The merged object says where each feature was measured and how each dataset was read, and is written whole.

    One dataset is sparse and one dense; the mask is ``True`` exactly where a dataset has the feature, the zeros a
    dataset lacks are filled, and ``uns["idtrack"]`` holds no ``None`` (an ``.h5ad`` file cannot).
    """
    builder = split_at_places()
    builder.gene("D", [(1, 1, 9)])
    h = _harmonized(
        builder, tmp_path, {"d": (["A.1", "D.1"], True), "e": ["D.1"]}, from_release_by_dataset={"d": 2},
        take_nearest_successor=True,
    )  # fmt: skip
    merged = h.unify_multiple_anndatas(merge="sum")
    measured = merged.varm["idtrack_measured"]
    assert list(measured.columns) == ["d", "e"]
    assert measured.loc["B.1"].tolist() == [True, False] and measured.loc["D.1"].tolist() == [True, True]
    assert merged[merged.obs["handle_anndata"] == "e", "B.1"].X.toarray().ravel().tolist() == [0, 0]
    provenance = merged.uns["idtrack"]
    assert provenance["options"]["take_nearest_successor"] is True and provenance["options"]["merge"] == "sum"
    assert provenance["datasets"]["d"]["taken_by"] == {"take_nearest_successor": 1}
    assert provenance["to_release"] == 9 and set(provenance["graph"]) >= {"organism", "snapshot_release"}
    path = tmp_path / "merged.h5ad"
    merged.write_h5ad(path)
    back = ad.read_h5ad(path)
    assert back.varm["idtrack_measured"].equals(measured)
    assert back.uns["idtrack"]["datasets"]["d"]["from_release"] == "2"
    assert back.var.loc["B.1", "idtrack_taken_by_d"] == "take_nearest_successor"
    one, _, _ = h.feature_harmonizer("e")
    assert list(one.uns["idtrack"]["datasets"]) == ["e"]


def test_the_report_counts_features_and_counts_by_status_tie_option_and_route(tmp_path):
    """Per dataset and over all: by status, by the rule of each tie, by the option that took a gene, by route.

    The counts are the sums of a layer over the cells; the section ``first_exception`` counts the ids it answered.
    """
    h = _harmonized(
        kept_id_content_moved(), tmp_path, {"d": ["A.1"], "e": ["A.1", "B.1"]},
        from_release_by_dataset={"d": 2, "e": 2}, take_transcript_holder=True,
    )  # fmt: skip
    plain = _harmonized(kept_id_content_moved(), tmp_path / "plain", {"d": ["A.1"]}, from_release_by_dataset=2)
    report = plain.report()
    assert list(report.columns) == ["dataset", "section", "value", "features"]
    rows = {(r.section, r.value): r.features for r in report.itertuples() if r.dataset == "d"}
    assert rows == {("status", "tie"): 1, ("tie", "first_exception"): 1, ("first_exception", "tie"): 1}
    report = h.report(counts="counts")
    every = report[report["dataset"].isna()].set_index(["section", "value"])
    assert every.loc[("status", "converted"), "features"] == 3
    assert every.loc[("taken_by", "take_transcript_holder"), "features"] == 2
    assert every.loc[("tie", "first_exception"), "features"] == 2
    # d: A.1 has 10 + 20 molecules in the layer; e: A.1 10 + 30 and B.1 20 + 40
    assert every.loc[("tie", "first_exception"), "counts"] == 70.0
    assert every.loc[("status", "converted"), "counts"] == 130.0
    routes = report[(report["dataset"] == "e") & (report["section"] == "route")].set_index("value")["features"]
    assert routes.sum() == 2
    with pytest.raises(InvalidArgumentError, match="neither 'X' nor a layer"):
        h.report(counts="spliced")


def test_a_cache_of_another_format_is_refused(tmp_path):
    """A stored file of an earlier format of the cache is converted again and replaced."""
    answers = {"G": {"ENSG1.1": {GENE: ["ENSG1.1"]}}}
    api = fake_api(tmp_path / "repository", answers)
    paths = {"d": _write(tmp_path / "data", "d", ["G"])}

    def harmonized(api):
        return HarmonizeFeatures("c", paths, str(tmp_path / "p"), str(tmp_path / "repository"), 101,
                                 to_database=GENE, api=api, verbosity=0)  # fmt: skip

    path = pathlib.Path(harmonized(api).result_cache_path("d"))
    stored = json.loads(path.read_text())
    assert stored["header"]["format"] == 7 and stored["provenance"]["options"]["from_release"] == "infer"
    again = fake_api(tmp_path / "repository", answers)
    harmonized(again)
    assert again.engine.calls == []
    stored["header"]["format"] = 6
    path.write_text(json.dumps(stored))
    older = fake_api(tmp_path / "repository", answers)
    harmonized(older)
    assert older.engine.calls and json.loads(path.read_text())["header"]["format"] == 7


# ---------------------------------------------------------------------------------------------------------------------
# An id that answers itself while its transcripts moved (a dataset dated from its own features)


def _kept_id_result():
    """The made-up result of the default reading of a dated list: A answers itself, with the note and B's rows.

    Built from the first exception's tie of a release given, with B a candidate that is not best: what the default
    call gives where a list dates itself and no release is given.
    """
    import dataclasses

    builder = kept_id_content_moved()
    builder.track()
    tie = API(builder.graph).convert("A.1", from_release=2)
    candidates = tuple(dataclasses.replace(c, best=c.gene == "A.1") for c in tie.candidates)
    kept = dataclasses.replace(
        tie, candidates=candidates, answer_genes=("A.1",), tie=False, decided_by="record", status="converted"
    )
    assert kept.genes == ("A.1",) and "id_kept_content_moved" in kept.note_codes()
    return kept


def test_an_id_kept_whose_transcripts_moved_stays_its_own_feature_by_default():
    """Not a tie and nothing dropped: the id is its feature, and the option takes the gene that holds the transcripts.

    Fails where the default moves the feature, or where the option does not read the note and the rows of content.
    """
    kept = _kept_id_result()
    names = {"A.1": ["A"], "B.1": ["B"]}
    row = feature_table(["A.1"], [kept], names).loc["A.1"]
    assert (row["status"], row["ensembl_gene"], row["tie"], row["taken_by"]) == ("converted", "A.1", None, None)
    assert "id_kept_content_moved" in row["notes"]
    row = feature_table(["A.1"], [kept], names, take_transcript_holder=True).loc["A.1"]
    assert (row["status"], row["ensembl_gene"], row["taken_by"]) == ("converted", "B.1", "take_transcript_holder")
    assert row["reason"].startswith("the id A.1 is still listed and B.1 holds more of its transcripts")
    assert feature_table(["A.1"], [kept], names, take_nearest_successor=True).loc["A.1", "ensembl_gene"] == "A.1"
    import dataclasses

    across = dataclasses.replace(kept, assembly_relation="chain")  # the measurement is within one assembly
    assert taken_gene(across, take_transcript_holder=True) is None


def test_the_report_counts_ids_kept_whose_transcripts_moved(tmp_path, monkeypatch):
    """The report's section ``first_exception`` counts the kept ids apart from the first exception's ties."""
    from idtrack.results import ConversionTable

    kept = _kept_id_result()
    builder = kept_id_content_moved()
    builder.track()
    api = API(builder.graph)
    provenance = api.convert_many(["A.1"]).provenance
    monkeypatch.setattr(
        "idtrack.harmonize.core._read_dataset", lambda *args, **kwargs: ConversionTable((kept,), provenance)
    )
    paths = {"d": _write(tmp_path / "data", "d", ["A.1"])}
    h = HarmonizeFeatures("k", paths, str(tmp_path / "p"), str(tmp_path / "r"), 9, to_database=GENE, api=api,
                          verbosity=0)  # fmt: skip
    rows = {(r.section, r.value): r.features for r in h.report().itertuples() if r.dataset == "d"}
    assert rows[("first_exception", "id_kept_content_moved")] == 1 and ("tie", "first_exception") not in rows
    assert h.provenance()["datasets"]["d"]["ids_kept_content_moved"] == 1
