"""The contract of :py:class:`idtrack.API` as the backend of a service: typed results, validation, no hidden state."""

import json
import logging
import re
import subprocess  # noqa: S404
import sys

import pytest

from idtrack import errors
from idtrack.errors import InactiveAtReleaseError, SearchBudgetExceededError, UnknownVersionError
from idtrack.releases import ReleaseRange
from idtrack.results import ConversionResult
from tests._results import first_note, release_given, release_inferred, release_read, shared_identifier_links
from tests.unit._fake_engine import fake_api

ANSWERS = {
    # a symbol whose candidate genes mix a gene with an HGNC symbol and one without
    "MIXED": {"ENSG00000000001.2": {"HGNC Symbol": ["SYM1"]}, "ENSG00000000002.1": {}},
    # a gene split into two, both scored equally
    "ENSG00000000009.1": {"ENSG00000000009.2": {"HGNC Symbol": ["NINE"]}, "ENSG10.1": {"HGNC Symbol": ["TEN"]}},
    "QSER1": {"ENSG00000000003.4": {"HGNC Symbol": ["QSER1"]}},
    "ENSG00000000003": {"ENSG00000000003.4": {"HGNC Symbol": ["QSER1"]}},
    "NOGENE": {},
    "ENSG00000000001.2": {"ENSG00000000001.2": {"HGNC Symbol": ["SYM1"]}},
    "ENSG00000000002.1": {"ENSG00000000002.1": {}},
}


def pairs(result: ConversionResult, strategy: str = "best") -> list[tuple[str, str]]:
    """The (gene, target) pairs of a view, in rank order."""
    return [(c.gene, c.target) for c in result.view(strategy)]


@pytest.fixture
def api(tmp_path):
    """An API on the fake engine with ANSWERS."""
    return fake_api(tmp_path, ANSWERS)


def test_candidates_with_mixed_fallbacks_are_the_genuine_targets(api):
    """One candidate without an id in the database does not raise; it is listed apart.

    Fails if a gene without a target raises, or if it is counted among the targets instead of in ``no_target_genes``.
    """
    r = api.convert("MIXED", to_database="HGNC Symbol")
    assert r.targets("all") == ("SYM1",)
    assert pairs(r, "all") == [("ENSG00000000001.2", "SYM1")]
    assert r.final_database == "HGNC Symbol" and r.no_target is False and r.status == "converted"
    assert r.no_target_genes == ("ENSG00000000002.1",)
    only_fallback = api.convert("ENSG00000000002.1", to_database="HGNC Symbol")
    assert only_fallback.no_target is True and only_fallback.final_database == "ensembl_gene"
    assert only_fallback.targets("all") == ("ENSG00000000002.1",) and only_fallback.status == "no_target"


def test_tied_best_targets_are_flagged_and_keep_the_order_of_the_engine(tmp_path):
    """Several tied targets are an explicit tuple in the engine's order, never a set's.

    Fails if a tie is not flagged, or if the targets come in an order other than the engine's ranking.
    """
    a = fake_api(tmp_path, ANSWERS).convert("ENSG00000000009.1", to_database="HGNC Symbol")
    assert a.tie is True and a.status == "tie" and a.targets() == ("NINE", "TEN")
    assert pairs(a) == [("ENSG00000000009.2", "NINE"), ("ENSG10.1", "TEN")]
    assert [t for _, t in pairs(a)] == list(a.targets())
    # the engine's ranking (best first) is the order of the result, whatever the ids are
    ranking = {
        "ENSG00000000009.1": {"ENSG10.1": {"HGNC Symbol": ["TEN"]}, "ENSG00000000009.2": {"HGNC Symbol": ["NINE"]}}
    }
    ranked = fake_api(tmp_path, ranking).convert("ENSG00000000009.1", to_database="HGNC Symbol")
    assert pairs(ranked, "all") == [("ENSG10.1", "TEN"), ("ENSG00000000009.2", "NINE")] and ranked.targets("all") == (
        "TEN",
        "NINE",
    )
    # several targets are not a tie by themselves: a tie is a property of the best view of the one search
    assert len(ranked.targets("all")) > 1 and ranked.tie is (len(ranked.view("best")) > 1)
    one = fake_api(tmp_path, ANSWERS).convert("QSER1")
    assert len(one.targets()) == 1 and one.tie is False and one.status == "converted"


def test_result_says_how_the_identifier_was_read(api):
    """The match, the node, the starting release and the databases of the query are part of the result."""
    exact = api.convert("QSER1", to_database="HGNC Symbol")
    assert (exact.graph_id, exact.match) == ("QSER1", "exact")
    assert release_read(exact) == 101 and release_inferred(exact) is True and exact.from_databases == ()
    by_case = api.convert("qser1", from_release=100, from_database="HGNC Symbol")
    assert (by_case.graph_id, by_case.match) == ("QSER1", "case")
    assert release_read(by_case) == 100 and release_inferred(by_case) is False
    assert by_case.from_databases == ("HGNC Symbol",)
    unknown = api.convert("zzz")
    assert (unknown.graph_id, unknown.match, release_read(unknown)) == (None, None, None)
    assert unknown.status == "not_found" and first_note(unknown) == "not_in_graph" and release_inferred(unknown) is True
    assert unknown.notes[0].text and exact.notes == ()
    # an id without version that has no node of its own is read as its version
    assert api.convert("ENSG00000000001").status != "not_found"


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"to_release": 999}, errors.UnknownReleaseError),
        ({"to_release": 10}, errors.UnknownReleaseError),
        pytest.param({"to_release": "101"}, errors.ArgumentTypeError, marks=pytest.mark.wrong_argument_type),
        pytest.param({"to_release": 101.5}, errors.ArgumentTypeError, marks=pytest.mark.wrong_argument_type),
        ({"to_release": True}, errors.ArgumentTypeError),
        ({"from_release": 999}, errors.UnknownReleaseError),
        ({"to_database": "nope"}, errors.UnknownDatabaseError),
        pytest.param({"explain": "no"}, errors.ArgumentTypeError, marks=pytest.mark.wrong_argument_type),
        ({"budget_states": 0}, errors.InvalidArgumentError),
    ],
)
def test_invalid_arguments_raise_before_any_search(api, kwargs, error):
    """Arguments are checked at the boundary, for found and unknown ids alike.

    Fails if a wrong argument reaches the engine, or is checked only for identifiers the graph holds.
    """
    for identifier in ("QSER1", "zzz_unknown"):
        with pytest.raises(error) as info:
            api.convert(identifier, **kwargs)
        assert isinstance(info.value, errors.InputError)
        if "release" in next(iter(kwargs)) and error is errors.UnknownReleaseError:
            assert "100 to 101" in str(info.value)
            assert info.value.allowed == (100, 101)
    assert api.engine.calls == []


def test_per_call_budget_reaches_the_engine(api):
    """A call's budget is the call's own; the API's settings are unchanged.

    Fails if a budget given to one call is not passed to the engine, or if it changes the budget of later calls.
    """
    api.convert("QSER1", budget_states=7, budget_seconds=2.5)
    used = api.engine.calls[-1]["search"]
    assert (used.budget_states, used.budget_seconds) == (7, 2.5)
    assert api.search.budget_states == 10_000_000
    api.convert("QSER1")
    assert api.engine.calls[-1]["search"] is api.search


@pytest.mark.wrong_argument_type
def test_identifier_that_is_not_a_string_is_an_error_naming_the_argument(api):
    """A non-string identifier is an error that names the argument; fails if it reaches the engine."""
    with pytest.raises(errors.ArgumentTypeError, match="`identifier` must be a string"):
        api.convert(None)
    assert api.engine.calls == []


def test_identifier_input_is_checked_and_stripped(api):
    """White space is ignored, an empty string is a missing value naming the argument.

    Fails if surrounding white space changes the answer, or if a blank identifier is searched for.
    """
    assert api.convert(" QSER1 ").targets() == ("ENSG00000000003.4",)
    assert api.convert(" QSER1 ").query_id == " QSER1 "
    with pytest.raises(errors.MissingValueError, match="empty"):
        api.convert("  ")
    assert api.convert("QSER1", to_database="hgnc symbol").targets() == ("QSER1",)


def test_releases_are_those_of_the_graph(tmp_path):
    """The releases come from the graph, not from the network state at start; fails if they are asked of Ensembl."""
    api = fake_api(tmp_path, ANSWERS, releases=[56, 57, 58, 90, 101])
    assert api.releases() == [56, 57, 58, 90, 101]
    assert api.convert("QSER1", to_release=56).to_release == 56


def test_batch_validates_first_converts_each_id_once_and_keeps_per_item_errors(tmp_path):
    """A bad item fails before any work; an error of one identifier does not lose the batch.

    Fails if a batch with an item of the wrong type starts converting, if a missing value stops the batch, or if an
    identifier repeated in a batch is converted more than once.
    """
    inactive = InactiveAtReleaseError("ENSG00000000003", 100, [[101, 101]])
    api = fake_api(tmp_path, ANSWERS, errors={("ENSG00000000003", 100): inactive})
    with pytest.raises(errors.ArgumentTypeError, match=r"positions \[1\]"):
        api.convert_many(["QSER1", 7, "NOGENE"])
    with pytest.raises(errors.ArgumentTypeError, match="sequence of strings"):
        api.convert_many("QSER1")
    assert api.engine.calls == []
    # an empty string or a missing value is that item's error, as a single call would raise it; the batch goes on
    refused = api.convert_many(["", "nan", None, "NOGENE"])
    assert [r.error.type for r in refused[:3]] == ["MissingValueError"] * 3
    assert all(r.status == "error" and r.error.input_error for r in refused[:3]) and refused[3].error is None
    api.engine.calls.clear()
    out = api.convert_many(["QSER1", "ENSG00000000003", "QSER1", "zzz"], from_release=100)
    assert [r.query_id for r in out] == ["QSER1", "ENSG00000000003", "QSER1", "zzz"]
    assert out[0] == out[2]
    assert out[3].status == "not_found"
    # an id that the graph does not hold at the release given is read where the graph holds it, and flagged: the
    # graph's readings decide where (API._read_where), so the engine converts it once, without the release given
    assert [(c["identifier"], c["from_release"]) for c in api.engine.calls] == [
        ("QSER1", 100),
        ("ENSG00000000003", None),
    ]
    assert out[1].error is None and out[1].targets() == ("ENSG00000000003.4",)
    assert out[1].read_at_fallback is True and release_given(out[1]) == 100
    assert release_read(out[1]) == 101 and release_inferred(out[1]) is True
    assert out[0].read_at_fallback is False and release_read(out[0]) == 100
    single = api.convert("ENSG00000000003", from_release=100)
    assert single == out[1]


def test_batch_accepts_any_sequence_of_strings(api):
    """A NumPy array or a pandas Index of strings is a batch; a string is not.

    Fails if a batch must be a list, or if a string is read as a sequence of one-letter identifiers.
    """
    import numpy as np
    import pandas as pd

    expected = [r.targets() for r in api.convert_many(["QSER1", "ENSG00000000003"])]
    assert [r.targets() for r in api.convert_many(np.array(["QSER1", "ENSG00000000003"]))] == expected
    assert [r.targets() for r in api.convert_many(pd.Index(["QSER1", "ENSG00000000003"]))] == expected


def test_every_error_of_one_identifier_is_kept_per_item(tmp_path):
    """A search over its budget, and any other error of one identifier, are that item's answer.

    Fails if an error of one identifier raises out of the batch or loses the answers of the other identifiers.
    """
    over = SearchBudgetExceededError("QSER1", 10, 0.5, 10, 30.0)
    out = fake_api(tmp_path, ANSWERS, errors={"QSER1": over}).convert_many(["QSER1", "ENSG00000000003"])
    assert out[0].error.type == "SearchBudgetExceededError" and "budget: 10 states" in out[0].error.message
    assert out[0].error.input_error is False and out[0].status == "error" and first_note(out[0]) == "error"
    assert out[0].graph_id == "QSER1" and out[1].error is None and out[1].targets() == ("ENSG00000000003.4",)
    for other, is_input in ((errors.UnknownIdentifierError("not a database"), True), (RuntimeError("broken"), False)):
        item = fake_api(tmp_path, ANSWERS, errors={"QSER1": other}).convert_many(["QSER1"])[0]
        assert item.error.type == type(other).__name__ and item.error.input_error is is_input
    with pytest.raises(SearchBudgetExceededError):
        fake_api(tmp_path, ANSWERS, errors={"QSER1": over}).convert("QSER1")


def test_unknown_version_is_answered_with_nothing_and_the_versions_that_exist(api):
    """An id with a version the graph does not hold is not converted; the result names the versions that exist."""
    result = api.convert("ENSG00000000001.7")
    assert result.candidates == () and result.status == "unknown_version" and first_note(result) == "unknown_version"
    assert result.known_versions == ("ENSG00000000001.2",) and result.graph_id is None and result.error is None
    assert api.engine.calls == []
    assert api.convert("ENSG00000000001.2").known_versions == ()
    assert api.convert("zzz.7").known_versions == ()
    assert issubclass(UnknownVersionError, ValueError)


def test_results_are_strict_json_and_read_back_equal(api):
    """Every result survives a strict JSON round trip unchanged, with and without explain.

    Fails if a result holds a value JSON cannot carry (a NaN, a set, a tuple read back as a list) or loses a field.
    """
    for identifier in ("MIXED", "ENSG00000000009.1", "QSER1", "NOGENE", "zzz"):
        for explain in (False, True):
            r = api.convert(identifier, to_database="HGNC Symbol", explain=explain)
            data = json.loads(json.dumps(r.to_dict(), allow_nan=False))
            assert ConversionResult.from_dict(data) == r
            assert type(data["no_target"]) is bool
    r = api.convert("MIXED", to_database="HGNC Symbol", explain=True)
    first = r.candidates[0]
    assert (first.gene, first.target, first.entry_gene, shared_identifier_links(r, first)[0], first.best) == (
        "ENSG00000000001.2",
        "SYM1",
        "ENSG00000000001.2",
        0,
        True,
    )
    steps = [r.path.steps[i] for i in first.path + first.final_path]
    assert [(s.kind, s.source, s.target, s.release) for s in steps] == [
        ("entry", "MIXED", "ENSG00000000001.2", 101),
        ("final", "ENSG00000000001.2", "SYM1", 101),
    ]
    assert api.convert("MIXED").path is None


def test_configure_logger_leaves_the_root_logger_alone(api):
    """Only the package logger is configured, idempotently, with a changeable level.

    Fails if configuring touches the root logger, or if a second call adds a second handler.
    """
    root = logging.getLogger()
    before = (root.level, list(root.handlers))
    package = logging.getLogger("idtrack")
    old = (package.level, list(package.handlers))
    try:
        api.configure_logger(logging.ERROR)
        api.configure_logger("DEBUG")
        assert (root.level, list(root.handlers)) == before
        assert package.level == logging.DEBUG
        assert len(package.handlers) == len(old[1]) + 1
        assert logging.getLogger("idtrack.api").getEffectiveLevel() == logging.DEBUG
    finally:
        package.setLevel(old[0])
        package.handlers[:] = old[1]


def test_dating_names_every_tied_release_and_says_when_nothing_is_found(api):
    """No IndexError; tied releases are all in the range; a string is not a list.

    Fails if an empty list or a list found nowhere raises instead of saying that it cannot tell, or if one release of
    two that the list fits alike is chosen.
    """
    for nothing, count in (([], 0), (["zzz"], 1)):
        dated = api.date_list(nothing)
        assert (dated.range, dated.datable, dated.found, dated.distinct) == (None, False, 0, count)
        assert dated.sentence.startswith(f"cannot tell when it was written: none of its {count} identifiers is read")
    assert api.date_list(["zzz"]).by_kind["symbols"].not_found == 1
    with pytest.raises(errors.ArgumentTypeError, match="sequence of strings"):
        api.date_list("QSER1")
    both = api.date_list(["QSER1", "ENSG00000000003"])
    assert both.range == ReleaseRange(100, 101) and both.rests_on == "gene ids and symbols"
    assert api.date_list(["QSER1"]).by_kind["symbols"].counts == ((100, 1), (101, 1))


def test_list_methods_return_copies(api):
    """Editing a returned value does not change the graph; assemblies are JSON keys.

    Fails if a listing returns the graph's own containers, or keys assemblies by integers.
    """
    by_assembly = api.databases_by_assembly()
    assert by_assembly == {"37": ["Old DB"], "38": ["HGNC Symbol"]}
    by_assembly["38"].remove("HGNC Symbol")
    api.external_databases().clear()
    api.releases().clear()
    api.database_forms().clear()
    assert api.graph.available_external_databases_assembly[38] == {"HGNC Symbol"}
    assert api.convert("QSER1", to_database="HGNC Symbol").targets() == ("QSER1",)
    assert api.releases() == [100, 101]
    assert api.final_databases() == ["HGNC Symbol", "base_ensembl_gene", "ensembl_gene"]


def test_a_batch_is_a_table_of_results_with_its_provenance(api):
    """``convert_many`` returns a sequence of results, counted by the vocabulary of every output."""
    results = api.convert_many(["ENSG00000000003", "qser1", "MIXED", "zzz"], to_database="HGNC Symbol")
    assert len(results) == 4 and [r.query_id for r in results] == ["ENSG00000000003", "qser1", "MIXED", "zzz"]
    assert results[0] is results.results[0] and list(results[1:3]) == list(results.results[1:3])
    assert results[1:3].provenance == results.provenance and results[-1] in results
    summary = results.summary()
    assert summary["results"] == 4 and summary["status"]["not_found"] == 1 and sum(summary["status"].values()) == 4
    assert summary["route"]["none"] == 4
    # the three answers are their own genes (unchanged); the string not found has no change
    assert summary["change"]["unchanged"] == 3 and summary["change"]["none"] == 1
    assert summary["notes"] == {"not_in_graph": 1, "match_case": 1}
    provenance = results.provenance
    assert provenance.options == {
        "from_release": None,
        "to_release": 101,
        "to_database": "HGNC Symbol",
        "from_database": None,
        "inference": True,
    }
    assert provenance.snapshot_release == 101 and provenance.command is None and provenance.written.endswith("Z")
    assert results == api.convert_many(["ENSG00000000003", "qser1", "MIXED", "zzz"], to_database="HGNC Symbol")
    assert type(results).from_dict(json.loads(json.dumps(results.to_dict(), allow_nan=False))) == results


def test_import_idtrack_and_api_does_not_load_anndata():
    """The conversion core imports without anndata and scipy; fails if importing ``idtrack`` loads either."""
    code = "import sys, idtrack; idtrack.API; print(sorted(m for m in ('anndata', 'scipy') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout  # noqa: S603
    assert out.strip() == "[]"
    pytest.importorskip("anndata")
    code = "import sys, idtrack; idtrack.HarmonizeFeatures; print('anndata' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout  # noqa: S603
    assert out.strip() == "True"


def test_conversions_from_threads_equal_serial_ones(api):
    """Conversions only read the graph; threads give the serial answers.

    Fails if a conversion writes state that another conversion running at the same time reads.
    """
    from concurrent.futures import ThreadPoolExecutor

    identifiers = ["MIXED", "ENSG00000000009.1", "QSER1", "ENSG00000000003", "NOGENE", "zzz"] * 20
    serial = [api.convert(i) for i in identifiers]
    with ThreadPoolExecutor(4) as pool:
        threaded = list(pool.map(api.convert, identifiers))
    assert threaded == serial


def test_a_renamed_database_is_an_error_that_names_its_new_name(api):
    """A name Ensembl gave a database's labels and the graph does not is an error naming the graph's name.

    The names come from the graph (its record's ``renamed_databases``, read from Ensembl's tables when it was built),
    not from a list in the package.
    """
    api.engine.graph.renamed_databases = {"NCBI gene": "NCBI gene (formerly Entrezgene)"}
    with pytest.raises(errors.UnknownDatabaseError, match=re.escape("It is named 'NCBI gene (formerly Entrezgene)'")):
        api.convert("QSER1", to_database="NCBI gene")
    with pytest.raises(errors.UnknownDatabaseError, match=re.escape("It is named 'NCBI gene (formerly Entrezgene)'")):
        api.convert("QSER1", from_database="NCBI gene")
    with pytest.raises(errors.UnknownDatabaseError) as error:
        api.convert("QSER1", to_database="nope")
    assert "It is named" not in str(error.value)


def test_from_database_is_validated_and_passed_to_the_engine(api):
    """The database a query is meant as reaches the engine; an unknown one is an error before any search."""
    with pytest.raises(errors.UnknownDatabaseError, match="`from_database`='nope'"):
        api.convert("QSER1", from_database="nope")
    assert api.engine.calls == []
    api.convert("QSER1", from_database="hgnc symbol")
    assert api.engine.calls[-1]["from_database"] == "HGNC Symbol"
    api.convert("QSER1")
    assert api.engine.calls[-1]["from_database"] is None
