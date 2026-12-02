"""A dataset's features carried onto a vocabulary (:py:mod:`idtrack.vocabulary`): the map, the plan, the ties, the card.

The graph written by hand of :py:mod:`tests._report_graph` holds every class at a known place: the features are read
at 3, the tokens at 8, and the map's target is the vocabulary's release. The command runs on the graph of pig. Each
test says the plausible wrong version it fails under.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import idtrack
import idtrack.__main__ as idtrack_main
from idtrack import API, ids, report, vocabulary
from idtrack.errors import ArgumentTypeError, InvalidArgumentError
from idtrack.results import REPORT_CLASSES, STANDARD_COLUMNS, GeneList
from tests._real_tables import SNAPSHOT, tables_path
from tests._report_graph import e, report_graph, v

#: The tokens, read at 8.
TOKENS = [e(1), e(3), e(6), e(9), e(10), e(4), "SWAP", e(13)]
#: The features, read at 3: their classes in order.
FEATURES = {
    e(1): "fed",
    e(6): "fed",
    e(7): "fed_after_history",
    e(2): "zero_filled",
    e(11): "dropped",
    e(12): "dropped",
    "SWAP": "another_token",
    e(8): "tie",
}


@pytest.fixture(scope="module")
def api() -> API:
    """The API over the reports' graph."""
    return API(report_graph())


def mapped(api: API, ties: str = "none"):
    """The features mapped onto the tokens under a tie policy."""
    return api.map_to_vocabulary(list(FEATURES), TOKENS, from_release=3, vocabulary_release=8, ties=ties)


def test_every_class_stands_where_its_rule_puts_it(api):
    """Each feature's class by the rule: its tokens by IDTrack's reading against the tokens exact matching gives it.

    Fails if a feature merged into a gene whose token another feature fills by name is called fed, a token that exact
    matching leaves empty is not reported, or a name that moved to another gene is fed to that gene's token.
    """
    vmap = mapped(api)
    assert dict(zip(vmap.table["query"], vmap.table["report_class"])) == FEATURES
    assert list(vmap.table.columns) == list(STANDARD_COLUMNS) + list(vocabulary.VOCABULARY_COLUMNS)
    assert vmap.provenance.options["to_release"] == 8 and vmap.provenance.options["ties"] == "none"


def test_the_index_the_plan_and_the_mask_under_the_default_policy(api):
    """``none``: a tie feeds no token; the index is ``-1`` there; the mask marks the tokens that receive a feature.

    Fails if IDTrack chooses a token of a tie, or a token is marked measured that no feature feeds.
    """
    vmap = mapped(api)
    assert list(vmap.index) == [0, 2, 2, 1, -1, -1, 5, -1]
    assert list(zip(vmap.plan["token"], vmap.plan["feature"], vmap.plan["weight"])) == [
        (e(1), e(1), 1.0),
        (e(3), e(2), 1.0),
        (e(6), e(6), 1.0),
        (e(6), e(7), 1.0),
        (e(4), "SWAP", 1.0),
    ]
    assert list(vmap.measured) == [True, True, True, False, False, True, False, False]
    tie = vmap.table[vmap.table["query"] == e(8)].iloc[0]
    assert (tie["tokens"], tie["weight"], tie["status"]) == (f"{e(9)};{e(10)}", 0.0, "tie")


@pytest.mark.parametrize(("ties", "weight"), [("split", 0.5), ("each", 1.0)])
def test_split_and_each_feed_every_token_of_a_tie(api, ties, weight):
    """``split`` divides a tie's counts equally, ``each`` gives them to every token; the policy is in the provenance."""
    vmap = mapped(api, ties)
    rows = vmap.plan[vmap.plan["feature"] == e(8)]
    assert list(zip(rows["token"], rows["weight"])) == [(e(9), weight), (e(10), weight)]
    assert vmap.measured[3] and vmap.measured[4] and vmap.ties == ties
    assert vmap.index[7] == -1 and vmap.provenance.options["ties"] == ties
    assert vocabulary.summary(vmap)["ties"] == {"policy": ties, "features": 1}


@pytest.mark.parametrize("ties", ["none", "split", "each"])
def test_apply_sums_a_dense_and_a_sparse_matrix_alike_by_the_plan(api, ties):
    """The matrix in the vocabulary's order is the plan applied to the columns, for dense and sparse matrices alike.

    Fails if a column is summed into the wrong token, a weight is ignored, or the sparse and dense results differ.
    """
    sparse = pytest.importorskip("scipy.sparse")
    vmap = mapped(api, ties)
    counts = np.arange(1, 1 + 2 * len(FEATURES), dtype=np.int64).reshape(2, len(FEATURES))
    dense, measured = vocabulary.apply(vmap, counts)
    expected = np.zeros((2, len(TOKENS)))
    for token, feature, weight in zip(vmap.plan["token_position"], vmap.plan["feature_position"], vmap.plan["weight"]):
        expected[:, token] += counts[:, feature] * weight
    assert np.array_equal(dense, expected) and list(measured) == list(vmap.measured)
    assert dense.dtype == (np.float64 if ties == "split" else np.int64)
    as_sparse, _ = vocabulary.apply(vmap, sparse.csr_matrix(counts))
    assert sparse.issparse(as_sparse) and np.array_equal(as_sparse.toarray(), dense)
    assert dense[:, 2].tolist() == [counts[0, 1] + counts[0, 2], counts[1, 1] + counts[1, 2]]


def test_apply_reads_an_anndata_object_and_refuses_another_shape(api):
    """An AnnData object is read by its ``X``; a matrix of another number of columns is refused."""
    anndata = pytest.importorskip("anndata")
    vmap = mapped(api)
    counts = np.ones((3, len(FEATURES)), dtype=np.float32)
    out, _ = vocabulary.apply(vmap, anndata.AnnData(counts))
    assert out.shape == (3, len(TOKENS)) and out.dtype == np.float32
    with pytest.raises(InvalidArgumentError, match="columns"):
        vocabulary.apply(vmap, np.ones((3, 2)))
    with pytest.raises(ArgumentTypeError, match="two-dimensional"):
        vocabulary.apply(vmap, np.ones(3))


def test_the_written_token_of_a_gene_with_two_tokens_is_fed(api):
    """A feature whose one gene has two tokens feeds the one written as it is; written as neither, the policy decides.

    Fails if a gene id beside its symbol in a vocabulary makes every feature of that gene a tie.
    """
    vmap = api.map_to_vocabulary(
        [e(1), "KEEP", e(7)], [e(1), "KEEP", e(6), "MRG"], from_release=3, vocabulary_release=8
    )
    assert list(vmap.table["report_class"]) == ["fed", "fed", "tie"]
    assert list(vmap.index) == [0, 1, -1]


def test_the_vocabulary_is_dated_and_its_release_is_the_last_of_its_range(api):
    """Without a release, the tokens are dated; the target is the last release of their range.

    Fails if the vocabulary is read at the graph's snapshot release whatever its date.
    """
    vmap = api.map_to_vocabulary([e(2), e(7)], [e(2), e(7), e(8), e(11), e(16)], from_release=3)
    assert vmap.provenance.options["vocabulary_read_at"] == "1-4" and vmap.provenance.options["to_release"] == 4
    assert list(vmap.table["report_class"]) == ["fed", "fed"]


def test_the_summary_counts_the_classes_the_tokens_and_the_most_counted_dropped(api):
    """Counts by features and, where the features carry counts, by counts; the dropped listed by counts."""
    listed = GeneList(
        identifiers=tuple(FEATURES),
        symbols=None,
        ids=None,
        columns=(),
        source="features with counts",
        kind="matrix_folder",
        counts=tuple(float(i) for i in range(len(FEATURES))),
    )
    vmap = api.map_to_vocabulary(listed, TOKENS, from_release=3, vocabulary_release=8)
    counted = vocabulary.summary(vmap)
    assert list(counted["classes"]) == list(REPORT_CLASSES["vocab"])
    assert counted["classes"]["dropped"] == {"features": 2, "counts": 9.0}
    assert counted["tokens"] == {"tokens": 8, "measured": 4, "not_measured": 4}
    assert counted["dropped_most_counted"] == [{"query": e(12), "counts": 5.0}, {"query": e(11), "counts": 4.0}]
    json.dumps(counted, allow_nan=False)


def test_wrong_arguments_are_refused(api):
    """A tie policy outside the three, an empty vocabulary or list, a value that is no list, are refused."""
    with pytest.raises(InvalidArgumentError, match="ties"):
        api.map_to_vocabulary([e(1)], TOKENS, ties="first")
    with pytest.raises(InvalidArgumentError, match="vocabulary"):
        api.map_to_vocabulary([e(1)], [])
    with pytest.raises(InvalidArgumentError, match="features"):
        api.map_to_vocabulary([], TOKENS)
    with pytest.raises(ArgumentTypeError, match="features"):
        api.map_to_vocabulary(3, TOKENS)


def test_the_card_gives_the_digest_the_dating_the_fates_and_tokens_of_one_gene(api):
    """The sha256 of the tokens one per line; their dating; per change the tokens; genes that two tokens reach, by cause.

    Fails if the digest is not of the tokens as given, or two tokens of one gene go unreported.
    """
    tokens = [e(1), "KEEP", e(6), e(7), e(14), f"{e(14)}.1"]
    card = api.vocabulary_card(tokens)
    assert card.sha256 == hashlib.sha256("".join(f"{t}\n" for t in tokens).encode("utf-8")).hexdigest()
    assert card.size == 6 and card.dated == api.date_list(tokens)
    assert card.fates == {
        "unchanged": 5, "renamed": 0, "reassigned": 0, "replaced": 1, "split": 0, "merged": 0, "retired": 0, "none": 0,
    }  # fmt: skip
    causes = dict(zip(card.two_tokens["gene"], card.two_tokens["cause"]))
    assert causes == {v(1): "name_and_id", v(6): "history", v(14): "same_id"}
    data = vocabulary.card_data(card)
    assert json.loads(json.dumps(data))["two_tokens"][0]["gene"] == v(1)


# --------------------------------------------------------------------------------------------------- the command


PIG = "sus_scrofa"


@pytest.fixture(scope="module")
def pig_graph(real_world) -> str:
    """The file of the graph of pig, built from its cut tables."""
    world = real_world(PIG)
    return idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)


@pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")
def test_the_command_prints_the_counts_and_writes_the_table_and_the_card(pig_graph, tmp_path, capsys):
    """``idtrack vocab`` prints the provenance and the counts per class, and writes the table and the card."""
    api = idtrack.API.load(pig_graph)
    graph = api.graph
    genes = [n for n in graph.nodes if graph.node_type(n) == ids.GENE and ids.split(n)[1] not in ids.SENTINEL_VERSIONS]
    features = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 90)})
    tokens = sorted({ids.split(n)[0] for n in genes if graph.is_active(n, 110)})
    a, b = tmp_path / "features.txt", tmp_path / "tokens.txt"
    a.write_text("".join(f"{g}\n" for g in features))
    b.write_text("".join(f"{g}\n" for g in tokens))
    table, card = tmp_path / "vocab.tsv", tmp_path / "card.json"
    argv = ["vocab", pig_graph, str(a), str(b), "--out", str(table), "--card", str(card), "--ties", "split"]
    assert idtrack_main.main(argv) == 0
    out = capsys.readouterr().out.splitlines()
    assert any(line.startswith("# command idtrack vocab ") for line in out)
    assert "class\tfeatures" in out and any(line.startswith("fed\t") for line in out)
    frame, provenance = report.read_table(str(table))
    assert len(frame) == len(features) and provenance.options["ties"] == "split"
    written = json.loads(card.read_text())
    assert written["size"] == len(tokens) and written["provenance"]["command"].startswith("idtrack vocab ")


def test_the_map_s_methods_are_the_module_s_functions(api):
    """``report`` and ``apply`` of a map are :py:func:`idtrack.vocabulary.summary` and :py:func:`~idtrack.vocabulary.apply`."""
    vmap = mapped(api, "each")
    assert vmap.report()["classes"] == vocabulary.summary(vmap)["classes"]
    counts = np.ones((2, len(FEATURES)), dtype=np.int64)
    assert np.array_equal(vmap.apply(counts)[0], vocabulary.apply(vmap, counts)[0])
