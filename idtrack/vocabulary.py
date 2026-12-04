"""A dataset's features carried onto a model's fixed vocabulary, with a written rule for ties, and the vocabulary's card.

:py:func:`map_to_vocabulary` reads the vocabulary's tokens as a gene list (dated from its own tokens unless a release
is given) and carries them to the vocabulary's release: the last release of its range
(``range`` of :py:class:`idtrack.results.ListDate`; the graph's snapshot release where the tokens date to no range),
where each token is its own gene. The dataset's features are read by the package's default reading of a list
(:py:func:`idtrack.report.read_list`) and carried to the same release. A feature **feeds** the tokens whose genes its
answer names; IDTrack never chooses among them:

- one token: the feature feeds it;
- several: where the feature's answer is one gene and one of that gene's tokens is written as the feature is (the same
  string, or the same gene id without its version), that token; otherwise (the answer is a tie, or the vocabulary holds
  two tokens of the gene, neither written so) the **tie policy** decides, and the report counts every such feature:
  ``none`` (the default) feeds none of them, ``split`` divides the feature's counts equally among them, ``each`` feeds
  its counts to every one (:py:data:`idtrack.results.TIE_POLICIES`);
- none: the feature is dropped.

Beside it, **exact matching** feeds a feature to the tokens written as the feature is (the same string, or the same
gene id without its version), and the class of each feature (:py:func:`idtrack.report.vocabulary_class`) says how the
two differ. :py:func:`apply` sums a matrix's columns into the vocabulary's order by the plan, for a dense or a sparse
matrix, with the mask of the tokens that received a measured feature (a zero that was not measured is told from a
zero). :py:func:`vocabulary_card` describes a vocabulary: its digest, its dating, what became of its tokens, and tokens
that reach one gene.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from idtrack import ids, report
from idtrack.errors import ArgumentTypeError, InvalidArgumentError
from idtrack.lists import is_ensembl_id, read_gene_list
from idtrack.output import authority_symbols, row
from idtrack.releases import ReleaseRange
from idtrack.results import (
    CHANGES,
    REPORT_CLASSES,
    TIE_POLICIES,
    ConversionTable,
    GeneList,
    VocabularyCard,
    VocabularyMap,
)

if TYPE_CHECKING:
    import numpy as np

    from idtrack.api import API

#: The columns of a vocabulary map's table after the standard columns, in order: column to content.
VOCABULARY_COLUMNS: dict[str, str] = {
    "position": "The feature's position in the dataset's list (its column in the matrix).",
    "tokens": "The tokens the feature feeds by IDTrack's reading, joined by ``;`` (several: a tie).",
    "token_positions": "Their positions in the vocabulary, joined by ``;``.",  # noqa: S105
    "exact_tokens": "The tokens exact matching feeds it to, joined by ``;``.",
    "weight": "What each of its tokens receives of its counts under the tie policy (``0`` where it feeds none).",
    "counts": "The feature's counts, where its list gives them (empty otherwise).",
    "report_class": "How the feature feeds, a key of ``REPORT_CLASSES['vocab']`` (:py:func:`idtrack.report.vocabulary_class`).",
}

#: Why two or more tokens of a vocabulary reach one gene (:py:attr:`VocabularyCard.two_tokens`): cause to meaning.
TWO_TOKEN_CAUSES: dict[str, str] = {
    "same_id": "One gene id written twice (versions or letter case apart).",
    "lrg_record": "An LRG record's id beside the id of the gene the record describes.",
    "name_and_id": "A name and a gene id of the same gene.",
    "history": "Several gene ids that Ensembl's record or IDTrack's inference carries to one gene.",
    "two_names": "Several names of one gene.",
}

#: How many features the report of a vocabulary map lists among the most counted dropped.
TOP = 5


def _items(value: Any, name: str) -> tuple[list[Any], GeneList | None]:
    """Return a list's items position by position: a sequence as given, a path or a GeneList read as a gene list."""
    if isinstance(value, GeneList):
        return list(value.identifiers), value
    if isinstance(value, str):
        listed = read_gene_list(value)
        return list(listed.identifiers), listed
    if isinstance(value, bytes) or not hasattr(value, "__iter__"):
        raise ArgumentTypeError(
            f"`{name}` must be a sequence of identifiers, a path or a gene list, got {type(value).__name__}.",
            argument=name,
        )
    return list(value), None


def _ties(ties: Any) -> str:
    if ties not in TIE_POLICIES:
        raise InvalidArgumentError(
            f"`ties`={ties!r} is not a tie policy; valid: {list(TIE_POLICIES)}.",
            argument="ties",
            value=str(ties),
            allowed=tuple(TIE_POLICIES),
        )
    return str(ties)


def _target(api: API, tokens: list[Any], vocabulary_release: Any) -> tuple[int, Any]:
    """Return the vocabulary's release (the target of the map) and its dating (``None`` unless dated here)."""
    if vocabulary_release == "infer":
        dated = api.date_list(tokens)
        return (dated.range.last if dated.range is not None else int(api.graph.snapshot_release)), dated
    if vocabulary_release is None:
        return int(api.graph.snapshot_release), None
    if isinstance(vocabulary_release, ReleaseRange):
        return vocabulary_release.last, None
    return int(vocabulary_release), None


def _exact_keys(text: Any) -> tuple[str, ...]:
    """The strings exact matching compares: the identifier, and an Ensembl id without its version."""
    if not isinstance(text, str) or not text.strip():
        return ()
    text = text.strip()
    plain = ids.stable_id_of(text)
    return (text,) if plain == text else (text, plain)


def map_to_vocabulary(
    api: API,
    features: Any,
    vocabulary: Any,
    *,
    from_release: int | ReleaseRange | str | None = "infer",
    vocabulary_release: int | ReleaseRange | str | None = "infer",
    ties: str = "none",
) -> VocabularyMap:
    """Map a dataset's features onto a vocabulary's tokens. See :py:meth:`idtrack.API.map_to_vocabulary`.

    Args:
        api: The API with the graph.
        features: The dataset's features: a sequence, taken position by position (``adata.var_names``), or a path or a
            :py:class:`idtrack.results.GeneList`, read as a gene list (whose counts, where it has them, fill the
            column ``counts`` and the report's counts).
        vocabulary: The vocabulary's tokens, in order: a sequence, a path or a gene list.
        from_release: Where the features are read: ``"infer"`` (dated from them), a release, a range or ``None``
            (each feature where the graph holds it).
        vocabulary_release: Where the tokens are read: ``"infer"`` (dated from them; the vocabulary's release is the
            last of their range), a release or a range (the vocabulary's release: it, or the range's last), or ``None``
            (the vocabulary's release is the graph's snapshot release).
        ties: The tie policy, a key of :py:data:`idtrack.results.TIE_POLICIES`: ``"none"`` (default), ``"split"`` or
            ``"each"``.

    Returns:
        VocabularyMap: The map: ``index``, ``plan``, ``measured``, ``table`` (the standard columns and
        :py:data:`VOCABULARY_COLUMNS` per feature), ``ties`` and the provenance (its options name the releases read
        and the datings of the features and of the tokens).

    Raises:
        idtrack.errors.InvalidArgumentError: For a tie policy that is not one of
            :py:data:`idtrack.results.TIE_POLICIES`, or a vocabulary or a list of features without an item.
        idtrack.errors.ArgumentTypeError: For features or a vocabulary that are neither a sequence, a path nor a gene
            list, or a *vocabulary_release* of another type.
        idtrack.errors.InputError: For a path :py:func:`idtrack.lists.read_gene_list` cannot read, or a release or
            range the graph does not cover.
    """
    import numpy as np
    import pandas as pd

    ties = _ties(ties)
    feature_items, feature_list = _items(features, "features")
    token_items, _ = _items(vocabulary, "vocabulary")
    if not token_items:
        raise InvalidArgumentError("`vocabulary` holds no token.", argument="vocabulary")
    if not feature_items:
        raise InvalidArgumentError("`features` holds no feature.", argument="features")
    target, _ = _target(api, token_items, api._from_release(vocabulary_release))
    token_table = report.read_list(api, token_items, vocabulary_release, target, None)
    feature_table = report.read_list(api, feature_items, from_release, target, None)
    counts = feature_list.counts if feature_list is not None else None
    # the tokens of each gene, by IDTrack's reading of the tokens
    by_gene: dict[str, list[int]] = {}
    for j, result in enumerate(token_table):
        if report.answered(result):
            for gene in result.genes:
                by_gene.setdefault(gene, []).append(j)
    exact_index: dict[str, list[int]] = {}
    for j, token in enumerate(token_items):
        for key in _exact_keys(token):
            exact_index.setdefault(key, []).append(j)
    reached: list[list[int]] = []
    exact: list[list[int]] = []
    for item, result in zip(feature_items, feature_table):
        tokens = sorted({j for gene in result.genes for j in by_gene.get(gene, ())}) if report.answered(result) else []
        written = sorted({j for key in _exact_keys(item) for j in exact_index.get(key, ())})
        same = [j for j in tokens if j in written]
        if len(tokens) > 1 and len(same) == 1 and len(result.genes) == 1:
            tokens = same  # several tokens of the feature's one gene: the one written as the feature is
        reached.append(tokens)
        exact.append(written)
    exact_fed: dict[int, list[int]] = {}
    for i, found in enumerate(exact):
        for j in found:
            exact_fed.setdefault(j, []).append(i)
    index = np.full(len(feature_items), -1, dtype=np.int64)
    plan_rows = []
    weights = []
    classes = []
    for i, tokens in enumerate(reached):
        elsewhere = len(tokens) == 1 and any(k != i for k in exact_fed.get(tokens[0], ()))
        classes.append(report.vocabulary_class(tokens, exact[i], elsewhere, feature_table[i].status))
        if len(tokens) == 1:
            index[i] = tokens[0]
            share = 1.0
        elif tokens and ties != "none":
            share = 1.0 / len(tokens) if ties == "split" else 1.0
        else:
            share = 0.0
        weights.append(share if tokens else 0.0)
        if share:
            for j in tokens:
                plan_rows.append(
                    {
                        "token_position": j,
                        "token": str(token_items[j]),
                        "feature_position": i,
                        "feature": str(feature_items[i]),
                        "weight": share,
                    }
                )
    plan = pd.DataFrame(plan_rows, columns=["token_position", "token", "feature_position", "feature", "weight"])
    plan = plan.sort_values(["token_position", "feature_position"], kind="stable").reset_index(drop=True)
    measured = np.zeros(len(token_items), dtype=bool)
    measured[plan["token_position"].to_numpy(dtype=np.int64)] = True
    symbols = authority_symbols(api, feature_table)
    rows = []
    for i, result in enumerate(feature_table):
        rows.append(
            {
                **row(result, symbols),
                "position": i,
                "tokens": report.joined(str(token_items[j]) for j in reached[i]),
                "token_positions": report.joined(str(j) for j in reached[i]),
                "exact_tokens": report.joined(str(token_items[j]) for j in exact[i]),
                "weight": weights[i],
                "counts": None if counts is None else counts[i],
                "report_class": classes[i],
            }
        )
    table = pd.DataFrame(rows)
    table["counts"] = pd.to_numeric(table["counts"], errors="coerce")
    report.check_classes("vocab", table["report_class"])
    options = {
        "from_release": _option(from_release),
        "vocabulary_release": _option(vocabulary_release),
        "to_release": target,
        "read_at": _read_at(feature_table),
        "vocabulary_read_at": _read_at(token_table),
        "dating": _dating(feature_table),
        "vocabulary_dating": _dating(token_table),
        "ties": ties,
        "inference": True,
        "features": len(feature_items),
        "tokens": len(token_items),
        "set_apart": 0 if feature_list is None else len(feature_list.set_apart),
    }
    return VocabularyMap(
        index=index, plan=plan, measured=measured, table=table, ties=ties, provenance=api.provenance(options)
    )


def _option(value: Any) -> Any:
    return str(value) if isinstance(value, ReleaseRange) else value


def _read_at(table: ConversionTable) -> str | None:
    options = table.provenance.options if table.provenance is not None else {}
    value = options.get("read_at", options.get("from_release"))
    return None if value in (None, "infer") else str(value)


def _dating(table: ConversionTable) -> str | None:
    options = table.provenance.options if table.provenance is not None else {}
    return options.get("dating")


def summary(vocabulary_map: VocabularyMap) -> dict[str, Any]:
    """Count a vocabulary map: the features per class (and their counts), the tokens measured, the most counted dropped.

    Args:
        vocabulary_map: The map.

    Returns:
        dict[str, Any]: ``classes`` (class to ``{"features"}``, with ``"counts"`` where the features carry counts),
        ``tokens`` (``tokens``, ``measured``, ``not_measured``), ``ties`` (the policy and the features it decided),
        ``dropped_most_counted`` (the most counted dropped features: query and counts), ``provenance``. JSON data.
    """
    table = vocabulary_map.table
    with_counts = bool(table["counts"].notna().any())
    classes = report.counted(table, "report_class", REPORT_CLASSES["vocab"], "counts" if with_counts else None)
    dropped = table[table["report_class"] == "dropped"]
    if with_counts:
        dropped = dropped.sort_values("counts", ascending=False, kind="stable")
    measured = int(vocabulary_map.measured.sum())
    return {
        "classes": classes,
        "tokens": {
            "tokens": len(vocabulary_map.measured),
            "measured": measured,
            "not_measured": len(vocabulary_map.measured) - measured,
        },
        "ties": {"policy": vocabulary_map.ties, "features": classes["tie"]["features"]},
        "dropped_most_counted": [
            {"query": str(q), "counts": (None if c != c else float(c))}
            for q, c in zip(dropped["query"].head(TOP), dropped["counts"].head(TOP))
        ],
        "provenance": vocabulary_map.provenance.to_dict(),
    }


def apply(vocabulary_map: VocabularyMap, data: Any) -> tuple[Any, np.ndarray]:
    """Sum a matrix's feature columns into the vocabulary's order by the map's plan, with the mask of measured tokens.

    Args:
        vocabulary_map: The map.
        data: An AnnData object (its ``X``) or a matrix of cells by features (a NumPy array or a SciPy sparse
            matrix), whose columns are the map's features in order.

    Returns:
        tuple: The matrix of cells by tokens (sparse, CSR, for a sparse input; a NumPy array otherwise), and for each
        token whether it received a measured feature (:py:attr:`idtrack.results.VocabularyMap.measured`). Counts are
        kept as integers where every weight of the plan is 1; under the policy ``split`` the matrix holds floats.

    Raises:
        idtrack.errors.ArgumentTypeError: For *data* that is neither an AnnData object nor a two-dimensional matrix.
        idtrack.errors.InvalidArgumentError: For a matrix whose number of columns is not the map's number of features.
    """
    import numpy as np

    matrix = data.X if hasattr(data, "X") and hasattr(data, "var_names") else data
    shape = getattr(matrix, "shape", None)
    if shape is None or len(shape) != 2:
        raise ArgumentTypeError("`data` must be an AnnData object or a two-dimensional matrix.", argument="data")
    features, tokens = len(vocabulary_map.index), len(vocabulary_map.measured)
    if shape[1] != features:
        raise InvalidArgumentError(
            f"`data` has {shape[1]} columns; the map has {features} features (give the features in the matrix's "
            "column order, as `adata.var_names`).",
            argument="data",
        )
    plan = vocabulary_map.plan
    rows = plan["feature_position"].to_numpy(dtype=np.int64)
    columns = plan["token_position"].to_numpy(dtype=np.int64)
    weights = plan["weight"].to_numpy(dtype=float)
    whole = bool(np.all(weights == 1.0))
    dtype = matrix.dtype if whole else np.result_type(matrix.dtype, np.float64)
    if hasattr(matrix, "tocsr") and hasattr(matrix, "nnz"):  # a SciPy sparse matrix
        from scipy import sparse

        plan_matrix = sparse.csr_matrix((weights.astype(dtype), (rows, columns)), shape=(features, tokens))
        return sparse.csr_matrix(matrix.astype(dtype) @ plan_matrix), vocabulary_map.measured.copy()
    dense = np.asarray(matrix)
    out = np.zeros((dense.shape[0], tokens), dtype=dtype)
    for start in range(0, dense.shape[0], 4096):  # in blocks of cells, so that no copy of the whole matrix is made
        block = dense[start : start + 4096]
        np.add.at(out[start : start + 4096].T, columns, (block[:, rows] * weights.astype(dtype)).T)
    return out, vocabulary_map.measured.copy()


def _cause(tokens: Sequence[str]) -> str:
    """Return why several tokens reach one gene (a key of :py:data:`TWO_TOKEN_CAUSES`), from the tokens' strings."""
    kinds = {is_ensembl_id(token) for token in tokens}
    if kinds == {True}:
        plain = {ids.stable_id_of(token).upper() for token in tokens}
        if len(plain) == 1:
            return "same_id"
        lrg = {bool(ids.LRG_ID.match(token)) for token in tokens}
        return "lrg_record" if lrg == {True, False} else "history"
    return "name_and_id" if len(kinds) == 2 else "two_names"


def vocabulary_card(api: API, vocabulary: Any) -> VocabularyCard:
    """Describe a vocabulary. See :py:meth:`idtrack.API.vocabulary_card`.

    The tokens are dated as a gene list and read at their range (``"infer"``), each carried to the graph's snapshot
    release; a token whose answer is one gene counts towards that gene in ``two_tokens``.

    Args:
        api: The API with the graph.
        vocabulary: The tokens, in order: a sequence, a path or a :py:class:`idtrack.results.GeneList`.

    Returns:
        VocabularyCard: The sha256 of the tokens (one per line, each line ended by a newline, UTF-8), their number,
        their dating, the tokens per change (:py:data:`idtrack.results.CHANGES`, and ``none`` for a token without a
        change), the genes that two or more tokens reach with their tokens, positions and cause
        (:py:data:`TWO_TOKEN_CAUSES`), and the provenance.

    Raises:
        idtrack.errors.InvalidArgumentError: For a vocabulary without a token.
        idtrack.errors.ArgumentTypeError: For a vocabulary that is neither a sequence, a path nor a gene list.
        idtrack.errors.InputError: For a path :py:func:`idtrack.lists.read_gene_list` cannot read.
    """
    import pandas as pd

    tokens, listed = _items(vocabulary, "vocabulary")
    if not tokens:
        raise InvalidArgumentError("`vocabulary` holds no token.", argument="vocabulary")
    text = "".join(f"{token}\n" for token in (str(t) for t in tokens))
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    dated = api.date_list(listed if listed is not None else tokens)
    table = report.read_list(api, tokens, "infer", None, None)
    fates = {change: 0 for change in CHANGES}
    fates["none"] = 0
    for result in table:
        fates[result.change or "none"] += 1
    by_gene: dict[str, list[int]] = {}
    for j, result in enumerate(table):
        if result.status in ("converted", "no_target"):
            for gene in result.genes:
                by_gene.setdefault(gene, []).append(j)
    symbols = report.symbols_of(api, by_gene, int(api.graph.snapshot_release))
    rows = []
    for gene, positions in by_gene.items():
        if len(positions) < 2:
            continue
        written = [str(tokens[j]) for j in positions]
        rows.append(
            {
                "gene": gene,
                "symbol": symbols.get(gene, ""),
                "tokens": report.joined(written),
                "positions": report.joined(str(j) for j in positions),
                "cause": _cause(written),
            }
        )
    two_tokens = pd.DataFrame(rows, columns=["gene", "symbol", "tokens", "positions", "cause"])
    options = {"read_at": _read_at(table), "dating": _dating(table), "to_release": int(api.graph.snapshot_release)}
    return VocabularyCard(
        sha256=digest,
        size=len(tokens),
        dated=dated,
        fates=fates,
        two_tokens=two_tokens,
        provenance=api.provenance(options),
    )


def card_data(card: VocabularyCard) -> dict[str, Any]:
    """Return a vocabulary's card as JSON data (what ``idtrack vocab --card`` writes).

    Args:
        card: The card.

    Returns:
        dict[str, Any]: ``sha256``, ``size``, ``dated`` (the dating, :py:class:`idtrack.results.ListDate` as data),
        ``fates``, ``two_tokens`` (one object per gene), ``provenance``.
    """
    return {
        "sha256": card.sha256,
        "size": card.size,
        "dated": card.dated.to_dict(),
        "fates": dict(card.fates),
        "two_tokens": card.two_tokens.to_dict(orient="records"),
        "provenance": card.provenance.to_dict(),
    }


__all__ = [
    "TOP",
    "TWO_TOKEN_CAUSES",
    "VOCABULARY_COLUMNS",
    "apply",
    "card_data",
    "map_to_vocabulary",
    "summary",
    "vocabulary_card",
]
