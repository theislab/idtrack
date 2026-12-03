"""The array store of a graph and the pieces of its file format.

A frozen graph keeps its content in :py:class:`_Store`: node names and types, edge arrays, a table of distinct
connections, the genes outside the reference sequence, the name indices, the per-release spellings of external ids, the
versions of accessions per link and the display names of the genes (:py:class:`_LinkMarks`).
"""

from __future__ import annotations

import bisect
import functools
import itertools
import math
import operator
from collections.abc import Collection, Iterable, Iterator, Mapping
from typing import Any

import networkx as nx
import numpy as np

from idtrack import ids
from idtrack.errors import IntegrityError
from idtrack.graph.genes import MITOCHONDRIAL, PLACE_KINDS, SCAFFOLD
from idtrack.graph.types import (
    _INF,
    _KIND_HISTORY,
    _KIND_OTHER,
    _KIND_XREF,
    _NAN,
    AssemblyException,
    Connection,
    HistoryEdge,
    Place,
    ReleaseSet,
    _assembly_label,
    _has_id_and_version,
    _is_release,
    _stable_hash,
)
from idtrack.results import AUTHORITY_RELATIONS

_NAME_SEPARATOR = "\x00"
_ID_DELIMITER = ids.ID_VERSION_DELIMITER
_SCAFFOLD_CODE = PLACE_KINDS.index(SCAFFOLD)
_MITOCHONDRIAL_CODE = PLACE_KINDS.index(MITOCHONDRIAL)
# The separators of a name (:py:data:`idtrack.ids.SEPARATORS`), each read as ``_`` by the step "separator".
_SEPARATORS = ids.SEPARATORS
_FOLD_SEPARATORS = str.maketrans({separator: "_" for separator in _SEPARATORS})


class _Store:
    """The frozen content of a graph: node names and types, and all edges as arrays.

    Nodes are numbered ``0 .. n-1``. Every edge has a source, a target, a key (parallel edges), a kind and a
    reference into the payload of its kind: the release pair and weight of a history edge, the
    :py:class:`Connection` of a cross-reference edge, or an attribute dictionary for anything else (graphs made by
    hand in tests). Edges are stored in the order of their source node; ``in_order`` lists them in the order of
    their target node.
    """

    def __init__(
        self,
        names: list[str],
        node_types: list[Any],
        ntype: np.ndarray,
        e_src: np.ndarray,
        e_dst: np.ndarray,
        e_key: np.ndarray,
        e_kind: np.ndarray,
        e_ref: np.ndarray,
        in_order: np.ndarray,
        h_old: np.ndarray,
        h_new: np.ndarray,
        h_weight: np.ndarray,
        connections: list[Connection],
        other_attributes: list[dict] | None = None,
        node_overrides: dict[int, dict] | None = None,
    ):
        self.names = names
        self.n = len(names)
        self.index: dict[str, int] = dict(zip(names, range(self.n)))
        if len(self.index) != self.n:
            raise IntegrityError("Node names of a graph must be unique.")
        self.node_types = node_types
        self.ntype = np.ascontiguousarray(ntype, dtype=np.int16)
        self.ntype_list: list[int] = self.ntype.tolist()
        self.e_src = np.ascontiguousarray(e_src, dtype=np.int32)
        self.e_dst = np.ascontiguousarray(e_dst, dtype=np.int32)
        self.e_key = np.ascontiguousarray(e_key, dtype=np.int32)
        self.e_kind = np.ascontiguousarray(e_kind, dtype=np.int8)
        self.e_ref = np.ascontiguousarray(e_ref, dtype=np.int32)
        self.in_order = np.ascontiguousarray(in_order, dtype=np.int32)
        self.h_old = np.ascontiguousarray(h_old, dtype=np.int32)
        self.h_new = np.ascontiguousarray(h_new, dtype=np.int32)  # -1 stands for infinity
        self.h_weight = np.ascontiguousarray(h_weight, dtype=np.float64)
        self.connections = connections
        self.other_attributes = other_attributes or []
        self.node_overrides = node_overrides or {}
        self.m = len(self.e_src)

        if self.m and (np.any(np.diff(self.e_src) < 0) or np.any(np.diff(self.e_dst[self.in_order]) < 0)):
            raise IntegrityError("Edges must be ordered by their source node, and `in_order` by their target node.")
        # where each node's edges begin, in 32 bits while the edges fit in them (every graph of Ensembl's organisms)
        pointer = np.int32 if self.m < 2**31 else np.int64
        self.out_ptr = np.zeros(self.n + 1, dtype=pointer)
        np.cumsum(np.bincount(self.e_src, minlength=self.n), out=self.out_ptr[1:])
        self.in_ptr = np.zeros(self.n + 1, dtype=pointer)
        np.cumsum(np.bincount(self.e_dst, minlength=self.n), out=self.in_ptr[1:])

        self.backbone_code = node_types.index(_backbone_type()) if _backbone_type() in node_types else -1
        self.external_code = node_types.index(ids.EXTERNAL) if ids.EXTERNAL in node_types else -1
        self.type_has_version = [_has_id_and_version(t) for t in node_types]

        self._identifiers: np.ndarray | None = None
        self.lower_hash: np.ndarray | None = None
        self.lower_idx: np.ndarray | None = None
        self.separator_hash: np.ndarray | None = None
        self.separator_idx: np.ndarray | None = None
        self.globals: dict[str, Any] = {}
        # {(external node, Ensembl node, database): (spelling at the link's latest release, ((mask, spelling), ...))}
        self.spellings: dict[tuple[int, int, str], tuple[str, tuple[tuple[int, str], ...]]] = {}
        self.non_reference: dict[int, ReleaseSet] = {}
        # The node names in sorted order and the node number at each position (:py:meth:`prefix_nodes`): the names
        # themselves where the nodes are numbered in the order of their names (every built or loaded graph); made at the
        # first lookup by prefix otherwise (a graph made in memory).
        self.names_sorted = all(map(operator.lt, names, itertools.islice(names, 1, None)))
        self.sorted_names: list[str] | None = names if self.names_sorted else None
        self.sorted_numbers: list[int] | None = None
        self.places: _Places = _Places.empty()
        # The places on the reference sequence carried onto later assemblies by Ensembl's mapping of the assemblies: a
        # table of places whose assembly is the later one and whose releases are those of the place carried; and
        # Ensembl's assembly exceptions of every release (:py:class:`AssemblyException`).
        self.carried: _Places = _Places.empty()
        self.exceptions: tuple[AssemblyException, ...] = ()
        # The version each link of an accession attaches at each release (`xref.version`), and the links that are a
        # gene's display name at a release (:py:class:`_LinkMarks`).
        self.versions: _LinkMarks = _LinkMarks.empty()
        self.displays: _LinkMarks = _LinkMarks.empty()
        # The tables of the graph's evidence. The three that the rest of the content gives are ``None`` in a graph made
        # in memory until they are first asked for (``idtrack.graph.derive``); the others are empty there.
        self.gene_groups: _EventGroups | None = None
        self.part_holders: _PartHolders | None = None
        self.gene_facts: _GeneFacts | None = None
        self.part_events: _PartEvents = _PartEvents.empty()
        self.key_labels: _KeyLabels = _KeyLabels.empty()
        self.key_holders: _KeyHolders = _KeyHolders.empty()
        self.meanings: _Meanings = _Meanings.empty()
        self.authority: _AuthorityLinks = _AuthorityLinks.empty(len(AUTHORITY_RELATIONS))
        # The index of the places, made from `places` and `carried` (:py:meth:`place_index`).
        self._place_index: _PlaceIndex | None = None

    # ------------------------------------------------------------------ the tables of the graph's evidence

    @property
    def key_databases(self) -> list[str]:
        """The names of the databases that the records' tables code (one list for the three of them).

        Raises:
            IntegrityError: If the tables of the records, their holders and the meanings code by different lists.
        """
        lists = [t.databases for t in (self.key_labels, self.key_holders, self.meanings) if len(t) or t.databases]
        if any(found != lists[0] for found in lists[1:]):
            raise IntegrityError("The tables of the records of other databases must code their databases by one list.")
        return list(lists[0]) if lists else []

    def place_index(self) -> _PlaceIndex:
        """Return the index of the places and carried places (made once for the tables the store holds)."""
        found = self._place_index
        if found is None or not found.of(self.places, self.carried):
            found = self._place_index = _PlaceIndex(self.places, self.carried)
        return found

    def check_tables(self, words: int | None = None) -> None:
        """Check that the tables of the graph's evidence name nodes of the graph of the types their columns hold.

        Args:
            words: The number of 64-bit words of every release mask of the tables (one per graph: the snapshot release
                ``// 64 + 1``); ``None`` checks no width (a graph made in memory).

        Raises:
            IntegrityError: If a row names a node the graph does not have or a node of another type, or a table's masks
                are of another width.
        """
        if words is not None:
            for what, masks in self._evidence_masks():
                if masks.shape[1] != words:
                    raise IntegrityError(
                        f"The releases of {what} are rows of {masks.shape[1]} words; every table of the graph's "
                        f"evidence has {words}."
                    )
        types = self.node_types

        def code(node_type: str) -> int:
            return types.index(node_type) if node_type in types else -2

        gene, transcript, translation = (
            code(ids.ENSEMBL_TYPE[f]) for f in (ids.BACKBONE_FORM, "transcript", "translation")
        )
        base, external = code(ids.BASE_GENE), code(ids.EXTERNAL)
        ensembl = [gene, transcript, translation]

        def of_type(column: np.ndarray, allowed: list[int], what: str, none: bool = False) -> None:
            chosen = column[column >= 0] if none else column
            if not len(chosen):
                return
            if int(chosen.min()) < 0 or int(chosen.max()) >= self.n:
                raise IntegrityError(f"{what} names a node the graph does not have.")
            if not np.all(np.isin(self.ntype[chosen], allowed)):
                raise IntegrityError(f"{what} names a node of another type than it holds.")

        if self.gene_groups is not None and len(self.gene_groups) != len(self.h_old):
            raise IntegrityError("The fork and merge groups must have one row per row of the history.")
        events = self.part_events
        of_type(events.old, [transcript, translation], "A part event")
        of_type(events.new, [transcript, translation], "A part event")
        if self.part_holders is not None:
            holders = self.part_holders
            of_type(holders.part, [transcript, translation], "A holder of a part")
            of_type(holders.gene, [gene], "A holder of a part")
            of_type(holders.via, [transcript, translation], "A holder of a translation", none=True)
        labels = self.key_labels
        of_type(labels.label, [external], "The label of a record")
        of_type(labels.key, [external], "A record of another database")
        holders_of_keys = self.key_holders
        of_type(holders_of_keys.key, [external], "A record of another database")
        of_type(holders_of_keys.object, ensembl, "The object of a record")
        of_type(holders_of_keys.gene, [gene], "The holder of a record")
        meanings = self.meanings
        of_type(meanings.label, [external], "The label of a meaning")
        of_type(meanings.key, [external], "The record of a meaning", none=True)
        of_type(meanings.gene, [base], "The gene of a meaning", none=True)
        of_type(self.authority.src, [external, base], "An authority's statement")
        of_type(self.authority.dst, [external, base], "An authority's statement", none=True)
        if self.gene_facts is not None:
            of_type(self.gene_facts.gene, [base], "The facts of a gene")
        _ = self.key_databases

    def _evidence_masks(self) -> list[tuple[str, np.ndarray]]:
        """Return the release masks of the tables of the graph's evidence, each with what it is."""
        found = []
        if self.part_holders is not None:
            found.append(("the holders of the parts", self.part_holders.masks))
        found += [
            ("the labels of the records", self.key_labels.masks),
            ("the holders of the records", self.key_holders.masks),
            ("the records that are a gene's own", self.key_holders.own),
            ("the meanings", self.meanings.masks),
        ]
        if self.gene_facts is not None:
            facts = self.gene_facts
            found += [("the facts of the genes", m) for m in (facts.alive, facts.outside, facts.seg_mask)]
        return found

    # ------------------------------------------------------------------ construction

    @classmethod
    def from_parts(
        cls,
        names: list[str],
        node_types: list[str],
        ntype: np.ndarray,
        history: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        xref: tuple[np.ndarray, np.ndarray, np.ndarray],
        connections: list[Connection],
    ) -> _Store:
        """Make a store from the two edge families of a built graph, in a canonical edge order.

        Args:
            names: Node names; the position is the node number.
            node_types: The distinct node types.
            ntype: For every node the position of its type in ``node_types``.
            history: ``(source, target, key, old_release, new_release, weight)`` of the history edges;
                ``new_release`` is ``-1`` for infinity.
            xref: ``(source, target, connection)`` of the cross-reference edges, ``connection`` being a position in
                ``connections``.
            connections: The distinct connections.

        Returns:
            _Store: Edges ordered by source, kind, target and key; incoming edges by target, kind, source and key.
        """
        h_src, h_dst, h_key, h_old, h_new, h_weight = history
        x_src, x_dst, x_conn = xref
        n_h, n_x = len(h_src), len(x_src)
        e_src = np.concatenate([np.asarray(h_src, dtype=np.int64), np.asarray(x_src, dtype=np.int64)])
        e_dst = np.concatenate([np.asarray(h_dst, dtype=np.int64), np.asarray(x_dst, dtype=np.int64)])
        e_key = np.concatenate([np.asarray(h_key, dtype=np.int64), np.zeros(n_x, dtype=np.int64)])
        e_kind = np.concatenate([np.full(n_h, _KIND_HISTORY, dtype=np.int8), np.full(n_x, _KIND_XREF, dtype=np.int8)])
        e_ref = np.concatenate([np.arange(n_h, dtype=np.int64), np.asarray(x_conn, dtype=np.int64)])
        order = np.lexsort((e_key, e_dst, e_kind, e_src))
        e_src, e_dst, e_key, e_kind, e_ref = e_src[order], e_dst[order], e_key[order], e_kind[order], e_ref[order]
        in_order = np.lexsort((e_key, e_src, e_kind, e_dst))
        return cls(
            names, list(node_types), ntype, e_src, e_dst, e_key, e_kind, e_ref, in_order, h_old, h_new, h_weight,
            connections,
        )  # fmt: skip

    @classmethod
    def from_networkx(cls, graph: nx.MultiDiGraph) -> _Store:
        """Make a store from the dictionaries of a networkx graph, keeping its node and adjacency orders."""
        node = graph._node
        names = list(node)
        index = {name: i for i, name in enumerate(names)}
        node_types: list[Any] = []
        type_code: dict[Any, int] = {}
        ntype = np.empty(len(names), dtype=np.int16)
        overrides: dict[int, dict] = {}
        for i, (name, attributes) in enumerate(node.items()):
            if not isinstance(name, str):
                raise IntegrityError(f"Node names of a graph must be strings, got {name!r}.")
            node_type = attributes.get(ids.NODE_TYPE_KEY)
            code = type_code.get(node_type)
            if code is None:
                code = type_code[node_type] = len(node_types)
                node_types.append(node_type)
            ntype[i] = code
            derived = _derived_node_attributes(name, node_type)
            if any(key not in derived or derived[key] != value for key, value in attributes.items()):
                # A node made by hand with attributes of its own: they win over what the name says.
                overrides[i] = {**derived, **attributes}

        e_src: list[int] = []
        e_dst: list[int] = []
        e_key: list[int] = []
        e_kind: list[int] = []
        e_ref: list[int] = []
        h_old: list[int] = []
        h_new: list[int] = []
        h_weight: list[float] = []
        connections: list[Connection] = []
        connection_code: dict[int, int] = {}
        others: list[dict] = []
        edge_number: dict[tuple[int, int, int], int] = {}
        history_keys = {"weight", "old_release", "new_release"}
        for source, neighbours in graph._succ.items():
            si = index[source]
            for target, keyed in neighbours.items():
                ti = index[target]
                for key, attributes in keyed.items():
                    if not _is_release(key):
                        raise IntegrityError(
                            f"Edge keys must be integers, got {key!r} between {source!r} and {target!r}."
                        )
                    edge_number[(si, ti, int(key))] = len(e_src)
                    e_src.append(si)
                    e_dst.append(ti)
                    e_key.append(int(key))
                    connection = None
                    if (
                        ids.CONNECTION_KEY in attributes
                        and key == 0
                        and all(k in (ids.CONNECTION_KEY, "available_releases") for k in attributes)
                    ):
                        connection = _connection_or_none(attributes[ids.CONNECTION_KEY])
                        if connection is not None and "available_releases" in attributes:
                            if attributes["available_releases"] != connection.releases:
                                connection = None
                    if connection is not None:
                        code = connection_code.get(id(connection))
                        if code is None:
                            code = connection_code[id(connection)] = len(connections)
                            connections.append(connection)
                        e_kind.append(_KIND_XREF)
                        e_ref.append(code)
                    elif (
                        attributes.keys() == history_keys
                        and _is_release(attributes["old_release"])
                        and attributes["old_release"] >= 0
                        and (
                            (_is_release(attributes["new_release"]) and attributes["new_release"] >= 0)
                            or attributes["new_release"] == _INF
                        )
                        and isinstance(attributes["weight"], (int, float, np.floating, np.integer))
                    ):
                        e_kind.append(_KIND_HISTORY)
                        e_ref.append(len(h_old))
                        h_old.append(int(attributes["old_release"]))
                        h_new.append(-1 if attributes["new_release"] == _INF else int(attributes["new_release"]))
                        h_weight.append(float(attributes["weight"]))
                    else:
                        e_kind.append(_KIND_OTHER)
                        e_ref.append(len(others))
                        others.append(attributes)
        in_order: list[int] = []
        for target, neighbours in graph._pred.items():
            ti = index[target]
            for source, keyed in neighbours.items():
                si = index[source]
                for key in keyed:
                    in_order.append(edge_number[(si, ti, int(key))])
        return cls(
            names, node_types, ntype,
            np.asarray(e_src, dtype=np.int32), np.asarray(e_dst, dtype=np.int32), np.asarray(e_key, dtype=np.int32),
            np.asarray(e_kind, dtype=np.int8), np.asarray(e_ref, dtype=np.int32), np.asarray(in_order, dtype=np.int32),
            np.asarray(h_old, dtype=np.int32), np.asarray(h_new, dtype=np.int32),
            np.asarray(h_weight, dtype=np.float64), connections, others, overrides,
        )  # fmt: skip

    # ------------------------------------------------------------------ nodes

    def node_type(self, i: int) -> Any:
        return self.node_types[self.ntype_list[i]]

    def node_attributes(self, i: int) -> dict:
        found = self.node_overrides.get(i)
        return found if found is not None else _derived_node_attributes(self.names[i], self.node_type(i))

    # ------------------------------------------------------------------ edges

    def _edges(self, i: int, reverse: bool) -> tuple[list[int], list[int], list[int], list[int]]:
        """Return (other end, key, kind, reference) of the edges leaving (``reverse``: entering) node ``i``."""
        if not reverse:
            a, b = int(self.out_ptr[i]), int(self.out_ptr[i + 1])
            if a == b:
                return [], [], [], []
            return (
                self.e_dst[a:b].tolist(),
                self.e_key[a:b].tolist(),
                self.e_kind[a:b].tolist(),
                self.e_ref[a:b].tolist(),
            )
        a, b = int(self.in_ptr[i]), int(self.in_ptr[i + 1])
        if a == b:
            return [], [], [], []
        edges = self.in_order[a:b]
        return (
            self.e_src[edges].tolist(),
            self.e_key[edges].tolist(),
            self.e_kind[edges].tolist(),
            self.e_ref[edges].tolist(),
        )

    def _edge_attributes(self, kind: int, ref: int) -> dict:
        if kind == _KIND_XREF:
            return self.connections[ref].attr
        if kind == _KIND_HISTORY:
            new_release = int(self.h_new[ref])
            return {
                "weight": float(self.h_weight[ref]),
                "old_release": int(self.h_old[ref]),
                "new_release": new_release if new_release >= 0 else _INF,
            }
        return self.other_attributes[ref]

    def adjacency(self, i: int, reverse: bool) -> dict[str, dict[int, dict]]:
        """Return ``{neighbour: {key: attributes}}`` of node ``i``, as networkx keeps it."""
        result: dict[str, dict[int, dict]] = {}
        names = self.names
        for other, key, kind, ref in zip(*self._edges(i, reverse)):
            result.setdefault(names[other], {})[key] = self._edge_attributes(kind, ref)
        return result

    def history_edges(self, i: int, reverse: bool) -> tuple[HistoryEdge, ...]:
        result = []
        names = self.names
        for other, key, kind, ref in zip(*self._edges(i, reverse)):
            if kind == _KIND_HISTORY:
                new_release = int(self.h_new[ref])
                result.append(
                    HistoryEdge(
                        names[other],
                        int(self.h_old[ref]),
                        new_release if new_release >= 0 else _INF,
                        float(self.h_weight[ref]),
                        key,
                    )
                )
            elif kind == _KIND_OTHER:
                attributes = self.other_attributes[ref]
                if "old_release" in attributes and "new_release" in attributes:
                    result.append(
                        HistoryEdge(
                            names[other],
                            attributes["old_release"],
                            attributes["new_release"],
                            attributes.get("weight", _NAN),
                            key,
                        )
                    )
        return tuple(result)

    def _connection_of(self, kind: int, ref: int) -> Connection | None:
        if kind == _KIND_XREF:
            return self.connections[ref]
        if kind == _KIND_OTHER:
            return _connection_or_none(self.other_attributes[ref].get(ids.CONNECTION_KEY))
        return None

    def xref_edges(self, i: int, reverse: bool) -> tuple[tuple[str, Connection], ...]:
        result = []
        names = self.names
        for other, _key, kind, ref in zip(*self._edges(i, reverse)):
            connection = self._connection_of(kind, ref)
            if connection is not None:
                result.append((names[other], connection))
        return tuple(result)

    # ------------------------------------------------------------------ per-node summaries

    def combine(self, i: int, reverse: bool) -> dict[str, dict[int, int]] | None:
        """Sum the connections of the edges between node ``i`` and nodes of another type.

        Returns:
            ``{database: {assembly: release mask}}``, or ``None`` when the node has no such edge. The generic names
            of Ensembl relations (``ensembl_transcript`` ...) are replaced by the name of the relation on the
            assembly of the edge (``assembly_<key>_ensembl_transcript``).
        """
        own = self.ntype_list[i]
        ntype = self.ntype_list
        result: dict[str, dict[int, int]] | None = None
        for other, key, kind, ref in zip(*self._edges(i, reverse)):
            if ntype[other] == own or key != 0:
                continue
            connection = self._connection_of(kind, ref)
            if connection is None:
                raise KeyError(ids.CONNECTION_KEY)
            if result is None:
                result = {}
            for database, assembly, releases in connection.items:
                form = ids.FORM_OF_ENSEMBL_TYPE.get(database)
                label = database if form is None else _assembly_label(form, assembly)
                per = result.setdefault(label, {})
                per[assembly] = per.get(assembly, 0) | releases.mask
        return result

    # ------------------------------------------------------------------ name indices

    def build_name_indices(self) -> None:
        """Build the two look-up tables of name resolution: by lower-case name, and with ``-``, ``_``, ``.`` folded."""
        lower_hash = np.empty(self.n, dtype=np.uint64)
        separator_hash: list[int] = []
        separator_idx: list[int] = []
        for i, name in enumerate(self.names):
            lower = name.lower()
            lower_hash[i] = _stable_hash(lower)
            if any(separator in lower for separator in _SEPARATORS):
                separator_hash.append(_stable_hash(lower.translate(_FOLD_SEPARATORS)))
                separator_idx.append(i)
        order = np.argsort(lower_hash, kind="stable")
        self.lower_hash = lower_hash[order]
        self.lower_idx = order.astype(np.int32)
        sep_hash = np.asarray(separator_hash, dtype=np.uint64)
        sep_idx = np.asarray(separator_idx, dtype=np.int32)
        order = np.argsort(sep_hash, kind="stable")
        self.separator_hash = sep_hash[order]
        self.separator_idx = sep_idx[order]

    def _candidates(self, hashes: np.ndarray, indices: np.ndarray, key: str, separator: bool) -> list[int]:
        value = np.uint64(_stable_hash(key))
        a = int(hashes.searchsorted(value, "left"))
        found = []
        for b in range(a, len(hashes)):  # the names with this hash lie side by side: nearly always none or one
            if hashes[b] != value:
                break
            i = int(indices[b])
            lower = self.names[i].lower()
            if (lower.translate(_FOLD_SEPARATORS) if separator else lower) == key:
                found.append(i)
        return sorted(found, key=lambda j: self.names[j]) if len(found) > 1 else found

    def respelled(self) -> tuple[frozenset[int], frozenset[str]]:
        """Return the nodes that some link spells otherwise than they are named, and their names in lower case.

        These are the sources of :py:attr:`spellings`; for every other node the name is its one spelling.
        """
        numbers = frozenset(number for number, _target, _database in self.spellings)
        return numbers, frozenset(self.names[number].lower() for number in numbers)

    def link_spelling(self, number: int, target: int, database: str, release: int | None) -> str:
        """Return how the link of a node to a target in a database spells the node at a release.

        ``None``, or a release without the link: its spelling at its latest release.
        """
        found = self.spellings.get((number, target, database))
        if found is None:
            return self.names[number]
        latest, otherwise = found
        if release is not None and release >= 0:
            for mask, text in otherwise:
                if mask >> release & 1:
                    return text
        return latest

    def names_with_prefix(self, prefix: str) -> list[str]:
        """Return the node names that begin with *prefix*, in sorted order (a binary search in the sorted names)."""
        names = self.names
        return [names[i] for i in self.prefix_nodes(prefix)]

    def prefix_nodes(self, prefix: str) -> list[int]:
        """Return the numbers of the nodes whose names begin with *prefix*, in the order of their names.

        A binary search in the sorted names: the names themselves where the nodes are numbered in their order (every
        built or loaded graph), a sorted copy made at the first call otherwise (a graph made in memory).
        """
        names = self.sorted_names
        if names is None:
            order = sorted(range(self.n), key=self.names.__getitem__)
            self.sorted_numbers = order
            names = self.sorted_names = [self.names[i] for i in order]
        numbers = self.sorted_numbers
        found = []
        for position in range(bisect.bisect_left(names, prefix), len(names)):  # from the first match on, no scan
            if not names[position].startswith(prefix):
                break
            found.append(position if numbers is None else numbers[position])
        return found

    def versions_of(self, stable_id: str) -> list[int]:
        """Return the numbers of the Ensembl nodes that are versions of a stable id (``<id>.<version>``), by name."""
        prefix = ids.versions_prefix(stable_id)
        has_version = self.type_has_version
        ntype = self.ntype_list
        return [
            i
            for i in self.prefix_nodes(prefix)
            if has_version[ntype[i]] and _ID_DELIMITER not in self.names[i][len(prefix) :]
        ]

    def spelt_mask(self, number: int, target: int, database: str, mask: int, text: str) -> int:
        """Return the releases of ``mask`` at which the link of a node to a target in a database spells ``text``."""
        found = self.spellings.get((number, target, database))
        if found is None:
            return mask if self.names[number] == text else 0
        latest, otherwise = found
        elsewhere = 0
        spelt = 0
        for other_mask, other_text in otherwise:
            elsewhere |= other_mask
            if other_text == text:
                spelt |= other_mask
        if latest == text:
            spelt |= ~elsewhere
        return mask & spelt

    def identifiers(self) -> np.ndarray:
        """Return, per node, whether it is an identifier of the graph: an Ensembl id or a linked external id (made once).

        An external identifier is one of the graph through its links. An external node that carries no link (the key of
        a record that only the tables of the graph's evidence name) is no node of the graph's network and no identifier
        to any reading of a string: name resolution, its listings, the dating and the self-tests read the graph's
        links. The tables of the evidence name it by its number.
        """
        found = self._identifiers
        if found is None:
            linked = (np.diff(self.out_ptr) > 0) | (np.diff(self.in_ptr) > 0)
            found = self._identifiers = linked | (self.ntype != self.external_code)
        return found

    def is_identifier(self, number: int) -> bool:
        """Whether a node is an identifier of the graph (:py:meth:`identifiers`)."""
        return bool(self.identifiers()[number])

    def lower_candidates(self, lower: str) -> list[int]:
        if self.lower_hash is None:
            self.build_name_indices()
        return self._candidates(self.lower_hash, self.lower_idx, lower, separator=False)  # type: ignore[arg-type]

    def separator_candidates(self, folded: str) -> list[int]:
        if self.separator_hash is None:
            self.build_name_indices()
        return self._candidates(self.separator_hash, self.separator_idx, folded, separator=True)  # type: ignore[arg-type]

    def lower_collisions(self) -> list[tuple[str, str]]:
        """Return pairs of different node names that are equal in lower case (none in a built graph)."""
        if self.lower_hash is None or self.lower_idx is None:
            self.build_name_indices()
        hashes, indices = self.lower_hash, self.lower_idx
        if hashes is None or indices is None:
            return []
        same = np.flatnonzero(hashes[1:] == hashes[:-1])
        found = []
        for position in same.tolist():
            first, second = self.names[int(indices[position])], self.names[int(indices[position + 1])]
            if first.lower() == second.lower():
                found.append((first, second))
        return found


#: How many nodes' places a table keeps made (:py:meth:`_Places.of_node`): a conversion reads the places of each gene it
#: touches about three times (the identical place, the class of two places, the genomes of a step, its explanation) and
#: touches a few dozen genes, so that the places of the last 256 nodes read hold nearly every place read again, and add
#: too few objects for the garbage collector to collect more often.
_RECENT_PLACES = 256


class _Places:
    """The places of the genes of a graph, as arrays sorted by node (:py:class:`idtrack.graph.types.Place`)."""

    def __init__(
        self,
        node: np.ndarray,
        assembly: np.ndarray,
        region: np.ndarray,
        start: np.ndarray,
        end: np.ndarray,
        strand: np.ndarray,
        masks: np.ndarray,
        regions: list[str],
        kind: np.ndarray | None = None,
    ):
        self.node = np.ascontiguousarray(node, dtype=np.int32)
        self.assembly = np.ascontiguousarray(assembly, dtype=np.int32)
        self.region = np.ascontiguousarray(region, dtype=np.int32)
        self.start = np.ascontiguousarray(start, dtype=np.int64)
        self.end = np.ascontiguousarray(end, dtype=np.int64)
        self.strand = np.ascontiguousarray(strand, dtype=np.int8)
        # The kind of each place's region, as its index in `genes.PLACE_KINDS` (a scaffold where none is given).
        self.kind = np.ascontiguousarray(
            np.full(len(self.node), _SCAFFOLD_CODE) if kind is None else kind, dtype=np.int8
        )
        masks = np.ascontiguousarray(masks, dtype=np.uint64)
        self.masks = masks.reshape(len(self.node), -1) if masks.size else np.zeros((len(self.node), 1), np.uint64)
        self.regions = regions
        if len(self.node) and np.any(np.diff(self.node) < 0):
            raise IntegrityError("The places of a graph must be ordered by node.")
        if len(self.node) and int(self.node[0]) < 0:
            raise IntegrityError("The places of a graph must be of nodes of the graph.")
        self.offsets = _offsets(self.node)
        # the nodes with a place on the mitochondrial genome: the check of the two genomes of a step reads the places
        # of no other node (:py:func:`idtrack.graph.genes.joins_mitochondrial_and_nuclear`)
        self.mitochondrial = frozenset(self.node[self.kind == _MITOCHONDRIAL_CODE].tolist())
        # the places of the nodes read last, kept made: the table never changes, and its places are immutable
        self._recent = functools.lru_cache(maxsize=_RECENT_PLACES)(self._of_node)
        if len(self.kind) != len(self.node) or (
            len(self.kind) and not 0 <= int(self.kind.min()) <= int(self.kind.max()) < len(PLACE_KINDS)
        ):
            raise IntegrityError("The kinds of the places of a graph must be one per place, of the known kinds.")

    @classmethod
    def empty(cls) -> _Places:
        """Return the places of a graph that has none (a graph made in memory)."""
        nothing = np.zeros(0, dtype=np.int64)
        return cls(nothing, nothing, nothing, nothing, nothing, nothing, np.zeros((0, 1), dtype=np.uint64), [])

    @classmethod
    def of(cls, places: dict[tuple, int]) -> _Places:
        """Make the table from ``{(node, assembly, region, start, end, strand[, kind]): release mask}``.

        The kind of the region is one of :py:data:`idtrack.graph.genes.PLACE_KINDS`; a key without one is a scaffold.
        """
        full = {(*key[:6], key[6] if len(key) > 6 else SCAFFOLD): mask for key, mask in places.items()}
        keys = sorted(full)
        regions = sorted({key[2] for key in keys})
        code = {name: i for i, name in enumerate(regions)}
        columns = list(zip(*keys)) if keys else [()] * 7
        return cls(
            np.asarray(columns[0], dtype=np.int64),
            np.asarray(columns[1], dtype=np.int64),
            np.asarray([code[name] for name in columns[2]], dtype=np.int64),
            np.asarray(columns[3], dtype=np.int64),
            np.asarray(columns[4], dtype=np.int64),
            np.asarray(columns[5], dtype=np.int64),
            _masks_to_words([full[key] for key in keys]) if keys else np.zeros((0, 1), dtype=np.uint64),
            regions,
            np.asarray([PLACE_KINDS.index(kind) for kind in columns[6]], dtype=np.int64),
        )

    def __len__(self) -> int:
        return len(self.node)

    def __getstate__(self) -> dict[str, Any]:
        """Leave the places kept made out of pickles and copies."""
        state = self.__dict__.copy()
        state.pop("_recent", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore a pickled table, with an empty cache of places."""
        self.__dict__.update(state)
        self._recent = functools.lru_cache(maxsize=_RECENT_PLACES)(self._of_node)

    def of_node(self, i: int) -> tuple[Place, ...]:
        """Return the places of node ``i``, in the stored order (assembly, region, start, end, strand)."""
        return self._recent(int(i))

    def _of_node(self, i: int) -> tuple[Place, ...]:
        a, b = _rows_at(self.offsets, i)
        if a == b:
            return ()
        masks = _words_to_masks(self.masks[a:b])
        return tuple(
            Place(
                int(self.assembly[j]),
                self.regions[int(self.region[j])],
                int(self.start[j]),
                int(self.end[j]),
                int(self.strand[j]),
                ReleaseSet.from_mask(masks[j - a]),
                PLACE_KINDS[int(self.kind[j])],
            )
            for j in range(a, b)
        )

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = [self.node, self.assembly, self.region, self.start, self.end, self.strand, self.masks, self.kind]
        return b"".join(np.ascontiguousarray(part).tobytes() for part in parts) + "\x00".join(self.regions).encode()


class _LinkMarks:
    """A value per link of an external node and the releases at which the link carries it, as arrays sorted by link.

    A row is ``(external node, Ensembl node, database, value, release mask)``: for the versions of the accessions
    (:py:attr:`_Store.versions`) the value is the version a link of a database attaches at those releases; for the
    display names of the genes (:py:attr:`_Store.displays`) the database is the one the display name's row is filed
    under in the graph, the value is 0, and the mask says at which releases the external node is the gene's display
    name. A link may carry several values at one release (two
    cross references of one accession with two versions).
    """

    def __init__(
        self,
        source: np.ndarray,
        target: np.ndarray,
        database: np.ndarray,
        value: np.ndarray,
        masks: np.ndarray,
        databases: list[str],
    ):
        self.source = np.ascontiguousarray(source, dtype=np.int32)
        self.target = np.ascontiguousarray(target, dtype=np.int32)
        self.database = np.ascontiguousarray(database, dtype=np.int32)
        self.value = np.ascontiguousarray(value, dtype=np.int32)
        masks = np.ascontiguousarray(masks, dtype=np.uint64)
        self.masks = masks.reshape(len(self.source), -1) if masks.size else np.zeros((len(self.source), 1), np.uint64)
        self.databases = databases
        n = len(self.source)
        if not (len(self.target) == len(self.database) == len(self.value) == len(self.masks) == n):
            raise IntegrityError("The marks of the links of a graph must have one row per link and value.")
        if n and np.any(np.diff(self.source) < 0):
            raise IntegrityError("The marks of the links of a graph must be ordered by node.")
        if n and not 0 <= int(self.database.min()) <= int(self.database.max()) < max(1, len(databases)):
            raise IntegrityError("The marks of the links of a graph name a database the graph does not list.")

    @classmethod
    def empty(cls) -> _LinkMarks:
        """Return the marks of a graph that has none."""
        nothing = np.zeros(0, dtype=np.int64)
        return cls(nothing, nothing, nothing, nothing, np.zeros((0, 1), dtype=np.uint64), [])

    @classmethod
    def of(cls, marks: Mapping[tuple[int, int, str, int], int]) -> _LinkMarks:
        """Make the table from ``{(external node, Ensembl node, database, value): release mask}`` (masks not 0)."""
        databases = sorted({key[2] for key in marks})
        code = {name: i for i, name in enumerate(databases)}
        keys = sorted((source, target, code[database], value) for source, target, database, value in marks)
        columns = list(zip(*keys)) if keys else [()] * 4
        masks = [marks[(source, target, databases[db], value)] for source, target, db, value in keys]
        return cls(
            np.asarray(columns[0], dtype=np.int64),
            np.asarray(columns[1], dtype=np.int64),
            np.asarray(columns[2], dtype=np.int64),
            np.asarray(columns[3], dtype=np.int64),
            _masks_to_words(masks) if keys else np.zeros((0, 1), dtype=np.uint64),
            databases,
        )

    def __len__(self) -> int:
        return len(self.source)

    def of_node(self, i: int) -> list[tuple[int, str, int, int]]:
        """Return ``(Ensembl node, database, value, release mask)`` of every row of the links of node ``i``."""
        a, b = _range(self.source, i)
        if a == b:
            return []
        masks = _words_to_masks(self.masks[a:b])
        names = self.databases
        return [
            (int(self.target[j]), names[int(self.database[j])] if names else "", int(self.value[j]), masks[j - a])
            for j in range(a, b)
        ]

    def nodes(self) -> np.ndarray:
        """Return the external nodes that have a row, ascending."""
        return np.unique(self.source)

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = [self.source, self.target, self.database, self.value, self.masks]
        return b"".join(np.ascontiguousarray(part).tobytes() for part in parts) + "\x00".join(self.databases).encode()


# ---------------------------------------------------------------------------------------------------------------------
# The tables of the graph's evidence: the groups of the events, the events of transcripts and translations, the holders
# of a part, the records of other databases and their holders, the meanings of a label, the authorities' statements,
# the facts of every gene, and the index of places. Every table is a set of numpy columns whose dtypes, shapes and row
# order are those of the graph file; its constructor checks them, so that a file whose table is out of order or of
# another type is refused when it is loaded.


def _column(values: Any, dtype: Any, what: str) -> np.ndarray:
    """Return a one-dimensional column of an integer or float dtype, refusing values the dtype cannot hold."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise IntegrityError(f"{what} must be one column, got the shape {array.shape}.")
    if not array.size:
        return np.zeros(0, dtype=dtype)
    if np.issubdtype(np.dtype(dtype), np.integer):
        if not np.issubdtype(array.dtype, np.integer):
            raise IntegrityError(f"{what} must hold integers, got {array.dtype}.")
        limits = np.iinfo(dtype)
        if int(array.min()) < limits.min or int(array.max()) > limits.max:
            raise IntegrityError(f"{what} holds a value that {np.dtype(dtype)} cannot hold.")
    elif not np.issubdtype(array.dtype, np.number):
        raise IntegrityError(f"{what} must hold numbers, got {array.dtype}.")
    return np.ascontiguousarray(array, dtype=dtype)


def _mask_rows(masks: Any, rows: int, what: str) -> np.ndarray:
    """Return release masks as ``uint64`` rows of words, one row per table row (:py:func:`_masks_to_words`)."""
    array = np.asarray(masks)
    if not array.size:
        if rows:
            raise IntegrityError(f"{what} must have one row per row of its table.")
        return np.zeros((0, array.shape[1] if array.ndim == 2 and array.shape[1] else 1), dtype=np.uint64)
    if array.ndim != 2 or array.shape[0] != rows or array.shape[1] < 1:
        raise IntegrityError(f"{what} must have one row of words per row of its table, got the shape {array.shape}.")
    if array.dtype != np.uint64:
        raise IntegrityError(f"{what} must be words of 64 bits (uint64), got {array.dtype}.")
    return np.ascontiguousarray(array)


def _has_release(masks: np.ndarray, release: int) -> np.ndarray:
    """Return, per row of *masks*, whether the release's bit is set."""
    word = release >> 6
    if release < 0 or word >= masks.shape[1]:
        return np.zeros(len(masks), dtype=bool)
    return ((masks[:, word] >> np.uint64(release & 63)) & np.uint64(1)).astype(bool)


def _row_has(masks: np.ndarray, row: int, release: int) -> bool:
    """Tell whether row *row* of *masks* holds the release."""
    word = release >> 6
    return 0 <= release and word < masks.shape[1] and bool(int(masks[row, word]) >> (release & 63) & 1)


def _first_releases(masks: np.ndarray) -> np.ndarray:
    """Return the first release of every row of *masks* (``-1`` for a row without one)."""
    first = np.full(len(masks), -1, dtype=np.int64)
    for word in range(masks.shape[1] - 1, -1, -1):  # the lowest word with a bit set decides
        values = masks[:, word]
        set_here = values != 0
        lowest = values & (~values + np.uint64(1))  # the lowest set bit alone
        bits = np.zeros(len(masks), dtype=np.int64)
        bits[set_here] = np.log2(lowest[set_here].astype(np.float64)).astype(np.int64)
        first = np.where(set_here, bits + 64 * word, first)
    return first


def _ascending(columns: list[np.ndarray], strict: bool) -> bool:
    """Tell whether the rows of the columns are in ascending order of the columns, the first column first.

    Args:
        columns: Columns of one length.
        strict: Equal rows are out of order.

    Returns:
        bool: Whether the order holds.
    """
    if not columns or len(columns[0]) < 2:
        return True
    undecided = np.ones(len(columns[0]) - 1, dtype=bool)
    for column in columns:
        values = column if column.dtype == np.uint64 else column.astype(np.int64, copy=False)
        later, earlier = values[1:], values[:-1]
        if np.any(later[undecided] < earlier[undecided]):
            return False
        undecided &= later == earlier
    return not (strict and bool(undecided.any()))


def _range(column: np.ndarray, value: int) -> tuple[int, int]:
    """Return the rows of a sorted column that hold *value*."""
    key = column.dtype.type(value)  # a Python int makes numpy cast the whole column for every search
    # the array's own method: numpy's function adds a dispatch of about a microsecond to every search
    return int(column.searchsorted(key, "left")), int(column.searchsorted(key, "right"))


def _offsets(column: np.ndarray) -> np.ndarray:
    """Return where the rows of each node begin in a column of node numbers sorted ascending (none negative).

    The rows of node ``i`` are ``offsets[i]:offsets[i + 1]``; a node above the column's largest has none. Two reads of
    an array where a binary search costs two searches (the tables read once or more per gene of every conversion).
    """
    counts = np.bincount(column) if len(column) else np.zeros(0, dtype=np.int64)
    offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return offsets.astype(np.int32 if len(column) < 2**31 else np.int64)


def _rows_at(offsets: np.ndarray, node: int) -> tuple[int, int]:
    """Return the rows of a node in a column read through its offsets (:py:func:`_offsets`)."""
    if 0 <= node < len(offsets) - 1:
        return int(offsets[node]), int(offsets[node + 1])
    return 0, 0


def _stable_order(column: np.ndarray) -> np.ndarray:
    """Return the order that sorts a column of non-negative ``int32`` stably (rows of equal values keep their order).

    Two passes of numpy's radix sort over the low and the high 16 bits: linear, where a stable sort of 32-bit values is
    a merge sort (human's holders of the parts: 0.13 s against 0.22 s).
    """
    low = np.argsort((column & 0xFFFF).astype(np.uint16), kind="stable")
    high = np.argsort((column[low] >> 16).astype(np.uint16), kind="stable")
    return low[high].astype(np.int32)


def _check_groups(group: np.ndarray, size: np.ndarray, what: str) -> None:
    """Check a column of group numbers (``-1``: in no group) against the sizes of the groups."""
    if len(group) and (int(group.min()) < -1 or int(group.max()) >= len(size)):
        raise IntegrityError(f"The {what} groups name a group that the table of their sizes does not have.")
    used = np.unique(group[group >= 0])
    if len(used) != len(size) or (len(used) and int(used[-1]) != len(size) - 1):
        raise IntegrityError(f"The {what} groups must be numbered from 0 without a gap, each with a row.")
    if len(size) and int(size.min()) < 1:
        raise IntegrityError(f"Every {what} group names at least one stable id.")


def _grouped(keys: list[np.ndarray], counted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number the groups of rows whose *keys* are equal, ascending with the keys, and count *counted* in each.

    Args:
        keys: The columns that make a group, the first the most significant.
        counted: The column whose distinct values are counted in each group.

    Returns:
        tuple: The group of every row (``int32``) and the number of distinct values of *counted* per group.
    """
    rows = len(counted)
    if not rows:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    order = np.lexsort(tuple(reversed(keys)))
    changed = np.zeros(rows, dtype=bool)
    changed[0] = True
    for key in keys:
        ordered = key[order]
        changed[1:] |= ordered[1:] != ordered[:-1]
    numbers = np.cumsum(changed) - 1
    group = np.empty(rows, dtype=np.int32)
    group[order] = numbers
    by_value = np.lexsort((counted, group))
    g, c = group[by_value], counted[by_value]
    first = np.ones(rows, dtype=bool)
    first[1:] = (g[1:] != g[:-1]) | (c[1:] != c[:-1])
    return group, np.bincount(g[first], minlength=int(numbers[-1]) + 1).astype(np.int32)


class _EventGroups:
    """The fork and merge groups of the gene-level events, aligned with the rows of the history (``h_*``).

    ``fork[j]`` is the fork group of history row ``j``: every event edge that leaves the versions of one old stable id
    at one release step, numbered ascending with (the old stable id, the release step); ``-1`` for a row that is no event
    edge (a birth, a retirement, the self-loop of the last release). ``fork_size[f]`` is the number of distinct new
    stable ids the events of group ``f`` name. ``merge`` and ``merge_size`` are the same seen from the new side: every
    event edge that enters the versions of one new stable id at one release step, and the distinct old stable ids.
    An event edge is a history edge between two gene versions whose new side is a release (a step to another id, a
    change of version, or a scored re-mapping of a version to itself).
    """

    def __init__(self, fork: np.ndarray, fork_size: np.ndarray, merge: np.ndarray, merge_size: np.ndarray):
        self.fork = _column(fork, np.int32, "The fork group of a history row")
        self.fork_size = _column(fork_size, np.int32, "The size of a fork group")
        self.merge = _column(merge, np.int32, "The merge group of a history row")
        self.merge_size = _column(merge_size, np.int32, "The size of a merge group")
        if len(self.fork) != len(self.merge):
            raise IntegrityError("The fork and merge groups must have one row per row of the history.")
        _check_groups(self.fork, self.fork_size, "fork")
        _check_groups(self.merge, self.merge_size, "merge")
        if not np.array_equal(self.fork < 0, self.merge < 0):
            raise IntegrityError("A history row is in a fork group exactly when it is in a merge group.")

    @classmethod
    def empty(cls, rows: int) -> _EventGroups:
        """Return the groups of a history of *rows* rows none of which is an event edge."""
        nothing = np.zeros(0, dtype=np.int32)
        none = np.full(rows, -1, dtype=np.int32)
        return cls(none, nothing, none, nothing)

    @classmethod
    def of(cls, event: np.ndarray, old_key: np.ndarray, new_key: np.ndarray, step: np.ndarray) -> _EventGroups:
        """Make the groups of the history rows by the rule of the class.

        Args:
            event: Per history row, whether it is an event edge.
            old_key: Per history row, a number that orders the old stable ids as their names (its rank among them).
            new_key: The same of the new stable id.
            step: Per history row, the release step (``h_old``).

        Returns:
            _EventGroups: The groups.
        """
        rows = np.flatnonzero(event)
        fork = np.full(len(event), -1, dtype=np.int32)
        merge = np.full(len(event), -1, dtype=np.int32)
        found, fork_size = _grouped([old_key[rows], step[rows]], new_key[rows])
        fork[rows] = found
        found, merge_size = _grouped([new_key[rows], step[rows]], old_key[rows])
        merge[rows] = found
        return cls(fork, fork_size, merge, merge_size)

    def __len__(self) -> int:
        return len(self.fork)

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        return b"".join(
            np.ascontiguousarray(a).tobytes() for a in (self.fork, self.fork_size, self.merge, self.merge_size)
        )


class _PartEvents:
    """The events of transcripts and translations whose stable id changes, at their own level (``pe_*``).

    A row is one event between two part versions whose stable ids differ: ``old``, ``new`` (node numbers),
    ``old_release`` (the last release of the old side), ``new_release`` (the first release of the new side), ``level``
    (``0`` an event of transcripts, ``1`` of translations: the form of Ensembl's rows, a fact of the row, since an id
    that Ensembl gave to a transcript at some releases and to a translation at others is one node), ``score``
    (Ensembl's score; NaN where it gave none), ``fork`` and ``merge`` (the groups of the events of one level that leave
    one old stable id, and enter one new stable id, at one release step, numbered ascending with (the level, the stable
    id by its name, the release)) with ``fork_size`` and ``merge_size`` (the distinct new, and old, stable ids of each
    group). Rows are ordered by ``(old, old_release, new, level)``, each event once per level; the order by ``(new,
    new_release, old)`` is derived here for the walk to an earlier release.
    """

    def __init__(
        self,
        old: np.ndarray,
        new: np.ndarray,
        old_release: np.ndarray,
        new_release: np.ndarray,
        level: np.ndarray,
        score: np.ndarray,
        fork: np.ndarray,
        fork_size: np.ndarray,
        merge: np.ndarray,
        merge_size: np.ndarray,
    ):
        self.old = _column(old, np.int32, "The old part of an event")
        self.new = _column(new, np.int32, "The new part of an event")
        self.old_release = _column(old_release, np.int32, "The old release of a part event")
        self.new_release = _column(new_release, np.int32, "The new release of a part event")
        self.level = _column(level, np.int8, "The level of a part event")
        self.score = _column(score, np.float64, "The score of a part event")
        self.fork = _column(fork, np.int32, "The fork group of a part event")
        self.fork_size = _column(fork_size, np.int32, "The size of a fork group of part events")
        self.merge = _column(merge, np.int32, "The merge group of a part event")
        self.merge_size = _column(merge_size, np.int32, "The size of a merge group of part events")
        rows = len(self.old)
        columns = (self.new, self.old_release, self.new_release, self.level, self.score, self.fork, self.merge)
        if not all(len(c) == rows for c in columns):
            raise IntegrityError("The columns of the part events must have one row per event.")
        if not _ascending([self.old, self.old_release, self.new, self.level], strict=True):
            raise IntegrityError(
                "The part events must be ordered by old part, old release, new part and level, each once."
            )
        if rows and (int(self.level.min()) < 0 or int(self.level.max()) > 1):
            raise IntegrityError("A part event is of transcripts (0) or of translations (1).")
        if rows and (np.any(self.new_release <= self.old_release) or np.any(self.old == self.new)):
            raise IntegrityError("A part event joins two parts from one release to a later one.")
        if rows and (int(self.fork.min()) < 0 or int(self.merge.min()) < 0):
            raise IntegrityError("Every part event is in a fork group and a merge group.")
        _check_groups(self.fork, self.fork_size, "fork")
        _check_groups(self.merge, self.merge_size, "merge")
        self.by_new = np.lexsort((self.level, self.old, self.new_release, self.new)).astype(np.int32)
        self.new_sorted = self.new[self.by_new]

    @classmethod
    def empty(cls) -> _PartEvents:
        """Return the table of a graph that holds no part event."""
        nothing = np.zeros(0, dtype=np.int32)
        return cls(nothing, nothing, nothing, nothing, nothing, np.zeros(0), nothing, nothing, nothing, nothing)

    @classmethod
    def of(cls, events: Iterable[tuple[int, int, int, int, int, float]], stable_key: Mapping[int, int]) -> _PartEvents:
        """Make the table from ``(old, new, old release, new release, level, score)`` rows of node numbers.

        Args:
            events: The events; ``level`` 0 for transcripts and 1 for translations, ``score`` NaN where Ensembl gave
                none.
            stable_key: Per node number of a part, a number that orders the stable ids as their names.

        Returns:
            _PartEvents: The table, with its groups made by the rule of the class.
        """
        rows = sorted({(int(o), int(r), int(n), int(v)): (int(q), float(s)) for o, n, r, q, v, s in events}.items())
        old = np.asarray([k[0] for k, _ in rows], dtype=np.int64)
        new = np.asarray([k[2] for k, _ in rows], dtype=np.int64)
        old_release = np.asarray([k[1] for k, _ in rows], dtype=np.int64)
        level = np.asarray([k[3] for k, _ in rows], dtype=np.int64)
        new_release = np.asarray([v[0] for _, v in rows], dtype=np.int64)
        score = np.asarray([v[1] for _, v in rows], dtype=np.float64)
        old_key = np.asarray([stable_key[int(i)] for i in old], dtype=np.int64)
        new_key = np.asarray([stable_key[int(i)] for i in new], dtype=np.int64)
        fork, fork_size = _grouped([level, old_key, old_release], new_key)
        merge, merge_size = _grouped([level, new_key, new_release], old_key)
        return cls(old, new, old_release, new_release, level, score, fork, fork_size, merge, merge_size)

    def __len__(self) -> int:
        return len(self.old)

    def rows_of(self, node: int, reverse: bool) -> list[int]:
        """Return the rows of the events that leave a part version (``reverse``: that enter it), in stored order."""
        if not reverse:
            a, b = _range(self.old, node)
            return list(range(a, b))
        a, b = _range(self.new_sorted, node)
        return self.by_new[a:b].tolist()

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest (a missing score as ``-1``)."""
        parts = [
            self.old,
            self.new,
            self.old_release,
            self.new_release,
            self.level,
            np.nan_to_num(self.score, nan=-1.0),
        ]
        parts += [self.fork, self.fork_size, self.merge, self.merge_size]
        return b"".join(np.ascontiguousarray(a).tobytes() for a in parts)


class _PartHolders:
    """The holders of a part: which gene version holds a transcript or translation version at which releases (``hp_*``).

    A row is ``(part, gene, via, masks)``: ``via`` is the transcript version through which the gene holds a translation
    (``-1`` for a transcript), and the releases are those at which the membership counts (on the assembly that serves
    the release; for a translation both memberships). Rows are ordered by ``(part, gene, via)``, each once, none with
    an empty mask; the order by gene is derived here (the parts of a gene).
    """

    def __init__(self, part: np.ndarray, gene: np.ndarray, via: np.ndarray, masks: np.ndarray):
        self.part = _column(part, np.int32, "The part of a holder row")
        self.gene = _column(gene, np.int32, "The gene of a holder row")
        self.via = _column(via, np.int32, "The transcript of a holder row")
        self.masks = _mask_rows(masks, len(self.part), "The releases of the holders of a part")
        if not len(self.gene) == len(self.via) == len(self.part):
            raise IntegrityError("The columns of the holders of a part must have one row per holder.")
        if not _ascending([self.part, self.gene, self.via], strict=True):
            raise IntegrityError("The holders of a part must be ordered by part, gene and transcript, each once.")
        if len(self.part) and bool(np.any(~self.masks.any(axis=1))):
            raise IntegrityError("A holder of a part holds it at some release.")
        if len(self.part) and int(self.part[0]) < 0:
            raise IntegrityError("The holders of a part must be of parts of the graph.")
        self.part_offsets = _offsets(self.part)
        # the rows are ordered by (part, gene, via): sorted stably by gene they are ordered by (gene, part, via)
        self.by_gene = _stable_order(self.gene)
        self.gene_sorted = self.gene[self.by_gene]

    @classmethod
    def empty(cls) -> _PartHolders:
        """Return the table of a graph that holds no part."""
        nothing = np.zeros(0, dtype=np.int32)
        return cls(nothing, nothing, nothing, np.zeros((0, 1), dtype=np.uint64))

    @classmethod
    def of(cls, rows: Mapping[tuple[int, int, int], int]) -> _PartHolders:
        """Make the table from ``{(part, gene, via): release mask}`` (``via`` ``-1`` for a transcript; masks not 0)."""
        keys = sorted(rows)
        columns = list(zip(*keys)) if keys else [(), (), ()]
        return cls(
            np.asarray(columns[0], dtype=np.int64),
            np.asarray(columns[1], dtype=np.int64),
            np.asarray(columns[2], dtype=np.int64),
            _masks_to_words([rows[k] for k in keys]) if keys else np.zeros((0, 1), dtype=np.uint64),
        )

    def __len__(self) -> int:
        return len(self.part)

    def rows_of_part(self, node: int) -> range:
        """Return the rows of a part version."""
        return range(*_rows_at(self.part_offsets, node))

    def rows_of_gene(self, node: int) -> list[int]:
        """Return the rows of the parts a gene version holds, in the order (part, via)."""
        a, b = _range(self.gene_sorted, node)
        return self.by_gene[a:b].tolist()

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        return b"".join(np.ascontiguousarray(a).tobytes() for a in (self.part, self.gene, self.via, self.masks))


def _check_codes(codes: np.ndarray, names: list[str], what: str, allow_none: bool = False) -> None:
    """Check that every code names an entry of *names* (``-1`` allowed where *allow_none*)."""
    if not len(codes):
        return
    lowest = -1 if allow_none else 0
    if int(codes.min()) < lowest or int(codes.max()) >= len(names):
        raise IntegrityError(f"{what} names a database the graph does not list.")


class _KeyLabels:
    """The label and the record of one cross-reference row kept together (``kl_*``).

    A row is ``(label, label_db, key, db, masks)``: the node of the row's label (``xref.display_label``, or a synonym's
    node), the code of the database the label row is filed under, the node of the row's accession and the code of the
    accession's database (codes into the graph's list of key databases), and the releases at which a row attached to an
    object of the graph holds both. Rows are ordered by ``(label, label_db, key, db)``, each once; the order by record
    is derived here (the labels of a record).
    """

    def __init__(
        self,
        label: np.ndarray,
        label_db: np.ndarray,
        key: np.ndarray,
        db: np.ndarray,
        masks: np.ndarray,
        databases: list[str],
    ):
        self.label = _column(label, np.int32, "The label of a record's row")
        self.label_db = _column(label_db, np.int32, "The database of a label")
        self.key = _column(key, np.int32, "The record of a label's row")
        self.db = _column(db, np.int32, "The database of a record")
        self.masks = _mask_rows(masks, len(self.label), "The releases of a label's record")
        self.databases = databases
        if not len(self.label_db) == len(self.key) == len(self.db) == len(self.label):
            raise IntegrityError("The columns of the labels of records must have one row per label and record.")
        if not _ascending([self.label, self.label_db, self.key, self.db], strict=True):
            raise IntegrityError(
                "The labels of records must be ordered by label, its database, record and its database."
            )
        _check_codes(self.label_db, databases, "A label's row")
        _check_codes(self.db, databases, "A record's row")
        if len(self.label) and bool(np.any(~self.masks.any(axis=1))):
            raise IntegrityError("A label and its record share a row at some release.")
        # sorted stably by record: ordered by (key, label, label_db, db)
        self.by_key = _stable_order(self.key)
        self.key_sorted = self.key[self.by_key]

    @classmethod
    def empty(cls, databases: list[str] | None = None) -> _KeyLabels:
        """Return the table of a graph that holds no label with its record."""
        nothing = np.zeros(0, dtype=np.int32)
        return cls(nothing, nothing, nothing, nothing, np.zeros((0, 1), dtype=np.uint64), databases or [])

    @classmethod
    def of(cls, rows: Mapping[tuple[int, str, int, str], int], databases: list[str]) -> _KeyLabels:
        """Make the table from ``{(label, label database, key, key database): release mask}`` (masks not 0)."""
        code = {name: i for i, name in enumerate(databases)}
        keyed = sorted(((lb, code[ldb], k, code[kdb]), mask) for (lb, ldb, k, kdb), mask in rows.items())
        if not keyed:
            return cls.empty(databases)
        label, label_db, key, db = (np.asarray(c, dtype=np.int64) for c in zip(*(k for k, _ in keyed)))
        return cls(label, label_db, key, db, _masks_to_words([m for _, m in keyed]), databases)

    def __len__(self) -> int:
        return len(self.label)

    def rows_of_label(self, node: int) -> range:
        """Return the rows of a label's node."""
        return range(*_range(self.label, node))

    def rows_of_key(self, node: int) -> list[int]:
        """Return the rows of a record's node, in the order (label, label database, database)."""
        a, b = _range(self.key_sorted, node)
        return self.by_key[a:b].tolist()

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = (self.label, self.label_db, self.key, self.db, self.masks)
        return b"".join(np.ascontiguousarray(a).tobytes() for a in parts)


class _KeyHolders:
    """The holders of a record of another database, with the object it is attached to and the own bit (``hk_*``).

    A row is ``(key, db, object, gene, masks, own)``: the record's accession node and the code of its database, the
    Ensembl node the cross-reference attaches (a gene, transcript or translation version: its node type is the level of
    the attachment), the gene version that holds that object at those releases, the releases at which the attachment
    counts and the gene holds the object, and, among those, the releases at which the record is the gene's own (its
    display cross-reference of that database, or held by no gene of another stable id on the reference sequence then).
    Rows are ordered by ``(key, db, gene, object)``, each once; the order by gene is derived here (the records of a gene).
    """

    def __init__(
        self,
        key: np.ndarray,
        db: np.ndarray,
        attached: np.ndarray,
        gene: np.ndarray,
        masks: np.ndarray,
        own: np.ndarray,
        databases: list[str],
    ):
        self.key = _column(key, np.int32, "The record of a holder row")
        self.db = _column(db, np.int32, "The database of a holder row")
        self.object = _column(attached, np.int32, "The object a record is attached to")
        self.gene = _column(gene, np.int32, "The gene that holds a record")
        rows = len(self.key)
        self.masks = _mask_rows(masks, rows, "The releases of the holders of a record")
        own = _mask_rows(own, rows, "The releases at which a record is a gene's own")
        if own.shape[1] != self.masks.shape[1]:  # the same words as the releases it is a part of
            widened = np.zeros_like(self.masks)
            width = min(own.shape[1], self.masks.shape[1])
            widened[:, :width] = own[:, :width]
            if own.shape[1] > width and bool(np.any(own[:, width:])):
                raise IntegrityError("A record is a gene's own only at releases at which the gene holds it.")
            own = widened
        self.own = own
        self.databases = databases
        if not len(self.db) == len(self.object) == len(self.gene) == rows:
            raise IntegrityError("The columns of the holders of records must have one row per holder.")
        if not _ascending([self.key, self.db, self.gene, self.object], strict=True):
            raise IntegrityError(
                "The holders of records must be ordered by record, its database, gene and object, each once."
            )
        _check_codes(self.db, databases, "A holder row")
        if rows and bool(np.any(~self.masks.any(axis=1))):
            raise IntegrityError("A holder of a record holds it at some release.")
        if rows and bool(np.any(self.own & ~self.masks)):
            raise IntegrityError("A record is a gene's own only at releases at which the gene holds it.")
        # sorted stably by gene: ordered by (gene, key, db, object)
        self.by_gene = _stable_order(self.gene)
        self.gene_sorted = self.gene[self.by_gene]

    @classmethod
    def empty(cls, databases: list[str] | None = None) -> _KeyHolders:
        """Return the table of a graph that holds no record of another database."""
        nothing = np.zeros(0, dtype=np.int32)
        words = np.zeros((0, 1), dtype=np.uint64)
        return cls(nothing, nothing, nothing, nothing, words, words, databases or [])

    @classmethod
    def of(cls, rows: Mapping[tuple[int, str, int, int], tuple[int, int]], databases: list[str]) -> _KeyHolders:
        """Make the table from ``{(key, key database, object, gene): (release mask, own mask)}`` (masks not 0)."""
        code = {name: i for i, name in enumerate(databases)}
        keyed = sorted(((k, code[kdb], g, o), value) for (k, kdb, o, g), value in rows.items())
        if not keyed:
            return cls.empty(databases)
        key, db, gene, attached = (np.asarray(c, dtype=np.int64) for c in zip(*(k for k, _ in keyed)))
        words = _masks_to_words([m for _, (m, _o) in keyed] + [o for _, (_m, o) in keyed])
        return cls(key, db, attached, gene, words[: len(keyed)], words[len(keyed) :], databases)

    def __len__(self) -> int:
        return len(self.key)

    def rows_of_key(self, node: int, db: int) -> range:
        """Return the rows of a record (its accession's node in a database)."""
        a, b = _range(self.key, node)
        if a == b:
            return range(0, 0)
        c, d = _range(self.db[a:b], db)
        return range(a + c, a + d)

    def rows_of_gene(self, node: int) -> list[int]:
        """Return the rows of the records a gene version holds, in the order (record, database, object)."""
        a, b = _range(self.gene_sorted, node)
        return self.by_gene[a:b].tolist()

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = (self.key, self.db, self.object, self.gene, self.masks, self.own)
        return b"".join(np.ascontiguousarray(a).tobytes() for a in parts)


class _Meanings:
    """The meanings of a label: the releases over which it denotes one entity of its database (``mn_*``).

    A row is ``(label, db, key, key_db, gene, masks)``: the label's node, the code of the database its rows are filed
    under, the record it denotes in this meaning with the code of the record's database (both ``-1`` for a meaning
    without a record), for a meaning without a record the base gene node of the gene id that carries the label at the
    meaning's first release (``-1`` for a meaning with a record), and the releases of the meaning. Rows are ordered by
    ``(label, db, first release, key, key_db, gene)``, each once (one accession's node may be the record of two
    databases); the position of a row among those of one (label, database) is the meaning's number.
    """

    def __init__(
        self,
        label: np.ndarray,
        db: np.ndarray,
        key: np.ndarray,
        key_db: np.ndarray,
        gene: np.ndarray,
        masks: np.ndarray,
        databases: list[str],
    ):
        self.label = _column(label, np.int32, "The label of a meaning")
        self.db = _column(db, np.int32, "The database of a meaning")
        self.key = _column(key, np.int32, "The record of a meaning")
        self.key_db = _column(key_db, np.int32, "The database of a meaning's record")
        self.gene = _column(gene, np.int32, "The gene of a meaning without a record")
        rows = len(self.label)
        self.masks = _mask_rows(masks, rows, "The releases of a meaning")
        self.databases = databases
        if not len(self.db) == len(self.key) == len(self.key_db) == len(self.gene) == rows:
            raise IntegrityError("The columns of the meanings must have one row per meaning.")
        _check_codes(self.db, databases, "A meaning")
        _check_codes(self.key_db, databases, "A meaning's record", allow_none=True)
        if rows:
            if bool(np.any(~self.masks.any(axis=1))):
                raise IntegrityError("A meaning holds at some release.")
            with_record = self.key >= 0
            if not (
                np.array_equal(with_record, self.key_db >= 0)
                and np.array_equal(with_record, self.gene < 0)
                and int(self.key.min()) >= -1
                and int(self.gene.min()) >= -1
            ):
                raise IntegrityError("A meaning has either a record (with its database) or the gene that carries it.")
        self.first = _first_releases(self.masks)
        if not _ascending([self.label, self.db, self.first, self.key, self.key_db, self.gene], strict=True):
            raise IntegrityError(
                "The meanings must be ordered by label, database, first release, record, record's database and gene."
            )

    @classmethod
    def empty(cls, databases: list[str] | None = None) -> _Meanings:
        """Return the table of a graph that holds no meaning."""
        nothing = np.zeros(0, dtype=np.int32)
        return cls(nothing, nothing, nothing, nothing, nothing, np.zeros((0, 1), dtype=np.uint64), databases or [])

    @classmethod
    def of(cls, rows: Iterable[tuple[int, str, int, str | None, int, int]], databases: list[str]) -> _Meanings:
        """Make the table from ``(label, database, key, key database, gene, release mask)`` rows.

        ``key`` and ``key database`` are ``-1`` and ``None`` for a meaning without a record, ``gene`` ``-1`` for one with
        a record.
        """
        code = {name: i for i, name in enumerate(databases)}
        keyed = sorted(
            (lb, code[db], (mask & -mask).bit_length() - 1, k, -1 if kdb is None else code[kdb], g, mask)
            for lb, db, k, kdb, g, mask in rows
        )
        if not keyed:
            return cls.empty(databases)
        label, db, _first, key, key_db, gene = (np.asarray(c, dtype=np.int64) for c in list(zip(*keyed))[:6])
        return cls(label, db, key, key_db, gene, _masks_to_words([row[6] for row in keyed]), databases)

    def __len__(self) -> int:
        return len(self.label)

    def rows_of_label(self, node: int) -> range:
        """Return the rows of a label's node, in stored order."""
        return range(*_range(self.label, node))

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = (self.label, self.db, self.key, self.key_db, self.gene, self.masks)
        return b"".join(np.ascontiguousarray(a).tobytes() for a in parts)


class _AuthorityLinks:
    """The statements of the naming authorities' own records about nodes of the graph (``au_*``).

    A row is ``(src, dst, source, relation, date)``: the node the statement is about, the node it names (``-1`` for a
    statement without one), the code of the authority (in the graph's list of authority sources), the position of the
    relation in :py:data:`idtrack.results.AUTHORITY_RELATIONS`, and the record's date as ``yyyymmdd``. Rows are ordered
    by ``(src, source, relation, dst)``, each once; the order by ``dst`` is derived here (statements read backwards).
    """

    def __init__(
        self,
        src: np.ndarray,
        dst: np.ndarray,
        source: np.ndarray,
        relation: np.ndarray,
        date: np.ndarray,
        sources: list[str],
        relations: int,
    ):
        self.src = _column(src, np.int32, "The node of an authority's statement")
        self.dst = _column(dst, np.int32, "The node an authority's statement names")
        self.source = _column(source, np.int16, "The authority of a statement")
        self.relation = _column(relation, np.int8, "The relation of an authority's statement")
        self.date = _column(date, np.int32, "The date of an authority's statement")
        self.sources = sources
        rows = len(self.src)
        if not len(self.dst) == len(self.source) == len(self.relation) == len(self.date) == rows:
            raise IntegrityError("The columns of the authorities' statements must have one row per statement.")
        if not _ascending([self.src, self.source, self.relation, self.dst], strict=True):
            raise IntegrityError(
                "The authorities' statements must be ordered by node, authority, relation and node named."
            )
        if rows and (int(self.src.min()) < 0 or int(self.dst.min()) < -1):
            raise IntegrityError("An authority's statement is about a node of the graph.")
        _check_codes(self.source, sources, "An authority's statement")
        if rows and (int(self.relation.min()) < 0 or int(self.relation.max()) >= relations):
            raise IntegrityError("An authority's statement has a relation IDTrack does not know.")
        self.by_dst = np.lexsort((self.relation, self.source, self.src, self.dst)).astype(np.int32)
        self.dst_sorted = self.dst[self.by_dst]

    @classmethod
    def empty(cls, relations: int) -> _AuthorityLinks:
        """Return the table of a graph that holds no authority's statement."""
        nothing = np.zeros(0, dtype=np.int32)
        return cls(nothing, nothing, nothing, nothing, nothing, [], relations)

    @classmethod
    def of(cls, rows: Iterable[tuple[int, int, str, int, int]], sources: list[str], relations: int) -> _AuthorityLinks:
        """Make the table from ``(src, dst, source, relation position, date)`` rows (``dst`` ``-1`` for none)."""
        code = {name: i for i, name in enumerate(sources)}
        keyed = sorted((s, code[source], r, d, date) for s, d, source, r, date in rows)
        if not keyed:
            nothing = np.zeros(0, dtype=np.int32)
            return cls(nothing, nothing, nothing, nothing, nothing, sources, relations)
        src, source, relation, dst, date = (np.asarray(c, dtype=np.int64) for c in zip(*keyed))
        return cls(src, dst, source, relation, date, sources, relations)

    def __len__(self) -> int:
        return len(self.src)

    def rows_of(self, node: int, reverse: bool) -> list[int]:
        """Return the rows of the statements about a node (``reverse``: that name it)."""
        if not reverse:
            return list(range(*_range(self.src, node)))
        a, b = _range(self.dst_sorted, node)
        return self.by_dst[a:b].tolist()

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = (self.src, self.dst, self.source, self.relation, self.date)
        return b"".join(np.ascontiguousarray(a).tobytes() for a in parts)


# The kinds of the rows of the places of the facts of a gene (`facts_seg_kind`) and of the names of their sequences
# (`facts_seq_kind`).
_SPAN, _CARRIED, _REGION = 0, 1, 2
_SEQUENCES, _REGION_SEQUENCES = 0, 1
# The bits of `facts_flags`.
_PLACED, _HAS_SEQUENCES, _HAS_REGION_SEQUENCES = 1, 2, 4


class _GeneFacts:
    """The facts of every gene stable id that the one rule of a gene reads (:py:class:`idtrack.graph.genes.GeneFacts`).

    One row per gene stable id, by its base gene node, ascending (``gene``): the releases at which it lives
    (``alive``) and lies outside the reference sequence (``outside``), and ``flags`` (bit 0: the graph holds a place of
    it; bit 1: its places on the reference sequence all lie on whole sequences, named in the sequence rows of kind 0;
    bit 2: the regions its copies stand for all lie on whole sequences, named in the sequence rows of kind 1). Its places
    are rows ``seg_*`` (ordered by gene, kind, assembly, region, start, end, strand, then the releases read as one number,
    each row once: one place at the releases of two versions is two rows): kind 0 a place on the reference
    sequence with the releases it is there (``spans``), kind 1 a place carried onto a later assembly (``carried``), kind
    2 a region of the reference sequence a copy stands for (``regions``, strand 0); regions and sequence names are codes
    into the table's ``regions``. ``join_a``, ``join_b`` are the pairs of rows of two ids that Ensembl's history joins
    (``a < b``, each pair once, ascending).
    """

    def __init__(
        self,
        gene: np.ndarray,
        alive: np.ndarray,
        outside: np.ndarray,
        flags: np.ndarray,
        seg_gene: np.ndarray,
        seg_kind: np.ndarray,
        seg_assembly: np.ndarray,
        seg_region: np.ndarray,
        seg_start: np.ndarray,
        seg_end: np.ndarray,
        seg_strand: np.ndarray,
        seg_mask: np.ndarray,
        seq_gene: np.ndarray,
        seq_kind: np.ndarray,
        seq_name: np.ndarray,
        join_a: np.ndarray,
        join_b: np.ndarray,
        regions: list[str],
    ):
        self.gene = _column(gene, np.int32, "The gene of a row of facts")
        rows = len(self.gene)
        self.alive = _mask_rows(alive, rows, "The releases at which a gene lives")
        self.outside = _mask_rows(outside, rows, "The releases at which a gene lies outside the reference sequence")
        self.flags = _column(flags, np.uint8, "The flags of a gene's facts")
        self.seg_gene = _column(seg_gene, np.int32, "The gene of a place of the facts")
        self.seg_kind = _column(seg_kind, np.int8, "The kind of a place of the facts")
        self.seg_assembly = _column(seg_assembly, np.int32, "The assembly of a place of the facts")
        self.seg_region = _column(seg_region, np.int32, "The region of a place of the facts")
        self.seg_start = _column(seg_start, np.int64, "The first base of a place of the facts")
        self.seg_end = _column(seg_end, np.int64, "The last base of a place of the facts")
        self.seg_strand = _column(seg_strand, np.int8, "The strand of a place of the facts")
        segments = len(self.seg_gene)
        self.seg_mask = _mask_rows(seg_mask, segments, "The releases of a place of the facts")
        self.seq_gene = _column(seq_gene, np.int32, "The gene of a sequence name of the facts")
        self.seq_kind = _column(seq_kind, np.int8, "The kind of a sequence name of the facts")
        self.seq_name = _column(seq_name, np.int32, "A sequence name of the facts")
        self.join_a = _column(join_a, np.int32, "A gene joined by the history")
        self.join_b = _column(join_b, np.int32, "A gene joined by the history")
        self.regions = regions
        if len(self.flags) != rows or (rows and int(self.flags.max()) > 7):
            raise IntegrityError("The facts of the genes have one row of flags per gene, of the known flags.")
        if not _ascending([self.gene], strict=True):
            raise IntegrityError("The facts of the genes must be ordered by gene, each once.")
        columns = (self.seg_kind, self.seg_assembly, self.seg_region, self.seg_start, self.seg_end, self.seg_strand)
        if not all(len(c) == segments for c in columns):
            raise IntegrityError("The columns of the places of the facts must have one row per place.")
        masks = [self.seg_mask[:, word] for word in range(self.seg_mask.shape[1] - 1, -1, -1)]
        if not _ascending([self.seg_gene, *columns, *masks], strict=True):
            raise IntegrityError(
                "The places of the facts must be ordered by gene, kind, assembly, region, start, end, strand and "
                "releases, each once."
            )
        if segments:
            if int(self.seg_gene.min()) < 0 or int(self.seg_gene.max()) >= rows:
                raise IntegrityError("A place of the facts belongs to no gene of the table.")
            if int(self.seg_kind.min()) < _SPAN or int(self.seg_kind.max()) > _REGION:
                raise IntegrityError("A place of the facts is of no known kind.")
            stranded = self.seg_kind != _REGION
            if not (np.all(np.abs(self.seg_strand[stranded]) == 1) and np.all(self.seg_strand[~stranded] == 0)) or bool(
                np.any(self.seg_mask[self.seg_kind != _SPAN] != 0)
            ):
                raise IntegrityError(
                    "Only a place on the reference sequence has releases; only a region has no strand."
                )
            _check_codes(self.seg_region, regions, "A place of the facts")
        if not len(self.seq_kind) == len(self.seq_name) == len(self.seq_gene):
            raise IntegrityError("The columns of the sequence names of the facts must have one row per name.")
        if not _ascending([self.seq_gene, self.seq_kind, self.seq_name], strict=True):
            raise IntegrityError("The sequence names of the facts must be ordered by gene, kind and name, each once.")
        if len(self.seq_gene):
            if int(self.seq_gene.min()) < 0 or int(self.seq_gene.max()) >= rows:
                raise IntegrityError("A sequence name of the facts belongs to no gene of the table.")
            if int(self.seq_kind.min()) < _SEQUENCES or int(self.seq_kind.max()) > _REGION_SEQUENCES:
                raise IntegrityError("A sequence name of the facts is of no known kind.")
            _check_codes(self.seq_name, regions, "A sequence name of the facts")
        if len(self.join_a) != len(self.join_b) or (
            len(self.join_a)
            and (
                bool(np.any(self.join_a >= self.join_b))
                or int(self.join_a.min()) < 0
                or int(self.join_b.max()) >= rows
                or not _ascending([self.join_a, self.join_b], strict=True)
            )
        ):
            raise IntegrityError("The genes joined by the history are pairs of rows (a < b), each once, ascending.")
        self.join_by_b = np.argsort(self.join_b, kind="stable").astype(np.int32)
        self.join_b_sorted = self.join_b[self.join_by_b]

    @classmethod
    def empty(cls) -> _GeneFacts:
        """Return the facts of a graph that holds no gene."""
        nothing = np.zeros(0, dtype=np.int32)
        words = np.zeros((0, 1), dtype=np.uint64)
        return cls(
            nothing, words, words, nothing, nothing, nothing, nothing, nothing, nothing, nothing, nothing, words,
            nothing, nothing, nothing, nothing, nothing, [],
        )  # fmt: skip

    @classmethod
    def of(
        cls, facts: Mapping[str, Any], joined: Mapping[str, Collection[str]], node_of: Mapping[str, int]
    ) -> _GeneFacts:
        """Make the table from the facts of every gene by stable id (:py:func:`idtrack.graph.genes.facts_by_stable_id`).

        Args:
            facts: ``{stable id: GeneFacts}``.
            joined: ``{stable id: the stable ids Ensembl's history joins to it}``.
            node_of: The node number of each stable id's base gene node.

        Returns:
            _GeneFacts: The table.
        """
        order = sorted(facts, key=lambda stable_id: node_of[stable_id])
        row_of = {stable_id: row for row, stable_id in enumerate(order)}
        segments: list[tuple] = []
        sequences: list[tuple[int, int, str]] = []
        flags: list[int] = []
        for row, stable_id in enumerate(order):
            one = facts[stable_id]
            for assembly, segment, mask in one.spans:
                segments.append((row, _SPAN, assembly, segment[0], segment[1], segment[2], segment[3], mask))
            for assembly, found in one.carried.items():
                for segment in found:
                    segments.append((row, _CARRIED, assembly, segment[0], segment[1], segment[2], segment[3], 0))
            for assembly, found in one.regions.items():
                for region, start, end in found:
                    segments.append((row, _REGION, assembly, region, start, end, 0, 0))
            for kind, found in ((_SEQUENCES, one.sequences), (_REGION_SEQUENCES, one.region_sequences)):
                for name in found or ():
                    sequences.append((row, kind, name))
            flags.append(
                (_PLACED if one.placed else 0)
                | (_HAS_SEQUENCES if one.sequences is not None else 0)
                | (_HAS_REGION_SEQUENCES if one.region_sequences is not None else 0)
            )
        names = {segment[3] for segment in segments} | {name for _row, _kind, name in sequences}
        regions = sorted(names)
        code = {name: i for i, name in enumerate(regions)}
        segments = sorted({(r, k, a, code[n], s, e, st, m) for r, k, a, n, s, e, st, m in segments})
        sequences_coded = sorted({(r, k, code[n]) for r, k, n in sequences})
        pairs = sorted(
            {
                (min(row_of[a], row_of[b]), max(row_of[a], row_of[b]))
                for a, partners in joined.items()
                if a in row_of
                for b in partners
                if b in row_of and b != a
            }
        )

        def column(rows: list[tuple], position: int) -> np.ndarray:
            return np.asarray([row[position] for row in rows], dtype=np.int64)

        def words(masks: list[int]) -> np.ndarray:
            return _masks_to_words(masks) if masks else np.zeros((0, 1), dtype=np.uint64)

        return cls(
            np.asarray([node_of[s] for s in order], dtype=np.int64),
            words([facts[s].alive for s in order]),
            words([facts[s].outside_at for s in order]),
            np.asarray(flags, dtype=np.int64),
            column(segments, 0),
            column(segments, 1),
            column(segments, 2),
            column(segments, 3),
            column(segments, 4),
            column(segments, 5),
            column(segments, 6),
            words([row[7] for row in segments]),
            column(sequences_coded, 0),
            column(sequences_coded, 1),
            column(sequences_coded, 2),
            column(pairs, 0),
            column(pairs, 1),
            regions,
        )

    def __len__(self) -> int:
        return len(self.gene)

    def row_of(self, node: int) -> int | None:
        """Return the row of a base gene node (``None`` for a node without facts)."""
        a, b = _range(self.gene, node)
        return a if a < b else None

    def facts(self, row: int) -> Any:
        """Return the facts of the gene of a row (:py:class:`idtrack.graph.genes.GeneFacts`)."""
        from idtrack.graph.genes import GeneFacts

        regions = self.regions
        a, b = _range(self.seg_gene, row)
        reference: dict[int, set] = {}
        spans = []
        carried: dict[int, set] = {}
        stands: dict[int, set] = {}
        masks = _words_to_masks(self.seg_mask[a:b]) if b > a else []
        for j in range(a, b):
            kind = int(self.seg_kind[j])
            assembly = int(self.seg_assembly[j])
            region = regions[int(self.seg_region[j])]
            start, end, strand = int(self.seg_start[j]), int(self.seg_end[j]), int(self.seg_strand[j])
            if kind == _SPAN:
                segment = (region, start, end, strand)
                reference.setdefault(assembly, set()).add(segment)
                spans.append((assembly, segment, masks[j - a]))
            elif kind == _CARRIED:
                carried.setdefault(assembly, set()).add((region, start, end, strand))
            else:
                stands.setdefault(assembly, set()).add((region, start, end))
        c, d = _range(self.seq_gene, row)
        named: dict[int, set[str]] = {_SEQUENCES: set(), _REGION_SEQUENCES: set()}
        for j in range(c, d):
            named[int(self.seq_kind[j])].add(regions[int(self.seq_name[j])])
        flags = int(self.flags[row])
        outside = _words_to_masks(self.outside[row : row + 1])[0]
        return GeneFacts(
            {assembly: tuple(sorted(found)) for assembly, found in reference.items()},
            bool(outside),
            bool(flags & _PLACED),
            tuple(sorted(spans)),
            _words_to_masks(self.alive[row : row + 1])[0],
            outside,
            frozenset(named[_SEQUENCES]) if flags & _HAS_SEQUENCES else None,
            {assembly: tuple(sorted(found)) for assembly, found in carried.items()},
            {assembly: tuple(sorted(found)) for assembly, found in stands.items()},
            frozenset(named[_REGION_SEQUENCES]) if flags & _HAS_REGION_SEQUENCES else None,
        )

    def joined(self, row: int) -> list[int]:
        """Return the rows of the genes Ensembl's history joins to the gene of a row."""
        a, b = _range(self.join_a, row)
        c, d = _range(self.join_b_sorted, row)
        return [*self.join_b[a:b].tolist(), *self.join_a[self.join_by_b[c:d]].tolist()]

    def digest_bytes(self) -> bytes:
        """Return the content of the table as bytes, for a graph's content digest."""
        parts = [
            self.gene, self.alive, self.outside, self.flags, self.seg_gene, self.seg_kind, self.seg_assembly,
            self.seg_region, self.seg_start, self.seg_end, self.seg_strand, self.seg_mask, self.seq_gene,
            self.seq_kind, self.seq_name, self.join_a, self.join_b,
        ]  # fmt: skip
        return b"".join(np.ascontiguousarray(a).tobytes() for a in parts) + "\x00".join(self.regions).encode()


def _row_of_stable_id(table: _GeneFacts, store: _Store, stable_id: Any) -> int | None:
    """Return the row of a gene stable id in a table of facts (``None`` for an id without one)."""
    try:
        node = store.index.get(stable_id)
    except TypeError:  # not a string
        return None
    return None if node is None else table.row_of(node)


class _FactsOfIds(Mapping):
    """``{gene stable id: GeneFacts}`` read from a table of facts, one id at a time, behind a bounded cache."""

    def __init__(self, table: _GeneFacts, store: _Store, size: int):
        self._table, self._store = table, store
        self._facts = functools.lru_cache(maxsize=size)(table.facts)

    def _row(self, stable_id: Any) -> int | None:
        return _row_of_stable_id(self._table, self._store, stable_id)

    def __getitem__(self, stable_id: Any) -> Any:
        row = self._row(stable_id)
        if row is None:
            raise KeyError(stable_id)
        return self._facts(row)

    def __contains__(self, stable_id: Any) -> bool:
        return self._row(stable_id) is not None

    def __iter__(self) -> Iterator[str]:
        names = self._store.names
        return (names[node] for node in self._table.gene.tolist())

    def __len__(self) -> int:
        return len(self._table)


class _JoinedOfIds(Mapping):
    """``{gene stable id: the stable ids Ensembl's history joins to it}`` read from a table of facts; ids with some."""

    def __init__(self, table: _GeneFacts, store: _Store):
        self._table, self._store = table, store

    def __getitem__(self, stable_id: Any) -> frozenset[str]:
        row = _row_of_stable_id(self._table, self._store, stable_id)
        partners = [] if row is None else self._table.joined(row)
        if not partners:
            raise KeyError(stable_id)
        names, genes = self._store.names, self._table.gene
        return frozenset(names[int(genes[other])] for other in partners)

    def __iter__(self) -> Iterator[str]:
        table, names = self._table, self._store.names
        rows = np.unique(np.concatenate([table.join_a, table.join_b])) if len(table.join_a) else np.zeros(0, np.int32)
        return (names[int(table.gene[row])] for row in rows.tolist())

    def __len__(self) -> int:
        table = self._table
        return len(np.unique(np.concatenate([table.join_a, table.join_b]))) if len(table.join_a) else 0


class _PlaceIndex:
    """The places of the genes and those carried onto later assemblies, sorted by where they lie (derived at load).

    Rows of :py:attr:`_Store.places` and :py:attr:`_Store.carried` ordered by (assembly, region name, strand, start,
    end), for the look-ups of a gene at a place (:py:meth:`idtrack.TheGraph.genes_at_place`,
    :py:meth:`idtrack.TheGraph.genes_overlapping`). Built from the two tables it was made of, which it keeps to be told
    apart from tables that replaced them.
    """

    def __init__(self, places: _Places, carried: _Places):
        self.places, self.carried = places, carried
        regions = sorted(set(places.regions) | set(carried.regions))
        self.region_code = {name: i for i, name in enumerate(regions)}
        parts = []
        for table_code, table in ((0, places), (1, carried)):
            recode = np.asarray([self.region_code[name] for name in table.regions], dtype=np.int64)
            parts.append(
                (
                    table.assembly.astype(np.int64),
                    recode[table.region] if len(table) else np.zeros(0, dtype=np.int64),
                    table.strand.astype(np.int64),
                    table.start,
                    table.end,
                    np.full(len(table), table_code, dtype=np.int8),
                    np.arange(len(table), dtype=np.int32),
                )
            )
        assembly, region, strand, start, end, source, row = (np.concatenate(c) for c in zip(*parts))
        self.width = max(1, len(regions)) * 3
        block = (assembly * self.width + region * 3 + (strand + 1)).astype(np.int64)
        order = np.lexsort((end, start, block))
        self.block, self.start, self.end = block[order], start[order], end[order]
        self.table, self.row = source[order], row[order]
        # the furthest end of the places of a block up to each row, for the places that overlap a range
        offset = np.searchsorted(np.unique(self.block), self.block) if len(self.block) else self.block
        span = int(self.end.max()) + 1 if len(self.end) else 1
        self.reach = np.maximum.accumulate(offset * span + self.end) - offset * span if len(self.end) else self.end

    def of(self, places: _Places, carried: _Places) -> bool:
        """Tell whether the index was made of these tables."""
        return self.places is places and self.carried is carried

    def _block(self, assembly: int, region: str, strand: int) -> tuple[int, int]:
        code = self.region_code.get(region)
        if code is None or strand not in (1, -1):
            return 0, 0
        key = np.int64(int(assembly) * self.width + code * 3 + (strand + 1))
        return int(self.block.searchsorted(key, "left")), int(self.block.searchsorted(key, "right"))

    def _nodes(self, rows: Iterable[int], release: int) -> list[int]:
        found = set()
        for j in rows:
            table = self.places if self.table[j] == 0 else self.carried
            row = int(self.row[j])
            if _row_has(table.masks, row, release):
                found.add(int(table.node[row]))
        return sorted(found)

    def identical(self, assembly: int, region: str, strand: int, start: int, end: int, release: int) -> list[int]:
        """Return the nodes with a place, or a carried place, at exactly these bases that holds the release."""
        a, b = self._block(assembly, region, strand)
        if a == b:
            return []
        c = a + int(self.start[a:b].searchsorted(np.int64(start), "left"))
        d = a + int(self.start[a:b].searchsorted(np.int64(start), "right"))
        e = c + int(self.end[c:d].searchsorted(np.int64(end), "left"))
        f = c + int(self.end[c:d].searchsorted(np.int64(end), "right"))
        return self._nodes(range(e, f), release)

    def overlapping(self, assembly: int, region: str, strand: int, start: int, end: int, release: int) -> list[int]:
        """Return the nodes with a place, or a carried place, that shares a base with these on the strand at the release."""
        a, b = self._block(assembly, region, strand)
        if a == b or start > end:
            return []
        last = a + int(self.start[a:b].searchsorted(np.int64(end), "right"))
        first = a + int(self.reach[a:last].searchsorted(np.int64(start), "left"))
        return self._nodes((j for j in range(first, last) if self.end[j] >= start), release)


def _backbone_type() -> str:
    return ids.GENE


def _derived_node_attributes(name: str, node_type: Any) -> dict:
    """Return the attributes that follow from a node's name and type."""
    if _has_id_and_version(node_type) and ids.is_versioned_name(name):
        base, version = ids.split(name)
        return {ids.NODE_TYPE_KEY: node_type, "ID": base, "Version": version}
    return {ids.NODE_TYPE_KEY: node_type}


def _connection_or_none(value: Any) -> Connection | None:
    """Return the connection of a ``{database: {assembly: releases}}`` value, or ``None`` if it is not one."""
    if not isinstance(value, Mapping):
        return None
    try:
        for per_database in value.values():
            if not isinstance(per_database, Mapping):
                return None
        return Connection.of_dict(value)
    except (TypeError, ValueError):
        return None


def _masks_to_words(masks: list[int]) -> np.ndarray:
    """Return release bit masks as rows of 64-bit words (lowest word first), as a graph file stores them."""
    words = max(1, max((mask.bit_length() for mask in masks), default=1) + 63 >> 6)
    rows = np.zeros((len(masks), words), dtype=np.uint64)
    for row, mask in enumerate(masks):
        for word in range(words):
            rows[row, word] = (mask >> (64 * word)) & 0xFFFFFFFFFFFFFFFF
    return rows


def _words_to_masks(rows: np.ndarray) -> list[int]:
    """Return the release bit masks stored as rows of 64-bit words."""
    if rows.ndim == 2 and rows.shape[1] == 1:
        return rows[:, 0].tolist()
    if rows.ndim == 2 and rows.shape[1] == 2:  # releases up to 127: every graph of today's Ensembl
        return (rows[:, 0].astype(object) | (rows[:, 1].astype(object) << 64)).tolist()
    return [sum(int(word) << (64 * position) for position, word in enumerate(row)) for row in rows.tolist()]


def _to_json(value: Any) -> Any:
    """Turn graph attributes into JSON values (sets become sorted lists, integer keys become strings)."""
    if isinstance(value, Mapping):
        return {str(k): _to_json(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(_to_json(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_to_json(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    return value
