"""The identifier graph of one organism (:py:class:`TheGraph`): typed accessors over its store, and its file."""

import functools
import io
import itertools
import json
import logging
import math
import os
import zipfile
import zlib
from collections.abc import Collection, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import networkx as nx
import numpy as np

from idtrack import ids, organisms
from idtrack._atomic import replacing
from idtrack.errors import (
    GraphFileError,
    GraphMismatchError,
    InputError,
    IntegrityError,
    InvalidArgumentError,
    UnknownIdentifierError,
    UnknownReleaseError,
)
from idtrack.graph import derive
from idtrack.graph import genes as genes_rule
from idtrack.graph.names import NameResolution
from idtrack.graph.record import GRAPH_FORMAT_VERSION, GraphRecord
from idtrack.graph.store import (
    _NAME_SEPARATOR,
    _AuthorityLinks,
    _connection_or_none,
    _EventGroups,
    _FactsOfIds,
    _GeneFacts,
    _JoinedOfIds,
    _KeyHolders,
    _KeyLabels,
    _LinkMarks,
    _masks_to_words,
    _Meanings,
    _PartEvents,
    _PartHolders,
    _Places,
    _row_has,
    _Store,
    _to_json,
    _words_to_masks,
)
from idtrack.graph.types import (
    _INF,
    _KIND_HISTORY,
    _KIND_OTHER,
    _KIND_XREF,
    _NO_RELEASES,
    AssemblyException,
    AuthorityLink,
    Connection,
    Event,
    HistoryEdge,
    Holder,
    Meaning,
    Place,
    RecordKey,
    ReleaseSet,
    _assembly_label,
    _is_release,
    served_mask,
    serving_line,
)
from idtrack.results import AUTHORITY_RELATIONS, PLACE_CLASSES
from idtrack.settings import GraphSettings, check_graph_settings

#: The steps of name resolution that are tried on names and then on synonyms, in this order.
_NETWORKX_VIEWS = (
    "nodes",
    "adj",
    "succ",
    "pred",
    "edges",
    "out_edges",
    "in_edges",
    "degree",
    "out_degree",
    "in_degree",
)


# What a user can do about a graph file that cannot be used, named by what the public calls offer.
_REBUILD_HINT = (
    "To build the graph again: call `API.build(..., rebuild=True)` or "
    "`GraphMaker.get_graph(create_even_if_exist=True)`, which replace the file."
)


def _stable_id(name: str) -> str:
    """Return the stable id of an Ensembl node name ``<id>.<version>`` (a name without a version is its own)."""
    return ids.split(name)[0] if ids.is_versioned_name(name) else name


class _NodeMap(Mapping):
    """The node dictionary of a frozen graph: ``{name: attributes}``, computed per node.

    Its nodes are those of the graph's network: the Ensembl ids and the external ids that carry a link; an external node
    that carries no link (the key of a record that only the tables of the graph's evidence name,
    :py:meth:`idtrack.graph.store._Store.identifiers`) is none of them.
    """

    def __init__(self, store: _Store, attributes):
        self._store = store
        self._attributes = attributes

    def __getitem__(self, name):
        return self._attributes(name)

    def __contains__(self, name) -> bool:
        try:
            number = self._store.index.get(name)
        except TypeError:
            return False
        return number is not None and self._store.is_identifier(number)

    def __iter__(self) -> Iterator[str]:
        names = self._store.names
        return (names[i] for i in np.flatnonzero(self._store.identifiers()).tolist())

    def __len__(self) -> int:
        return int(np.count_nonzero(self._store.identifiers()))


class _AdjacencyMap(Mapping):
    """The adjacency dictionary of a frozen graph: ``{node: {neighbour: {key: attributes}}}``, computed per node."""

    def __init__(self, store: _Store, adjacency):
        self._store = store
        self._adjacency = adjacency

    def __getitem__(self, name):
        return self._adjacency(name)

    def __contains__(self, name) -> bool:
        try:
            number = self._store.index.get(name)
        except TypeError:
            return False
        return number is not None and self._store.is_identifier(number)

    def __iter__(self) -> Iterator[str]:
        names = self._store.names
        return (names[i] for i in np.flatnonzero(self._store.identifiers()).tolist())

    def __len__(self) -> int:
        return int(np.count_nonzero(self._store.identifiers()))


# A member of the graph file is deflated when that makes it at most this fraction of its size; arrays of hashes barely
# compress, and inflating them would only cost time at every load.
_DEFLATE_WHEN_AT_MOST = 0.9
# Members are inflated in this many threads at most (zlib releases the GIL), so that the deflated file loads as fast
# as the same arrays stored.
_READ_THREADS = 8


def _write_arrays(path: str, arrays: Mapping[str, Any]) -> None:
    """Write *arrays* as a ``.npz`` file, each member deflated where that pays and stored otherwise.

    The file is what ``np.savez`` writes (a zip of ``.npy`` members, read by ``np.load``); a member is deflated when that
    makes it at most :py:data:`_DEFLATE_WHEN_AT_MOST` of its size.
    """
    with zipfile.ZipFile(path, "w", allowZip64=True) as archive:
        for name, array in arrays.items():
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.asanyarray(array), allow_pickle=False)
            raw = buffer.getvalue()
            deflated = len(zlib.compress(raw, 6)) <= _DEFLATE_WHEN_AT_MOST * len(raw)
            method = zipfile.ZIP_DEFLATED if deflated else zipfile.ZIP_STORED
            archive.writestr(zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0)), raw, compress_type=method)


def _read_arrays(path: str) -> dict[str, np.ndarray]:
    """Read every member of a ``.npz`` file written by :py:func:`_write_arrays`, inflating the members in threads."""
    with zipfile.ZipFile(path) as archive:
        members = sorted(archive.infolist(), key=lambda info: -info.file_size)

        def read(info: zipfile.ZipInfo) -> tuple[str, np.ndarray]:
            data = archive.read(info.filename)
            return info.filename.removesuffix(".npy"), np.lib.format.read_array(io.BytesIO(data), allow_pickle=False)

        try:
            available = len(os.sched_getaffinity(0))
        except AttributeError:  # not on Linux
            available = os.cpu_count() or 1
        threads = max(1, min(_READ_THREADS, available, len(members)))
        if threads == 1:
            return dict(map(read, members))
        with ThreadPoolExecutor(threads) as pool:
            return dict(pool.map(read, members))


class TheGraph(NameResolution, nx.MultiDiGraph):
    """The identifier graph of one organism: Ensembl gene history plus cross-references, with typed accessors.

    Nodes are identifiers: versioned Ensembl genes (the *backbone*, with ``<id>.Void`` and ``<id>.Retired`` marking
    births and retirements), versionless base gene ids, transcripts, translations and identifiers of external
    databases. Two families of edges exist. *History edges* connect backbone genes and carry the release pair of the
    event and Ensembl's mapping score. *Cross-reference edges* (external id to Ensembl id, base id to versioned gene,
    transcript to gene, translation to transcript) carry a :py:class:`Connection`: the releases in which each
    database links the two nodes on each assembly.

    The class is built by :py:class:`idtrack.GraphMaker` and read by :py:class:`idtrack.engine.Track`. A graph
    has two states. While it is being made it is an ordinary :py:class:`networkx.MultiDiGraph`. :py:meth:`freeze`
    (called by the first use of any accessor) turns the content into compact arrays: node names and types, edge
    arrays, and a small table of distinct connections whose release sets are bit masks. A frozen graph cannot be
    changed, is what :py:meth:`save` writes and :py:meth:`load` reads back in seconds without network access, and
    answers every question per node on demand behind bounded caches, so that nothing derived from the graph can be
    stale. Beside the edges it holds the tables of its evidence, each a set of sorted arrays read by binary search:
    the fork and merge groups of the gene events, the events of transcripts and translations, who holds each part at
    each release, the records of other databases with their holders and the labels on their rows, the meanings of a
    label, the naming authorities' statements, the facts of every gene, and the index of places
    (:py:meth:`gene_events`, :py:meth:`holders_of_part`, :py:meth:`keys_of`, :py:meth:`record_of_label`,
    :py:meth:`meanings`, :py:meth:`genes_at_place` ...). No question builds a table over all nodes.

    The networkx reading interface (``g.nodes[n]``, ``g.neighbors(n)``, ``g.get_edge_data(u, v)``, ``g[u][v][k]``)
    keeps working on a frozen graph; the accessors of this class (:py:meth:`history_edges`, :py:meth:`xref_edges`,
    :py:meth:`active_ranges`, :py:meth:`combined`, :py:meth:`resolve_name` ...) are the faster way to read it.
    """

    #: How the graph caches what it computes per node, and its hyper-connectivity threshold (per graph: a graph
    #: loaded with other settings gets its own, :py:meth:`load`).
    graph_settings: GraphSettings = GraphSettings()

    def __init__(self, *args, **kwargs):
        """Create an empty, mutable graph; arguments are those of :py:class:`networkx.MultiDiGraph`.

        Args:
            args (Any): Positional arguments accepted by :py:meth:`networkx.MultiDiGraph.__init__`.
            kwargs (Any): Keyword arguments accepted by :py:meth:`networkx.MultiDiGraph.__init__`; they become graph
                attributes (``organism``, ``assembly``, ``confident_for_release`` ...) of a graph made in
                memory; a built or loaded graph has its :py:attr:`record` instead.
        """
        self._store: _Store | None = None
        self._record: GraphRecord | None = None
        self._reverse_view = False
        self.log = logging.getLogger(__name__)
        self.available_forms = None
        super().__init__(*args, **kwargs)

    # ------------------------------------------------------------------ state

    def _refuse_if_frozen(self) -> None:
        if self.__dict__.get("_store") is not None:
            raise nx.NetworkXError(
                "This graph is frozen and cannot be changed: everything derived from it would be stale. Change a "
                "graph before its first use, or build a new one."
            )

    def add_node(self, node_for_adding, **attr):
        """Add a node (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().add_node(node_for_adding, **attr)

    def add_nodes_from(self, nodes_for_adding, **attr):
        """Add nodes (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().add_nodes_from(nodes_for_adding, **attr)

    def remove_node(self, n):
        """Remove a node (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().remove_node(n)

    def remove_nodes_from(self, nodes):
        """Remove nodes (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().remove_nodes_from(nodes)

    def add_edge(self, u_for_edge, v_for_edge, key=None, **attr):
        """Add an edge (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().add_edge(u_for_edge, v_for_edge, key, **attr)

    def add_edges_from(self, ebunch_to_add, **attr):
        """Add edges (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().add_edges_from(ebunch_to_add, **attr)

    def remove_edge(self, u, v, key=None):
        """Remove an edge (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().remove_edge(u, v, key)

    def remove_edges_from(self, ebunch):
        """Remove edges (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().remove_edges_from(ebunch)

    def clear(self):
        """Remove everything (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().clear()

    def clear_edges(self):
        """Remove all edges (only while the graph is not frozen)."""
        self._refuse_if_frozen()
        return super().clear_edges()

    def freeze(self) -> "TheGraph":
        """Turn the graph into its compact, read-only form (idempotent).

        Node names, node types and edges are moved into arrays, release sets become interned
        :py:class:`ReleaseSet` objects inside interned :py:class:`Connection` objects, and the networkx dictionaries
        are replaced by read-only views over the arrays. From then on the graph cannot be changed and all accessors
        and derived values are available.

        Returns:
            TheGraph: The graph itself.

        Raises:
            ValueError: If node names are not strings or edge keys are not integers.
        """
        if self.__dict__.get("_store") is None:
            if self.__dict__.get("_graph") is not None and self.__dict__.get("_graph") is not self:
                raise nx.NetworkXError("A view of another graph cannot be frozen; freeze the graph itself.")
            self._install(_Store.from_networkx(self))
        return self

    def _install(self, store: _Store) -> None:
        """Make ``store`` the content of this graph and set up the per-node caches."""
        self._store = store
        index = store.index
        size = self.graph_settings.cache_sizes

        @functools.lru_cache(maxsize=size["node"])
        def node_attributes(name: str) -> dict:
            return store.node_attributes(index[name])

        @functools.lru_cache(maxsize=size["adjacency"])
        def successors(name: str) -> dict:
            return store.adjacency(index[name], False)

        @functools.lru_cache(maxsize=size["adjacency"])
        def predecessors(name: str) -> dict:
            return store.adjacency(index[name], True)

        @functools.lru_cache(maxsize=size["edges"])
        def history(name: str, reverse: bool) -> tuple:
            return store.history_edges(index[name], reverse)

        @functools.lru_cache(maxsize=size["edges"])
        def xref(name: str, reverse: bool) -> tuple:
            return store.xref_edges(index[name], reverse)

        @functools.lru_cache(maxsize=size["summary"])
        def combined(name: str, family: str) -> dict:
            return self._combined_uncached(name, family)

        @functools.lru_cache(maxsize=size["summary"])
        def ranges(name: str) -> list:
            return self._active_ranges_uncached(name)

        @functools.lru_cache(maxsize=size["summary"])
        def active(name: str) -> ReleaseSet:
            return self._active_releases_uncached(name)

        @functools.lru_cache(maxsize=size["trios"])
        def trios(name: str) -> frozenset:
            return self._trios_uncached(name)

        self._c_node, self._c_succ, self._c_pred = node_attributes, successors, predecessors
        self._c_history, self._c_xref = history, xref
        self._c_combined = combined
        self._c_ranges, self._c_active, self._c_trios = ranges, active, trios
        # What a string means at a release: asked twice per conversion (for the report and by the engine).
        self._c_readings = functools.lru_cache(maxsize=size["names"])(self._readings_uncached)
        # What every resolution asks for: the identifiers that are written in more than one way, the last release.
        self._c_respelled, self._c_respelled_lower = store.respelled()
        self._c_last: int | None = None
        self._c_line: dict[int, ReleaseSet] | None = None

        self._node = _NodeMap(store, node_attributes)
        self._adj = _AdjacencyMap(store, successors)  # sets `_succ` as well
        self._pred = _AdjacencyMap(store, predecessors)
        for cached_view in (*_NETWORKX_VIEWS, "rev"):
            self.__dict__.pop(cached_view, None)

    def _frozen(self) -> _Store:
        """Return the store, freezing the graph first if needed."""
        store = self.__dict__.get("_store")
        if store is None:
            self.freeze()
            store = self._store
        if store is None:
            raise nx.NetworkXError("The graph could not be frozen.")
        return store

    def __getstate__(self):
        """Leave the per-node caches out of pickles and copies (they are rebuilt on demand)."""
        state = self.__dict__.copy()
        if state.get("_store") is not None:
            for name in list(state):
                if name.startswith("_c_") or name in ("_node", "_adj", "_succ", "_pred", "rev"):
                    del state[name]
            for cached_view in _NETWORKX_VIEWS:
                state.pop(cached_view, None)
        return state

    def __setstate__(self, state):
        """Restore a pickled graph; a frozen one gets fresh caches."""
        store = state.get("_store")
        self.__dict__.update(state)
        self.__dict__.setdefault("_store", None)
        self.__dict__.setdefault("_reverse_view", False)
        if store is not None:
            self._install(store)

    def calculate_caches(self) -> None:
        """Freeze the graph and compute the few graph-wide tables that are not stored with it.

        Nothing per node is precomputed: the per-node values (:py:meth:`combined`, :py:meth:`active_ranges`,
        :py:meth:`trios`) are computed when asked for and kept in bounded caches. The graph-wide tables
        (:py:attr:`hyperconnective_nodes`, the lists of databases and assemblies, the name indices) come with a
        loaded graph; for a graph made in memory they are computed here.
        """
        store = self._frozen()
        if store.lower_hash is None:
            store.build_name_indices()
        _ = self.hyperconnective_nodes
        _ = self.available_external_databases
        _ = self.available_assemblies
        _ = self.available_external_databases_assembly

    # ------------------------------------------------------------------ graph-level values

    @property
    def record(self) -> GraphRecord | None:
        """What the graph is and what built it (:py:class:`idtrack.graph.GraphRecord`; ``None`` in memory)."""
        return self.__dict__.get("_record")

    @property
    def organism(self) -> str | None:
        """The organism of the graph (``None`` for a graph made in memory without one)."""
        record = self.record
        return record.organism if record is not None else self.graph.get("organism")

    @property
    def primary_assembly(self) -> int | None:
        """The assembly of the snapshot release (``None`` for a graph made in memory without one)."""
        record = self.record
        if record is not None:
            return record.primary_assembly
        found = self.graph.get("genome_assembly")
        return None if found is None else int(found)

    def _primary(self) -> int:
        """Return the primary assembly, which this needs (a graph made in memory may have none).

        Raises:
            IntegrityError: If the graph has no primary assembly.
        """
        assembly = self.primary_assembly
        if assembly is None:
            raise IntegrityError("The graph has no primary assembly (a graph made in memory without one).")
        return assembly

    @property
    def releases(self) -> tuple[int, ...]:
        """The Ensembl releases the graph covers, ascending."""
        record = self.record
        if record is not None:
            return record.releases
        return tuple(sorted(int(r) for r in self.graph["confident_for_release"]))

    @property
    def first_release(self) -> int:
        """The first release the graph covers."""
        return self.releases[0]

    @property
    def snapshot_release(self) -> int:
        """The last release the graph covers."""
        return self.releases[-1]

    @property
    def label_databases(self) -> frozenset[str]:
        """The external databases whose ids are labels (display names, symbols) rather than accessions."""
        record = self.record
        if record is not None:
            return frozenset(record.label_names.values())
        return frozenset(self.graph.get("label_databases", ()))

    @property
    def label_names(self) -> dict[str, str]:
        """The name of each database's label rows in the graph, by Ensembl's database name.

        Ensembl names a database's label rows by its display name, which changed over the releases for some databases;
        the graph gives them one name, read from Ensembl's tables of its releases
        (:py:func:`idtrack.build.database_manager.label_names_of_databases`). Empty for a graph made in memory.
        """
        record = self.record
        return dict(record.label_names) if record is not None else dict(self.graph.get("label_names", {}))

    @property
    def authority_databases(self) -> frozenset[str]:
        """The databases of a name authority of the graph's organism.

        The organism's symbol databases (:py:data:`idtrack.organisms.SYMBOL_DATABASES`: HGNC, MGI, VGNC) and NCBI's
        official symbols, the label rows of NCBI Gene's database (:py:data:`idtrack.organisms.NCBI_GENE_DATABASE`) by
        the name the graph gives them (:py:attr:`label_names`).
        """
        found = set(organisms.SYMBOL_DATABASES.get(self.organism or "", ()))
        ncbi = self.label_names.get(organisms.NCBI_GENE_DATABASE)
        if ncbi is not None:
            found.add(ncbi)
        return frozenset(found)

    @property
    def renamed_databases(self) -> dict[str, str]:
        """Names that Ensembl gives a database's labels at some release and the graph does not, with the graph's name."""
        record = self.record
        if record is not None:
            return dict(record.renamed_databases)
        return dict(self.graph.get("renamed_databases", {}))

    @property
    def misplaced_external_entries(self) -> tuple[str, ...]:
        """External ids that the build left out because they are Ensembl ids (an Ensembl node or a gene's base id)."""
        record = self.record
        if record is not None:
            return record.misplaced_external_entries
        return tuple(sorted(self.graph.get("misplaced_external_entry", ())))

    @property
    def entries_of_several_genes(self) -> frozenset[str]:
        """Entries (lower case) the build left out because Ensembl gives them to several genes."""
        record = self.record
        return frozenset(record.entries_of_several_genes) if record is not None else frozenset()

    @property
    def all_external(self) -> bool:
        """Whether the graph holds every external database of Ensembl, not only the selected ones."""
        record = self.record
        return record.all_external if record is not None else bool(self.graph.get("all_external", False))

    @property
    def assembly_releases(self) -> dict[int, tuple[int, ...]]:
        """The releases in which each genome assembly occurs on the cross-reference edges of the graph.

        Returns:
            dict[int, tuple[int, ...]]: ``{assembly: releases}``, ascending. For human this includes GRCh37 at the
            releases after GRCh38 took over (Ensembl maintains it in parallel); see :py:attr:`serving_assembly` for
            the assembly that serves each release in the backbone.
        """
        return self._global("assembly_releases", self._compute_assembly_releases)

    def _compute_assembly_releases(self) -> dict[int, tuple[int, ...]]:
        _src, _dst, ref, connections = self._xref_arrays()
        masks: dict[int, int] = {}
        for code in np.unique(ref).tolist():
            for _database, assembly, releases in connections[code].items:
                masks[assembly] = masks.get(assembly, 0) | releases.mask
        return {assembly: tuple(sorted(ReleaseSet.from_mask(mask))) for assembly, mask in sorted(masks.items())}

    @property
    def serving_assembly(self) -> dict[int, int]:
        """The genome assembly that serves each release in the backbone of the graph.

        A built graph records it: the primary assembly where it has the release, otherwise the organism's preferred
        assembly among those that have it. For a graph made in memory it is derived from the edges in the same way,
        with the order of the organism table (:py:attr:`idtrack.organisms.ORGANISM_TABLE`).

        Returns:
            dict[int, int]: ``{release: assembly}`` for the releases that some assembly has.
        """
        record = self.record
        if record is not None:
            return record.serving_assembly
        recorded = self.graph.get("backbone_assembly")
        if recorded:
            return recorded
        return self._global("backbone_assembly", self._compute_serving_assembly)

    def _compute_serving_assembly(self) -> dict[int, int]:
        primary = self.primary_assembly
        table = organisms.ORGANISM_TABLE.get(self.organism or "", {})
        result: dict[int, int] = {}
        for assembly, releases in self.assembly_releases.items():
            rank = (assembly != primary, table.get(assembly, {}).get("Priority", math.inf), assembly)
            for release in releases:
                have = result.get(release)
                if have is None or rank < (have != primary, table.get(have, {}).get("Priority", math.inf), have):
                    result[release] = assembly
        return dict(sorted(result.items()))

    @property
    def serving_line(self) -> dict[int, ReleaseSet]:
        """The releases that each genome assembly serves in the backbone (:py:func:`serving_line`).

        Returns:
            dict[int, ReleaseSet]: ``{assembly: releases}``: :py:attr:`serving_assembly` read the other way round.
            A link of the graph counts at a release only on the assembly that has the release here
            (:py:func:`idtrack.graph.served_mask`).
        """
        store = self._frozen()
        line = store.globals.get("serving_line")
        if line is None:  # the recorded assignment read the other way round: kept, not announced as a computation
            line = store.globals["serving_line"] = serving_line(self.serving_assembly)
        return line

    @property
    def rev(self) -> "TheGraph":
        """A read-only view of the graph with every edge reversed (no copy).

        The view shares the arrays and the per-node caches of the graph; ``rev.neighbors(n)`` are the predecessors
        of ``n``. The typed accessors of the view (:py:meth:`history_edges`, :py:meth:`xref_edges`) are reversed as
        well; everything that describes a node (:py:meth:`active_ranges`, :py:meth:`combined` ...) is that of the
        graph itself.

        Returns:
            TheGraph: The reversed view (itself frozen).
        """
        found = self.__dict__.get("rev")
        if found is None:
            self._frozen()
            found = self.reverse(copy=False)
            for name, value in self.__dict__.items():
                if name.startswith("_c_") or name in ("_store", "_record", "available_forms"):
                    found.__dict__[name] = value
            found.__dict__["_reverse_view"] = not self._reverse_view
            found.__dict__["rev"] = self
            self.__dict__["rev"] = found
        return found

    def _global(self, name: str, compute):
        store = self._frozen()
        if name not in store.globals:
            self.log.info(f"Graph-wide table being calculated: {name}")
            store.globals[name] = compute()
        return store.globals[name]

    def _xref_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Connection]]:
        """Return source, target and connection number of every key-0 edge that carries a connection."""
        store = self._frozen()
        chosen = np.flatnonzero((store.e_kind == _KIND_XREF) & (store.e_key == 0))
        src, dst, ref = store.e_src[chosen], store.e_dst[chosen], store.e_ref[chosen].astype(np.int64)
        connections = list(store.connections)
        extra = np.flatnonzero((store.e_kind == _KIND_OTHER) & (store.e_key == 0))
        if len(extra):
            more_src, more_dst, more_ref = [], [], []
            for edge in extra.tolist():
                connection = _connection_or_none(store.other_attributes[int(store.e_ref[edge])].get(ids.CONNECTION_KEY))
                if connection is not None:
                    more_src.append(int(store.e_src[edge]))
                    more_dst.append(int(store.e_dst[edge]))
                    more_ref.append(len(connections))
                    connections.append(connection)
            src = np.concatenate([src, np.asarray(more_src, dtype=src.dtype)])
            dst = np.concatenate([dst, np.asarray(more_dst, dtype=dst.dtype)])
            ref = np.concatenate([ref, np.asarray(more_ref, dtype=np.int64)])
        cross = store.ntype[src] != store.ntype[dst]
        return src[cross], dst[cross], ref[cross], connections

    @property
    def shared_external_ids(self) -> dict[str, int]:
        """External identifiers that several genes carry at the same time, with the largest number of such genes.

        For every external id that is linked to two or more different genes in some release:
        :py:meth:`genes_linked_at_once`. The table is computed when a graph is built and stored with it;
        :py:attr:`hyperconnective_nodes` is its part above :py:attr:`idtrack.settings.GraphSettings.hyperconnective_threshold`.

        Returns:
            dict[str, int]: ``{external node: largest number of genes linked in one release}``, numbers from 2.
        """
        return self._global("shared_external_ids", self._compute_shared_external_ids)

    def _compute_shared_external_ids(self) -> dict[str, int]:
        store = self._frozen()
        if store.external_code < 0:
            return {}
        degree = np.diff(store.out_ptr)  # an id cannot link more genes at once than it has edges
        candidates = np.flatnonzero((store.ntype == store.external_code) & (degree > 1))
        result: dict[str, int] = {}
        for i in candidates.tolist():
            name = store.names[i]
            count = self.genes_linked_at_once(name)
            if count > 1:
                result[name] = count
        return result

    @property
    def hyperconnective_nodes(self) -> dict[str, int]:
        """External identifiers that more genes share than an identity can, with that number of genes.

        An external id is hyper-connective when, in a single Ensembl release, it is linked to more than
        :py:attr:`idtrack.settings.GraphSettings.hyperconnective_threshold` different genes
        (:py:meth:`genes_linked_at_once`: genes by stable id, whatever their versions; a transcript or a translation
        counts as its gene). Such ids are names of gene families and accessions shared by paralogues (RFAM families,
        ``U6``, ``5S_rRNA``, snoRNA names): they say what kind of gene something is, not which gene. Following them in
        a synonym search multiplies the candidates and bridges unrelated genes, so the search does not follow them.
        A label (an id of one of :py:attr:`label_databases`: a display name, a symbol) is a family name too when it
        named more genes than that over all its releases (:py:attr:`label_families`, genes as :py:meth:`count_genes`
        counts them: the ids of one locus over the releases are one gene, a copy outside the reference sequence adds
        none): Ensembl gives a snoRNA's family name to the copy it names at each release, a few at a time (mouse
        ``SCARNA15``: 9 genes over the releases, at most 5 at once), and such a name carried a retired id to copies at
        other loci.

        The count at once is per release, so the set does not grow with the number of releases in the graph: an id
        linked to many successive versions of one gene, or to a few genes that change over the years, is not
        hyper-connective, however many edges it has. The threshold was chosen by measurement against Ensembl's own
        data (pig: with 5, no kind of query is answered worse and 15 kinds better than with the earlier rule, more
        than 20 edges over all releases; with 10 or 20 the family ids shared by 6 to 20 genes become bridges and
        conversions of retired ids get worse). It is the threshold of the graph's settings
        (:py:attr:`idtrack.TheGraph.graph_settings`, given when a graph is loaded), read whenever this property is
        read, so another threshold needs no graph built again: load the file with other settings. Counting by stable id
        counts a gene's copies on alternative loci and patches as genes here (unlike :py:attr:`label_families`), on
        purpose (:py:meth:`genes_linked_at_once` says why).

        Returns:
            dict[str, int]: ``{external node: number of genes}`` for the hyper-connective nodes: the largest number of
            genes linked in one release, or, for a label that is a family name over its releases only, the number of
            genes it named over them.
        """
        store = self._frozen()
        threshold = self.graph_settings.hyperconnective_threshold
        cached = store.globals.get("_hyperconnective_nodes")
        if cached is None or cached[0] != threshold:
            found = {name: count for name, count in self.label_families.items() if count > threshold}
            found.update({name: count for name, count in self.shared_external_ids.items() if count > threshold})
            cached = (threshold, found)
            store.globals["_hyperconnective_nodes"] = cached
        return cached[1]

    @property
    def label_families(self) -> dict[str, int]:
        """Labels that named two or more genes over the graph's releases, with the number of those genes.

        A label is an id of one of :py:attr:`label_databases`; genes are those of the label's links in those databases
        over every release (a transcript or a translation counts as its gene), counted by :py:meth:`count_genes`. The
        table is computed when a graph is built and stored with it; :py:attr:`hyperconnective_nodes` takes the labels
        that named more genes than :py:attr:`idtrack.settings.GraphSettings.hyperconnective_threshold`.

        Returns:
            dict[str, int]: ``{external node: genes named over the releases}``, numbers from 2.
        """
        return self._global("label_families", self._compute_label_families)

    def _compute_label_families(self) -> dict[str, int]:
        store = self._frozen()
        labels = self.label_databases
        if store.external_code < 0 or not labels:
            return {}
        degree = np.diff(store.out_ptr)
        candidates = np.flatnonzero((store.ntype == store.external_code) & (degree > 1))
        result: dict[str, int] = {}
        for i in candidates.tolist():
            name = store.names[i]
            genes_named = self._gene_masks(name, labels)
            count = self.count_genes(genes_named) if len(genes_named) > 1 else len(genes_named)
            if count > 1:
                result[name] = count
        return result

    @property
    def repeated_regions(self) -> dict[int, tuple[tuple[str, int, int, str, int], ...]]:
        """The regions of the graph's organism that repeat another, per assembly (the pseudoautosomal regions of Y).

        :py:func:`idtrack.organisms.pseudoautosomal_repeats`; the one rule of a gene reads a place in such a region on
        the region it repeats (:py:mod:`idtrack.graph.genes`). Empty for a graph without an organism of the table.
        """
        found = self.__dict__.get("_c_repeats")
        if found is None:
            found = self.__dict__["_c_repeats"] = organisms.pseudoautosomal_repeats(self.organism)
        return found

    def count_genes(self, stable_ids: Collection[str], release: int | None = None) -> int:
        """Return how many genes some stable gene ids name (the one rule: :py:func:`idtrack.graph.genes.count_genes`).

        The ids are compared where the graph tells loci apart, in frames: at one release (ids that live then are one
        gene only where their places overlap then), on one assembly (ids whose places overlap, or that Ensembl's
        history carried one to the other where they follow one another, are one gene) and by the names of chromosomes
        across assemblies (:py:meth:`places`, their kinds). The count is the size of a set of ids told pairwise apart
        by some frame: one id of each locus of the frame that shows the most loci, extended by every id told apart from
        each id of the set so far, so that the evidence of several frames adds up. A copy that lies only outside the
        reference sequence (:py:meth:`non_reference_releases`) adds no gene. Ids that nothing tells apart are one gene.
        A graph made in memory holds no places: an id lives at the releases of its history (:py:meth:`active_releases`),
        and ids that live at one release are two genes. The facts of each id are read from the graph's table of gene
        facts when the id is counted (kept in a bounded cache); a graph made in memory makes them all at its first
        count.

        Args:
            stable_ids (Collection[str]): Stable gene ids, without version.
            release (int | None): Count at this release only: the loci of the ids that live at it and lie on the
                reference sequence there (an id that does not live at it adds none).

        Returns:
            int: The number of genes (0 for no id, at least 1 for some).
        """
        facts, joined = self._gene_fact_maps()
        return genes_rule.count_genes(stable_ids, facts, joined, release)

    def _gene_fact_maps(self) -> tuple[Mapping[str, genes_rule.GeneFacts], Mapping[str, Collection[str]]]:
        """Return ``{stable id: facts}`` and ``{stable id: the ids Ensembl's history joins}`` of every gene.

        Read from the graph's table of gene facts one id at a time (kept in a bounded cache); a graph made in memory,
        which has no such table, makes them from its places and history when first asked (``idtrack.graph.derive``).
        """
        store = self._frozen()
        if store.gene_facts is None:
            return self._global("_genes", lambda: derive.gene_fact_maps(self))
        found = self.__dict__.get("_c_fact_maps")
        if found is None or found[0] is not store.gene_facts:
            size = self.graph_settings.cache_sizes["summary"]
            found = (
                store.gene_facts,
                _FactsOfIds(store.gene_facts, store, size),
                _JoinedOfIds(store.gene_facts, store),
            )
            self.__dict__["_c_fact_maps"] = found
        return found[1], found[2]

    def _gene_masks(self, node: str, databases: frozenset[str] | None = None) -> dict[str, int]:
        """Return ``{gene stable id: releases}`` of the genes a node is linked to (through its databases, if given).

        A transcript or a translation counts as its gene, at the releases of both links.
        """
        gene_mask: dict[str, int] = {}

        def follow(current: str, mask: int, depth: int) -> None:
            form = ids.FORM_OF_ENSEMBL_TYPE.get(self.node_type(current))
            if form == ids.BACKBONE_FORM:
                base = self.base_id(current)
                gene_mask[base] = gene_mask.get(base, 0) | mask
            elif form is not None and depth < 2:
                for parent, connection in self.xref_edges(current):
                    shared = mask & connection.releases.mask
                    if shared:
                        follow(parent, shared, depth + 1)

        for neighbour, connection in self.xref_edges(node):
            if databases is None:
                mask = connection.releases.mask
            else:
                mask = 0
                for database, _assembly, releases in connection.items:
                    if database in databases:
                        mask |= releases.mask
            if mask:
                follow(neighbour, mask, 0)
        return gene_mask

    def genes_linked_at_once(self, node: str) -> int:
        """Return the largest number of different genes that a node is linked to in a single release.

        Genes are counted by stable id, whatever their versions; a transcript or a translation counts as its gene.
        For an external identifier this says how specific it is: 1 for an id of one gene, however many versions of
        that gene it was linked to over the years, and hundreds for the name of a gene family. A gene's copies outside
        the reference sequence count here (unlike :py:meth:`count_genes`): an id that a gene shares with many copies at
        once (the genes of the human MHC on its haplotypes) stays no bridge, which is what Ensembl's history gives for
        an id retired without a successor (counted by :py:meth:`count_genes`, such ids bridged retired copies to other
        copies: seven human lines of the truth file of the tests became wrong).

        Args:
            node (str): A node with outgoing cross-reference edges (an external identifier).

        Returns:
            int: The largest number of gene stable ids linked in one release; 0 if the node links no gene.
        """
        gene_mask = self._gene_masks(node)
        union = 0
        for mask in gene_mask.values():
            union |= mask
        best = 0
        for release in ReleaseSet.from_mask(union):
            best = max(best, sum(1 for mask in gene_mask.values() if mask >> release & 1))
        return best

    @property
    def available_external_databases(self) -> set[str]:
        """The names of the external databases whose identifiers are in the graph.

        Returns:
            set[str]: Database names found on the edges that leave external nodes.
        """
        return self._global("available_external_databases", self._compute_external_databases)

    def _compute_external_databases(self) -> set[str]:
        store = self._frozen()
        src, _dst, ref, connections = self._xref_arrays()
        result: set[str] = set()
        if store.external_code >= 0:
            for code in np.unique(ref[store.ntype[src] == store.external_code]).tolist():
                for database, assembly, _releases in connections[code].items:
                    form = ids.FORM_OF_ENSEMBL_TYPE.get(database)
                    result.add(database if form is None else _assembly_label(form, assembly))
        return result

    @property
    def available_assemblies(self) -> set[int]:
        """The genome assemblies (keys of the organism table) that occur on the edges of the graph.

        Returns:
            set[int]: Assembly keys, e.g. ``{36, 37, 38}`` for human.
        """
        return self._global("available_genome_assemblies", self._compute_assemblies)

    def _compute_assemblies(self) -> set[int]:
        _src, _dst, ref, connections = self._xref_arrays()
        return {asm for code in np.unique(ref).tolist() for _db, asm, _rs in connections[code].items}

    @property
    def available_external_databases_assembly(self) -> dict[int, set[str]]:
        """The external databases present on each genome assembly.

        Returns:
            dict[int, set[str]]: ``{assembly: database names}`` for every assembly of the graph.
        """
        return self._global("available_external_databases_assembly", self._compute_databases_per_assembly)

    def _compute_databases_per_assembly(self) -> dict[int, set[str]]:
        external = self.available_external_databases
        _src, _dst, ref, connections = self._xref_arrays()
        pairs = set()
        for code in np.unique(ref).tolist():
            for database, assembly, _releases in connections[code].items:
                form = ids.FORM_OF_ENSEMBL_TYPE.get(database)
                label = database if form is None else _assembly_label(form, assembly)
                if label in external:
                    pairs.add((assembly, label))
        return {asm: {label for a, label in pairs if a == asm} for asm in self.available_assemblies}

    @property
    def external_database_connection_form(self) -> dict[str, str]:
        """The Ensembl form (gene, transcript or translation) that each external database is linked to.

        For every database its links are counted by the form of their Ensembl end and the commonest form wins (a few
        identifiers are annotated on another form than the rest of their database); a tie goes to the form that comes
        first in gene, transcript, translation. Only the database's own links count: an identifier that two databases
        hold (a RefSeq accession that is a gene's display name under one and a transcript's link under another) adds
        to each database the links it holds of it.

        Returns:
            dict[str, str]: ``{database: form}``.

        Raises:
            ValueError: If an external identifier is linked to a node that is not an Ensembl identifier.
        """
        return self._global("external_database_connection_form", self._compute_connection_form)

    def _compute_connection_form(self) -> dict[str, str]:
        store = self._frozen()
        forms = list(ids.FORMS)
        form_of_type = []
        for node_type in store.node_types:
            form = ids.FORM_OF_ENSEMBL_TYPE.get(node_type)
            form_of_type.append(forms.index(form) if form in forms else -1)
        form_of_type_array = np.asarray(form_of_type, dtype=np.int64)
        src, dst, ref, connections = self._xref_arrays()
        keep = store.ntype[src] == store.external_code
        src, dst, ref = src[keep], dst[keep], ref[keep]
        result: dict[str, str] = {}
        if not len(src):
            return result
        dst_form = form_of_type_array[store.ntype[dst]]
        if np.any(dst_form < 0):
            bad = int(np.flatnonzero(dst_form < 0)[0])
            raise IntegrityError(
                f"Not connected only to Ensembl ID. From:{store.names[int(src[bad])]}, To:{store.names[int(dst[bad])]}, "
                f"{store.node_type(int(dst[bad]))}"
            )
        codes, compact = np.unique(ref, return_inverse=True)
        by_connection = np.zeros((len(codes), len(forms)), dtype=np.int64)
        np.add.at(by_connection, (compact, dst_form), 1)
        counts: dict[str, np.ndarray] = {}
        for code, found in zip(codes.tolist(), by_connection):
            for database in connections[int(code)].databases:
                counts[database] = counts.get(database, 0) + found
        for database in sorted(counts):
            result[database] = forms[int(np.argmax(counts[database]))]
        return result

    @property
    def available_releases_given_database_assembly(self) -> dict[tuple[str, int], set]:
        """The releases in which each (database, assembly) pair occurs on some node; for the integrity tests.

        Keys are the external databases of each assembly, the Ensembl node types of each assembly of the graph
        (``assembly_<key>_ensembl_<form>``), the base gene type on the primary assembly, and the generic Ensembl
        types (``ensembl_gene`` ...) on the primary assembly, which stand for the releases of the corresponding
        assembly-specific type there. The table scans every node.

        Returns:
            dict[tuple[str, int], set[int]]: ``{(database, assembly): releases}``.
        """
        return self._global("available_releases_given_database_assembly", self._compute_releases_per_pair)

    def _compute_releases_per_pair(self) -> dict[tuple[str, int], set]:
        store = self._frozen()
        masks: dict[tuple[str, int], int] = {}
        for name in store.names:
            try:
                trios = self.trios(name)
            except KeyError:  # a node without cross-reference edges
                continue
            for database, assembly, release in trios:
                key = (database, assembly)
                masks[key] = masks.get(key, 0) | (1 << release)
        main_assembly = self._primary()
        result: dict[tuple[str, int], set] = {}
        for assembly, database_names in self.available_external_databases_assembly.items():
            for database in database_names:
                result[(database, assembly)] = set(ReleaseSet.from_mask(masks.get((database, assembly), 0)))
        for assembly in sorted(self.available_assemblies):
            for form in ids.FORMS:
                key = (_assembly_label(form, assembly), assembly)
                result[key] = set(ReleaseSet.from_mask(masks.get(key, 0)))
        for database in ids.BASE_ENSEMBL_TYPE.values():
            result[(database, main_assembly)] = set(ReleaseSet.from_mask(masks.get((database, main_assembly), 0)))
        for form, database in ids.ENSEMBL_TYPE.items():
            key = (_assembly_label(form, main_assembly), main_assembly)
            result[(database, main_assembly)] = set(ReleaseSet.from_mask(masks.get(key, 0)))
        return result

    # ------------------------------------------------------------------ nodes

    @staticmethod
    def _unknown(node: Any) -> UnknownIdentifierError:
        """Return the error for a node that is not in the graph."""
        return UnknownIdentifierError(f"{node!r} is not a node of the graph.", argument="node", value=node)

    def node_type(self, node: str) -> str:
        """Return the type of a node (``ensembl_gene``, ``base_ensembl_gene``, ``external`` ...).

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
            KeyError: If (in a graph made by hand) the node has no type.
        """
        store = self._frozen()
        try:
            number = store.index[node]
        except KeyError:
            raise self._unknown(node) from None
        node_type = store.node_types[store.ntype_list[number]]
        if node_type is None:
            raise KeyError(ids.NODE_TYPE_KEY)
        return node_type

    def is_backbone(self, node: str) -> bool:
        """Tell whether the node is a gene of the history backbone (``<id>.Void`` and ``<id>.Retired`` included).

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        try:
            return store.ntype_list[store.index[node]] == store.backbone_code
        except KeyError:
            raise self._unknown(node) from None

    def non_reference_releases(self, node: str) -> ReleaseSet:
        """Return the releases at which a gene lies outside the reference sequence of its genome assembly.

        Ensembl annotates genes on the chromosomes and scaffolds of an assembly (the reference sequence) and on
        regions beside it: alternative loci (haplotypes), assembly patches and LRG records. A gene on such a region
        is a copy of, or an alternative to, a gene of the reference sequence, with a stable id of its own. The
        builder takes the fact from Ensembl's core database of every release, for the assembly that serves the
        release in the backbone (:py:attr:`serving_assembly`): the sequence region of the gene carries the
        attribute :py:data:`idtrack.build.database_manager.NON_REFERENCE_ATTRIBUTE`.

        Args:
            node (str): A node of the graph.

        Returns:
            ReleaseSet: The releases; empty for a gene of the reference sequence, for a node that is not a gene of
            the backbone, and for every node of a graph that was made in memory rather than built.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        try:
            return store.non_reference.get(store.index[node], _NO_RELEASES)
        except KeyError:
            raise self._unknown(node) from None

    def places(self, node: str) -> tuple[Place, ...]:
        """Return where a gene lies: on which assembly, sequence region, bases and strand, at which releases.

        The builder takes every version's place from Ensembl's core database of every release, on the assembly that
        serves the release in the backbone (:py:attr:`serving_assembly`); a version that kept its place over releases
        has one place for them, a version that an assembly change moved has one place per assembly.

        Args:
            node (str): A node of the graph.

        Returns:
            tuple[Place, ...]: The places, by assembly, region and position; empty for a node that is not a gene of
            the backbone and for every node of a graph made in memory.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        try:
            return store.places.of_node(store.index[node])
        except KeyError:
            raise self._unknown(node) from None

    def _has_mitochondrial_place(self, node: str) -> bool:
        """Tell whether a gene has a place on the mitochondrial genome at some release (:py:meth:`places`).

        Read from the set of such genes that the table of places holds: a gene outside it has no place of that kind
        at any release, and the check of the two genomes of a step
        (:py:func:`idtrack.graph.genes.joins_mitochondrial_and_nuclear`) need not read its places.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        return self._number(node) in self._frozen().places.mitochondrial

    def carried_places(self, node: str) -> tuple[Place, ...]:
        """Return a gene's places on the reference sequence carried onto later assemblies by Ensembl's mapping.

        Where Ensembl publishes a mapping of an earlier assembly of the organism onto a later one (its chain files,
        :py:mod:`idtrack.build.assembly_chain`), the builder carries every place of a version on the reference
        sequence of the earlier assembly onto each later one, by its aligned bases: one place per region and strand of
        the later assembly that holds some of them, from the first to the last base carried there. A place that no
        aligned base carries has none. The places are compared with those of the later assembly by overlap, as
        places on one assembly are (:py:func:`idtrack.graph.genes.relation`).

        Args:
            node (str): A node of the graph.

        Returns:
            tuple[Place, ...]: The carried places, each with the later assembly, its region, bases and strand there
            and the releases of the place carried (on the earlier assembly); empty for a node that is not a gene of the
            backbone, for a gene of an assembly that Ensembl maps onto no later one, and for a graph made in memory.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        try:
            return store.carried.of_node(store.index[node])
        except KeyError:
            raise self._unknown(node) from None

    @property
    def assembly_exceptions(self) -> tuple[AssemblyException, ...]:
        """Ensembl's assembly exceptions of the graph's releases: which reference region each patch or haplotype is.

        Read at build from the ``assembly_exception`` table of every release, on the assembly that serves it
        (:py:meth:`idtrack.DatabaseManager.create_assembly_exceptions`), each row with the releases that list it and
        its reference region carried onto later assemblies where Ensembl maps them. A gene on a patch or a haplotype
        stands for that region of the reference sequence (:py:func:`idtrack.graph.genes.relation`). Empty for a graph
        made in memory and for an organism whose core databases list none (pig and the macaques at every release).
        """
        return self._frozen().exceptions

    @property
    def exception_regions(self) -> genes_rule.Exceptions:
        """The assembly exceptions by assembly and region, as the one rule of a gene reads them.

        :py:data:`idtrack.graph.genes.Exceptions`, from :py:attr:`assembly_exceptions`.
        """
        found = self.__dict__.get("_c_exceptions")
        if found is None:
            table: dict[tuple[int, str], list] = {}
            for row in self.assembly_exceptions:
                table.setdefault((row.assembly, row.region), []).append(
                    (row.start, row.end, row.releases.mask, row.ref_region, row.ref_start, row.ref_end, row.ref_kind,
                     row.carried)
                )  # fmt: skip
            found = self.__dict__["_c_exceptions"] = {key: tuple(rows) for key, rows in table.items()}
        return found

    def is_non_reference(self, node: str, release: int) -> bool:
        """Tell whether a gene lies outside the reference sequence at a release (:py:meth:`non_reference_releases`)."""
        return bool(self.non_reference_releases(node).mask >> release & 1) if release >= 0 else False

    def base_id(self, node: str) -> str:
        """Return the stable id of an Ensembl node, without its version.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
            InvalidArgumentError: If the node is not an Ensembl ``<id>.<version>`` node.
        """
        self._frozen()
        try:
            return self._c_node(node)["ID"]
        except KeyError:
            raise self._not_versioned(node) from None

    def version(self, node: str) -> str:
        """Return the version of an Ensembl node as a string (``"7"``, ``"Void"``, ``"Retired"``).

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
            InvalidArgumentError: If the node is not an Ensembl ``<id>.<version>`` node.
        """
        self._frozen()
        try:
            return self._c_node(node)["Version"]
        except KeyError:
            raise self._not_versioned(node) from None

    def _not_versioned(self, node: str) -> InputError:
        """Return the error for a node without version: unknown, or not an Ensembl ``<id>.<version>`` node."""
        if node not in self._frozen().index:
            return self._unknown(node)
        return InvalidArgumentError(f"{node!r} is not an Ensembl `<id>.<version>` node.", argument="node", value=node)

    def history_edges(self, node: str, reverse: bool = False) -> tuple[HistoryEdge, ...]:
        """Return the gene-history edges that leave a node (``reverse=True``: that enter it).

        Args:
            node (str): A node of the graph.
            reverse (bool): ``False`` for the edges towards later releases, ``True`` for those from earlier ones.

        Returns:
            tuple[HistoryEdge, ...]: One entry per edge, in the stored (deterministic) order; empty for nodes that
            are not backbone genes.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        if node not in store.index:
            raise self._unknown(node)
        return self._c_history(node, reverse != self._reverse_view)

    def xref_edges(self, node: str, reverse: bool = False) -> tuple[tuple[str, Connection], ...]:
        """Return the cross-reference edges that leave a node (``reverse=True``: that enter it).

        Args:
            node (str): A node of the graph.
            reverse (bool): ``False`` for edges from this node (external id to Ensembl id, base id to gene,
                transcript to gene, translation to transcript), ``True`` for edges to it.

        Returns:
            tuple[tuple[str, Connection], ...]: ``(other node, connection)`` per edge, in the stored order.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        if node not in store.index:
            raise self._unknown(node)
        return self._c_xref(node, reverse != self._reverse_view)

    def connection(self, source: str, target: str) -> Connection | None:
        """Return the connection of the cross-reference edge from ``source`` to ``target`` (``None`` if none)."""
        for other, connection in self.xref_edges(source):
            if other == target:
                return connection
        return None

    def get_next_edge_releases(self, node: str, reverse: bool) -> list:
        """List the releases at which the history of a backbone gene continues (or began).

        With ``reverse=False`` these are the releases at which the node is left: the ``old_release`` of its outgoing
        history edges, and infinity when it carries the self-loop of an id that is alive at the last release. With
        ``reverse=True`` these are the releases at which the node is entered: the ``new_release`` of its incoming
        history edges. Self-loops that record a re-mapping of the same id and version are not events.

        Args:
            node (str): A backbone gene node.
            reverse (bool): Direction, see above.

        Returns:
            list: The distinct releases, ascending (infinity last).

        Raises:
            ValueError: If ``node`` is not a backbone node.
        """
        if not self.is_backbone(node):
            raise UnknownIdentifierError(f"The method should be called only for backbone nodes: `{node}`.")
        releases = set()
        for edge in self.history_edges(node, reverse=reverse):
            if self.node_type(edge.node) != self.node_type(node):
                continue
            is_infinite = edge.new_release == _INF
            if edge.node == node and not (is_infinite and not reverse):
                continue
            releases.add(edge.old_release if (not is_infinite and not reverse) else edge.new_release)
        return sorted(releases)

    # ------------------------------------------------------------------ per-node summaries

    def _combined_uncached(self, name: str, family: str) -> dict:
        store = self._frozen()
        i = store.index[name]
        if family == "out":
            found = store.combine(i, False)
            if found is None:
                raise KeyError(name)
            return {db: {asm: ReleaseSet.from_mask(mask) for asm, mask in per.items()} for db, per in found.items()}
        if store.ntype_list[i] != store.backbone_code:
            raise KeyError(name)
        found = store.combine(i, True)
        if found is None:
            raise KeyError(name)
        per_assembly: dict[int, int] = {}
        for per in found.values():
            for assembly, mask in per.items():
                per_assembly[assembly] = per_assembly.get(assembly, 0) | mask
        return {
            _assembly_label(ids.BACKBONE_FORM, assembly): {assembly: ReleaseSet.from_mask(mask)}
            for assembly, mask in per_assembly.items()
        }

    def _family(self, name: str) -> str:
        store = self._frozen()
        return "genes" if store.ntype_list[store.index[name]] == store.backbone_code else "out"

    def combined(self, node: str) -> dict[str, dict[int, ReleaseSet]]:
        """Sum what all cross-reference edges of a node say: ``{database: {assembly: releases}}``.

        For a gene of the backbone the edges that enter it are summed and reported under the label of the genes of
        each assembly (``assembly_<key>_ensembl_gene``): the releases in which the gene is referred to on that
        assembly. For every other node the edges that leave it are summed per database; the relation of a
        transcript to its gene, or of a translation to its transcript, is named after the assembly of the edge
        (``assembly_<key>_ensembl_transcript``).

        Args:
            node (str): A node of the graph.

        Returns:
            dict[str, dict[int, ReleaseSet]]: The summary. Do not change it (it is cached).

        Raises:
            KeyError: If the node has no cross-reference edge (``<id>.Void`` and ``<id>.Retired`` nodes).
        """
        self._frozen()
        return self._c_combined(node, self._family(node))

    def active_ranges(self, node: str) -> list[list]:
        """Return the release ranges in which a node exists: ``[[first, last], ...]``, inclusive and ascending.

        For a backbone gene the ranges come from its history edges: a range starts at the ``new_release`` of an
        edge that enters the node and ends at the ``old_release`` of the last edge that leaves it; the last range of
        an id that is alive at the last release of the graph ends at infinity. For every other node the ranges are
        the releases of its cross-reference edges, whatever the database and assembly.

        Args:
            node (str): A node of the graph.

        Returns:
            list[list]: The ranges. Do not change the list (it is cached).

        Raises:
            ValueError: If the history edges of a backbone node do not form ranges (a node without edges, a history
                that starts with an end, a version whose last range never ends).
            UnknownIdentifierError: If the node is not in the graph.
            KeyError: If a node that is not a backbone gene has no cross-reference edge.
        """
        if node not in self._frozen().index:
            raise self._unknown(node)
        return self._c_ranges(node)

    def _active_ranges_uncached(self, name: str) -> list[list]:
        if not self.is_backbone(name):
            summary = self._c_combined(name, "out")
            mask = 0
            for per in summary.values():
                for releases in per.values():
                    mask |= releases.mask
            return TheGraph.list_to_ranges(sorted(ReleaseSet.from_mask(mask)))

        starts = self.get_next_edge_releases(node=name, reverse=True)
        ends = self.get_next_edge_releases(node=name, reverse=False)
        version = self._c_node(name).get("Version")
        if not starts and not ends:
            raise IntegrityError(
                f"Node {name!r} has no incoming or outgoing edges. "
                f"This may indicate an orphaned node or data integrity issue in the graph."
            )
        if not starts:
            if version != ids.VOID:
                raise IntegrityError(
                    f"The history of {name!r} has no edge that enters it: only `<id>.{ids.VOID}` nodes "
                    "may be without one."
                )
            starts = [self.first_release]
        elif not ends:
            if version != ids.RETIRED:
                raise IntegrityError(
                    f"The history of {name!r} has no edge that leaves it: only `<id>.{ids.RETIRED}` nodes "
                    "may be without one (a version ends with an outgoing edge or the self-loop of the last release)."
                )
            ends = [self.snapshot_release]

        events = sorted(
            itertools.chain(zip(starts, itertools.repeat(True)), zip(ends, itertools.repeat(False))),
            key=lambda event: (event[0], not event[1]),
        )
        flat: list = []
        is_active = False
        for position, (release, is_start) in enumerate(events):
            if position == 0 and not is_start:
                raise IntegrityError(f"The range building should start with an in-edge: {name!r}.")
            if is_start:
                if not is_active:
                    flat.append(release)
                    is_active = True
            elif is_active:
                flat.append(release)
                is_active = False
            else:
                # The id was left before (a split or merge that it survived): its range goes on to this release.
                flat[-1] = release
        if is_active:
            if version != ids.RETIRED:
                raise IntegrityError(
                    f"The history of {name!r} has a range that starts at release {flat[-1]} and never ends: a "
                    "version must end with an outgoing edge or with the self-loop of the last release."
                )
            # A retired id stays retired until the last release of the graph.
            flat.append(max(self.snapshot_release, flat[-1]))
        return [flat[i : i + 2] for i in range(0, len(flat), 2)]

    def active_releases(self, node: str) -> ReleaseSet:
        """Return the releases of the graph in which a node exists, as a :py:class:`ReleaseSet`."""
        self._frozen()
        return self._c_active(node)

    def _active_releases_uncached(self, name: str) -> ReleaseSet:
        last = self.snapshot_release
        mask = 0
        for first, end in self.active_ranges(name):
            for release in range(int(first), (last if end == _INF else int(end)) + 1):
                mask |= 1 << release
        return ReleaseSet.from_mask(mask)

    def is_active(self, node: str, release: int) -> bool:
        """Tell whether a node exists at a release."""
        return bool(self.active_releases(node).mask >> release & 1) if release >= 0 else False

    def trios(self, node: str) -> frozenset:
        """Return every ``(database, assembly, release)`` in which a node occurs.

        ``database`` is the database name for external identifiers and the node type on the assembly for Ensembl
        nodes (``assembly_<key>_ensembl_gene`` ...); ``<id>.Void`` and ``<id>.Retired`` are reported on the primary
        assembly for the releases of their ranges.

        Args:
            node (str): A node of the graph.

        Returns:
            frozenset[tuple[str, int, int]]: The trios.

        Raises:
            ValueError: If a range of a ``Void`` or ``Retired`` node is not a valid release range.
        """
        self._frozen()
        return self._c_trios(node)

    def _trios_uncached(self, name: str) -> frozenset:
        if self.is_backbone(name) and self._c_node(name).get("Version") in ids.SENTINEL_VERSIONS:
            assembly = self._primary()
            label = _assembly_label(ids.BACKBONE_FORM, assembly)
            found = set()
            for first, end in self.active_ranges(name):
                if not _is_release(first) or not 0 < first <= end:
                    raise IntegrityError(f"Invalid release range: l1={first}, l2={end}. Expected 0 < l1 <= l2.")
                if end != _INF and not _is_release(end):
                    raise IntegrityError(f"Unexpected error: {end!r} should be either np.inf or integer.")
                for release in range(int(first), (self.snapshot_release if end == _INF else int(end)) + 1):
                    found.add((label, assembly, release))
            return frozenset(found)
        return frozenset(
            (database, assembly, release)
            for database, per in self.combined(name).items()
            for assembly, releases in per.items()
            for release in releases
        )

    def get_active_ranges_of_id_ensembl_all_inclusive(self, node: str) -> list[list]:
        """Return the release ranges in which a gene exists on any assembly.

        :py:meth:`active_ranges` of a backbone gene describes the backbone: each release as the organism's preferred
        assembly of that release has it. A gene can also exist at a release on another assembly (human GRCh37 keeps
        its genes in every release after GRCh38 took over). This method adds those releases. It also checks the two
        sources against each other: the releases in which the gene is referred to on the assembly that serves the
        backbone at that release must lie inside the backbone ranges.

        Args:
            node (str): A backbone gene.

        Returns:
            list[list[int]]: Inclusive, ascending ranges of all releases in which the gene exists on any assembly.

        Raises:
            IntegrityError: If the cross-references contradict the backbone ranges.
            UnknownIdentifierError: If the node is not a backbone gene.
        """
        node_type = self.node_type(node)
        if node_type == ids.ENSEMBL_TYPE["gene"]:
            ranges = self.active_ranges(node)
            try:
                summary = self.combined(node)
            except KeyError:  # a gene that no cross-reference edge enters
                summary = {}
            per_assembly: dict[int, set] = {}
            for per in summary.values():
                for assembly, release_set in per.items():
                    per_assembly.setdefault(assembly, set()).update(release_set)
            line = self.serving_line
            others: set = set()
            for assembly, releases in per_assembly.items():
                served = line.get(assembly, _NO_RELEASES)
                for release in releases:
                    if release in served:
                        if not TheGraph.is_point_in_range(ranges, release):
                            raise IntegrityError(
                                f"Inconsistency in ID range vs combined edges: {node}, {ranges}, {per_assembly}."
                            )
                    else:
                        others.add(release)
            return TheGraph.list_to_ranges(sorted(set(self.ranges_to_list(ranges)) | others))
        raise UnknownIdentifierError(
            f"Cannot get active ranges for {node!r}: node type {node_type!r} is not {ids.ENSEMBL_TYPE['gene']!r}."
        )

    def get_active_ranges_of_base_id_alternative(self, base_id: str) -> list[list]:
        """Return the release ranges in which any version of a base gene id exists, on any assembly.

        Args:
            base_id (str): A base gene id (node type ``base_ensembl_gene``).

        Returns:
            list[list[int]]: Inclusive, ascending ranges; the union of
            :py:meth:`get_active_ranges_of_id_ensembl_all_inclusive` over the versions of the id.
        """
        all_ranges = [
            r for version, _ in self.xref_edges(base_id) for r in self.get_active_ranges_of_id_ensembl_all_inclusive(version)
        ]  # fmt: skip
        return self.list_to_ranges(self.ranges_to_list(all_ranges))

    @staticmethod
    def list_to_ranges(releases: list[int]) -> list[list]:
        """Turn an ascending list of distinct releases into inclusive ranges (``[1, 2, 3, 5]`` to ``[[1, 3], [5, 5]]``).

        Args:
            releases (list[int]): Releases, strictly increasing.

        Returns:
            list[list[int]]: The ranges that cover exactly these releases.
        """
        res = list()
        for _, a in itertools.groupby(enumerate(releases), lambda pair: pair[1] - pair[0]):
            b = list(a)
            res.append([b[0][1], b[-1][1]])
        return res

    def ranges_to_list(self, ranges: list[list]) -> list[int]:
        """Turn inclusive ranges into the ascending list of their releases; infinity stands for the last release.

        Args:
            ranges (list[list[int | float]]): Inclusive ``[first, last]`` pairs; ``last`` may be infinity.

        Returns:
            list[int]: The distinct releases of all ranges, ascending.
        """
        last = self.snapshot_release
        return sorted({k for i, j in ranges for k in range(i, (j if j != _INF else last) + 1)})

    @staticmethod
    def compact_ranges(ranges: list[list[int]]) -> list[list[int]]:
        """Merge ranges that touch or overlap; the argument is left unchanged.

        Args:
            ranges (list[list[int]]): Inclusive ranges ordered by their first release.

        Returns:
            list[list[int]]: New ranges that cover the same releases with as few ranges as possible.
        """
        result: list[list[int]] = []
        for first, last in ranges:
            if result and result[-1][1] + 1 >= first:
                result[-1][1] = max(result[-1][1], last)
            else:
                result.append([first, last])
        return result

    @staticmethod
    def get_intersecting_ranges(
        ranges: list[list[int]], other_ranges: list[list[int]], compact: bool = True
    ) -> list[list[int]]:
        """Return the ranges that two lists of ranges have in common.

        Args:
            ranges (list[list[int]]): Inclusive, ascending, non-overlapping ranges.
            other_ranges (list[list[int]]): Ranges of the same kind.
            compact (bool): Merge touching ranges of the result (default).

        Returns:
            list[list[int]]: The common ranges; empty when there are none.
        """
        result = [
            [max(first[0], second[0]), min(first[1], second[1])]
            for first in ranges
            for second in other_ranges
            if max(first[0], second[0]) <= min(first[1], second[1])
        ]
        return TheGraph.compact_ranges(result) if compact else result

    @staticmethod
    def is_point_in_range(ranges: list[list], release: int) -> bool:
        """Tell whether a release lies in one of the ranges.

        Args:
            ranges (list[list[int]]): Inclusive ranges.
            release (int): The release.

        Returns:
            bool: ``True`` if some range contains ``release``.
        """
        for l1, l2 in ranges:
            if l1 <= release <= l2:
                return True
        return False

    # ------------------------------------------------------------------ the stored evidence

    def _number(self, node: str) -> int:
        """Return the number of a node.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        try:
            return store.index[node]
        except (KeyError, TypeError):
            raise self._unknown(node) from None

    def _release(self, release: int) -> int:
        """Return a release the look-ups take, refusing one that is not one of the graph's.

        Raises:
            UnknownReleaseError: If the release is not one of the graph.
        """
        if release not in self._releases_of_graph():
            raise UnknownReleaseError(
                f"Release {release!r} is not one of the graph ({self.first_release} to {self.snapshot_release}).",
                argument="release",
                value=release,
            )
        return release

    def _releases_of_graph(self) -> frozenset[int]:
        found = self.__dict__.get("_c_graph_releases")
        if found is None:
            found = self.__dict__["_c_graph_releases"] = frozenset(int(r) for r in self.releases)
        return found

    def _gene_groups(self) -> _EventGroups:
        """Return the fork and merge groups of the gene-level events (made when first asked in a graph made in memory)."""
        store = self._frozen()
        if store.gene_groups is None:
            store.gene_groups = derive.gene_groups(self)
        return store.gene_groups

    def _part_holders(self) -> _PartHolders:
        """Return the holders of the parts (made when first asked in a graph made in memory)."""
        store = self._frozen()
        if store.part_holders is None:
            store.part_holders = derive.part_holders(self)
        return store.part_holders

    def _type_code(self, node_type: str) -> int:
        store = self._frozen()
        return store.node_types.index(node_type) if node_type in store.node_types else -2

    def gene_events(self, node: str, reverse: bool = False) -> tuple[Event, ...]:
        """Return the stored events of Ensembl's gene history that leave a gene version (``reverse``: that enter it).

        An event is a history edge between two gene versions whose new side is a release: a step to another stable id,
        a change of version, or a scored re-mapping of a version to itself (births, retirements and the self-loop of the
        last release are no events). Each carries its fork group (the events that leave the versions of its old stable
        id at its release step) and its merge group (those that enter the versions of its new stable id there): a score
        is compared only inside one group. Cost: the edges of the node.

        Args:
            node: A gene version.
            reverse: ``False`` for the events towards later releases, ``True`` for those from earlier ones (read from
                the new side; ``old`` and ``new`` keep their meaning).

        Returns:
            tuple[Event, ...]: In the stored order of the edges (by the other end); empty for a node that is no gene.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
        """
        store = self._frozen()
        i = self._number(node)
        groups = self._gene_groups()
        if reverse:
            edges = store.in_order[int(store.in_ptr[i]) : int(store.in_ptr[i + 1])].tolist()
            others = store.e_src
        else:
            edges = range(int(store.out_ptr[i]), int(store.out_ptr[i + 1]))
            others = store.e_dst
        names = store.names
        found = []
        for edge in edges:
            if store.e_kind[edge] != _KIND_HISTORY:
                continue
            ref = int(store.e_ref[edge])
            fork = int(groups.fork[ref])
            if fork < 0:
                continue
            merge = int(groups.merge[ref])
            other = names[int(others[edge])]
            weight = float(store.h_weight[ref])
            found.append(
                Event(
                    other if reverse else node,
                    node if reverse else other,
                    int(store.h_old[ref]),
                    int(store.h_new[ref]),
                    None if math.isnan(weight) else weight,
                    fork,
                    int(groups.fork_size[fork]),
                    merge,
                    int(groups.merge_size[merge]),
                )
            )
        return tuple(found)

    def part_events(self, node: str, reverse: bool = False, form: str | None = None) -> tuple[Event, ...]:
        """Return the stored events of a transcript or translation version whose stable id changes.

        Ensembl records the events of transcripts and translations as it does those of genes; the graph keeps those
        between two different stable ids, at their own level (never folded onto genes), each with its fork and merge
        group made inside its level. The level is the form of Ensembl's rows, a fact of the event: an id that Ensembl
        gave to a transcript at some releases and to a translation at others is one node. Whether a part's own id lives
        on is read from its holders (:py:meth:`holders_of_part`). Cost: two binary searches and the events returned.

        Args:
            node: A transcript or translation version.
            reverse: ``False`` for the events that leave it, ``True`` for those that enter it.
            form: ``"transcript"`` or ``"translation"``: only the events of that level; ``None``: both.

        Returns:
            tuple[Event, ...]: Ordered by (old release, new part, level) forward, (new release, old part, level)
            backward.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
            InvalidArgumentError: If *form* is neither.
        """
        levels = ("transcript", "translation")
        if form is not None and form not in levels:
            raise InvalidArgumentError(
                f"`form` must be 'transcript', 'translation' or None, got {form!r}.",
                argument="form",
                value=form,
                allowed=levels,
            )
        store = self._frozen()
        table = store.part_events
        names = store.names
        found = []
        for j in table.rows_of(self._number(node), reverse):
            if form is not None and int(table.level[j]) != levels.index(form):
                continue
            score = float(table.score[j])
            fork, merge = int(table.fork[j]), int(table.merge[j])
            found.append(
                Event(
                    names[int(table.old[j])],
                    names[int(table.new[j])],
                    int(table.old_release[j]),
                    int(table.new_release[j]),
                    None if math.isnan(score) else score,
                    fork,
                    int(table.fork_size[fork]),
                    merge,
                    int(table.merge_size[merge]),
                )
            )
        return tuple(found)

    def versions_at(self, stable_id: str, release: int) -> tuple[str, ...]:
        """Return the versions of a gene, transcript or translation stable id that are listed at a release.

        A gene version is listed where its history says it lives (:py:meth:`is_active`); a transcript or translation
        version where a gene holds it (:py:meth:`holders_of_part`). Cost: a binary search in the sorted names and the
        versions of the id.

        Args:
            stable_id: The stable id, without version.
            release: The release.

        Returns:
            tuple[str, ...]: The versions, by name; empty for a string that is no stable id of the graph.
        """
        self._release(release)
        store = self._frozen()
        gene = self._type_code(ids.ENSEMBL_TYPE[ids.BACKBONE_FORM])
        found = []
        holders: _PartHolders | None = None
        for i in store.versions_of(stable_id):
            name = store.names[i]
            if store.ntype_list[i] == gene:
                if ids.split(name)[1] not in ids.SENTINEL_VERSIONS and self.is_active(name, release):
                    found.append(name)
                continue
            holders = holders or self._part_holders()
            if any(_row_has(holders.masks, j, release) for j in holders.rows_of_part(i)):
                found.append(name)
        return tuple(found)

    def parts_of(self, gene: str, release: int, form: str = "transcript") -> tuple[str, ...]:
        """Return the transcript (or translation) versions a gene version holds at a release.

        Cost: two binary searches and the parts of the gene.

        Args:
            gene: A gene version.
            release: The release.
            form: ``"transcript"`` or ``"translation"``.

        Returns:
            tuple[str, ...]: The part versions, by name.

        Raises:
            UnknownIdentifierError: If the gene is not in the graph.
            InvalidArgumentError: If *form* is neither.
        """
        if form not in ("transcript", "translation"):
            raise InvalidArgumentError(
                f"`form` must be 'transcript' or 'translation', got {form!r}.",
                argument="form",
                value=form,
                allowed=("transcript", "translation"),
            )
        self._release(release)
        store = self._frozen()
        i = self._number(gene)
        holders = self._part_holders()
        translations = form == "translation"  # held through a transcript
        found = {
            int(holders.part[j])
            for j in holders.rows_of_gene(i)
            if (int(holders.via[j]) >= 0) == translations and _row_has(holders.masks, j, release)
        }
        return tuple(sorted(store.names[p] for p in found))

    def holders_of_part(self, stable_id: str, release: int) -> tuple[Holder, ...]:
        """Return the genes that hold a transcript or translation stable id at a release, with the version held.

        A translation is held through its transcript (:py:attr:`Holder.via`). Cost: binary searches in the sorted names
        and in the holders, and the rows returned.

        Args:
            stable_id: A transcript or translation stable id, without version.
            release: The release.

        Returns:
            tuple[Holder, ...]: Ordered by version held, gene and transcript; empty for a string that is no part's id.
        """
        self._release(release)
        store = self._frozen()
        holders = self._part_holders()
        parts = (self._type_code(ids.ENSEMBL_TYPE["transcript"]), self._type_code(ids.ENSEMBL_TYPE["translation"]))
        names = store.names
        found = []
        for i in store.versions_of(stable_id):
            if store.ntype_list[i] not in parts:
                continue
            for j in holders.rows_of_part(i):
                if _row_has(holders.masks, j, release):
                    via = int(holders.via[j])
                    found.append(
                        Holder(names[int(holders.gene[j])], names[i], names[via] if via >= 0 else None, None, False)
                    )
        return tuple(found)

    def _key_code(self, key: RecordKey) -> tuple[int, int] | None:
        """Return the node and database code of a record, ``None`` where the graph has no such record."""
        store = self._frozen()
        node = store.index.get(key.accession) if isinstance(key.accession, str) else None
        databases = store.key_holders.databases or store.key_labels.databases
        if node is None or key.database not in databases:
            return None
        return node, databases.index(key.database)

    def keys_of(self, gene: str, release: int, *, own: bool = True) -> tuple[RecordKey, ...]:
        """Return the records of other databases attached to a gene version, or to its parts, at a release.

        Args:
            gene: A gene version.
            release: The release.
            own: Only the records that are the gene's own there (its display cross-reference of that database, or
                held by no gene of another stable id on the reference sequence then); ``False``: every record it holds.

        Returns:
            tuple[RecordKey, ...]: Ordered by database and accession.

        Raises:
            UnknownIdentifierError: If the gene is not in the graph.
        """
        self._release(release)
        store = self._frozen()
        table = store.key_holders
        masks = table.own if own else table.masks
        found = {
            RecordKey(table.databases[int(table.db[j])], store.names[int(table.key[j])])
            for j in table.rows_of_gene(self._number(gene))
            if _row_has(masks, j, release)
        }
        return tuple(sorted(found))

    def holders_of_key(self, key: RecordKey, release: int, *, own: bool = False) -> tuple[Holder, ...]:
        """Return the genes that hold a record of another database at a release, with what it is attached to.

        Args:
            key: The record.
            release: The release.
            own: Only the genes whose own record it is there.

        Returns:
            tuple[Holder, ...]: Ordered by gene and attached object; :py:attr:`Holder.via` is the attached Ensembl node,
            :py:attr:`Holder.own` whether the record is the gene's own at the release. Empty for a record the graph
            does not hold.
        """
        self._release(release)
        found = self._key_code(key)
        if found is None:
            return ()
        store = self._frozen()
        table = store.key_holders
        names = store.names
        result = []
        for j in table.rows_of_key(*found):
            mine = _row_has(table.own, j, release)
            if mine if own else _row_has(table.masks, j, release):
                result.append(
                    Holder(names[int(table.gene[j])], key.accession, names[int(table.object[j])], key.database, mine)
                )
        return tuple(result)

    def key_releases(self, key: RecordKey, *, own: bool = False) -> ReleaseSet:
        """Return the releases at which some gene holds a record of another database (``own``: as its own).

        Returns:
            ReleaseSet: Empty for a record the graph does not hold.
        """
        found = self._key_code(key)
        if found is None:
            return _NO_RELEASES
        table = self._frozen().key_holders
        rows = table.rows_of_key(*found)
        if not len(rows):
            return _NO_RELEASES
        words = np.bitwise_or.reduce((table.own if own else table.masks)[rows.start : rows.stop], axis=0)
        return ReleaseSet.from_mask(_words_to_masks(words.reshape(1, -1))[0])

    def record_of_label(self, label: str, release: int, database: str | None = None) -> tuple[RecordKey, ...]:
        """Return the records on a label's own cross-reference rows at a release.

        One cross-reference row of Ensembl holds a label (``display_label``) and an accession (``dbprimary_acc``); the
        graph keeps the two together, so that a name or a synonym is read as the record its row names.

        Args:
            label: The label's node (a synonym's node for a synonym).
            release: The release.
            database: Only the rows the label is filed under in this database; ``None``: every database.

        Returns:
            tuple[RecordKey, ...]: Ordered by database and accession; empty for a string that is no label of the graph.
        """
        self._release(release)
        store = self._frozen()
        node = store.index.get(label) if isinstance(label, str) else None
        if node is None:
            return ()
        table = store.key_labels
        databases = table.databases
        found = {
            RecordKey(databases[int(table.db[j])], store.names[int(table.key[j])])
            for j in table.rows_of_label(node)
            if (database is None or databases[int(table.label_db[j])] == database) and _row_has(table.masks, j, release)
        }
        return tuple(sorted(found))

    def labels_of_record(self, key: RecordKey, release: int) -> tuple[tuple[str, str], ...]:
        """Return the labels on a record's own cross-reference rows at a release, each with the database it is filed under.

        Returns:
            tuple[tuple[str, str], ...]: ``(label node, database)``, ordered; empty for a record the graph does not hold.
        """
        self._release(release)
        store = self._frozen()
        node = store.index.get(key.accession) if isinstance(key.accession, str) else None
        table = store.key_labels
        if node is None or key.database not in table.databases:
            return ()
        code = table.databases.index(key.database)
        found = {
            (store.names[int(table.label[j])], table.databases[int(table.label_db[j])])
            for j in table.rows_of_key(node)
            if int(table.db[j]) == code and _row_has(table.masks, j, release)
        }
        return tuple(sorted(found))

    def meanings(self, label: str, database: str | None = None) -> tuple[Meaning, ...]:
        """Return the meanings of a label: the releases over which it denotes one entity of the database that issued it.

        A label that shares a row with a record has one meaning per record, over every release at which they share one;
        at releases without a record, the genes that carry it are one entity where Ensembl's gene history joins them or
        their places are identical.

        Args:
            label: The label's node.
            database: Only the meanings of its rows filed under this database; ``None``: every database.

        Returns:
            tuple[Meaning, ...]: Ordered by database, first release, record and gene; empty for a string that is no label
            of the graph.
        """
        store = self._frozen()
        node = store.index.get(label) if isinstance(label, str) else None
        if node is None:
            return ()
        stored = self._stored_meanings(node, database)
        if self.node_type(label) != ids.EXTERNAL:
            return stored  # an Ensembl id: its own record, read where it is listed (no meanings of a label)
        cached = self.__dict__.setdefault("_c_more_meanings", {})
        if (label, database) not in cached:
            cached[(label, database)] = self._meanings_beyond_rows(label, {m.database for m in stored}, database)
        more = cached[(label, database)]
        if not more:
            return stored
        return tuple(
            sorted((*stored, *more), key=lambda m: (m.database, min(m.releases, default=0), repr(m.key), m.gene))
        )

    def _stored_meanings(self, node: int, database: str | None) -> tuple[Meaning, ...]:
        """Return the meanings the graph's table stores for a label's node (:py:meth:`meanings`, its stored rows)."""
        store = self._frozen()
        table = store.meanings
        databases = table.databases
        found = []
        previous, number = -1, 0
        for j in table.rows_of_label(node):
            db = int(table.db[j])
            number = number + 1 if db == previous else 0
            previous = db
            if database is not None and databases[db] != database:
                continue
            key, gene = int(table.key[j]), int(table.gene[j])
            found.append(
                Meaning(
                    number,
                    databases[db],
                    RecordKey(databases[int(table.key_db[j])], store.names[key]) if key >= 0 else None,
                    store.names[gene] if gene >= 0 else None,
                    ReleaseSet.from_mask(_words_to_masks(table.masks[j : j + 1])[0]),
                )
            )
        return tuple(found)

    def _meanings_beyond_rows(self, label: str, stored: set[str], database: str | None) -> tuple[Meaning, ...]:
        """Return the meanings of a string in the databases whose rows of it the stored table does not hold.

        The stored table holds the label databases and their synonyms (:py:func:`idtrack.build.stored.meanings`). In any
        other database that links the string: where the string is that database's record (a key of the graph in a
        database that names records, :py:meth:`_names_records`: an NCBI gene id, an accession), it has one meaning, the
        record, over the releases some gene holds it; else (a name that Ensembl displays and files under a database of
        its own: a clone-based name) the table's own second rule,
        computed from the graph's look-ups: the gene stable ids that carry it (a gene's own link, or a transcript's or
        translation's through the genes that hold the part), grouped where Ensembl's gene history joins two of them or
        two of their places (on their assembly or carried) are identical, closed inside the string's holders; each
        group one meaning, named by the least gene id that carries the string at the group's first release.

        Args:
            label: The string's node.
            stored: The databases of its stored meanings.
            database: Only this database (``None``: every database).

        Returns:
            tuple[Meaning, ...]: Ordered by database, first release and gene.
        """
        line = self.serving_line
        gene_type = ids.GENE
        parts = {ids.ENSEMBL_TYPE["transcript"], ids.ENSEMBL_TYPE["translation"]}
        links: dict[str, list[tuple[str, str, int]]] = {}  # database: [(target, its node type, releases)]
        for target, connection in self.xref_edges(label):
            kind = self.node_type(target)
            if kind != gene_type and kind not in parts:
                continue
            for name in connection.databases:
                if name in stored or (database is not None and name != database):
                    continue
                mask = served_mask(connection.items, line, name)
                if mask:
                    links.setdefault(name, []).append((target, kind, mask))
        found: list[Meaning] = []
        for name in sorted(links):
            held = self.key_releases(RecordKey(name, label)) if self._names_records(name) else _NO_RELEASES
            if held:  # the string is this database's record: one meaning
                found.append(Meaning(0, name, RecordKey(name, label), None, held))
                continue
            per: dict[str, int] = {}  # gene stable id: the releases it carries the string
            for target, kind, mask in links[name]:
                if kind == gene_type:
                    stable = ids.split(target)[0]
                    per[stable] = per.get(stable, 0) | mask
                    continue
                for release in ReleaseSet.from_mask(mask):
                    for holder in self.holders_of_part(ids.split(target)[0], int(release)):
                        stable = ids.split(holder.gene)[0]
                        per[stable] = per.get(stable, 0) | (1 << int(release))
            if not per:
                continue
            groups = self._entities_of(per)
            rows = []
            for group in groups:
                releases = 0
                for stable in group:
                    releases |= per[stable]
                first = (releases & -releases).bit_length() - 1
                index = self._frozen().index  # the least gene node, in the store's order, as the build names it
                gene = min((s for s in group if per[s] >> first & 1), key=lambda s: index.get(s, len(index)))
                rows.append((first, gene, releases))
            for number, (_first, gene, releases) in enumerate(sorted(rows)):
                found.append(Meaning(number, name, None, gene, ReleaseSet.from_mask(releases)))
        return tuple(found)

    def _names_records(self, database: str) -> bool:
        """Tell whether a database's identifiers are records of their own, as the graph's record states it.

        A database whose rows hold a label apart from the accession (:py:attr:`label_names`, under any name Ensembl gave
        the database: :py:attr:`idtrack.graph.GraphRecord.database_names`) or whose accessions have a scheme
        (:py:attr:`identifier_schemes`, ``scheme``) names records: an NCBI gene id, a UniProt or RefSeq accession. A
        database of neither (the names Ensembl displays and files under a database of their own, as clone-based names)
        holds labels: a key of the graph that repeats its label names no record apart from the label.
        """
        record = self.record
        names = {database}
        if record is not None:
            names |= set(record.database_names.get(database, {}))
        return bool(names & set(self.label_names)) or bool(self.identifier_schemes.get(database, {}).get("scheme"))

    def _entities_of(self, holders: Mapping[str, int]) -> list[list[str]]:
        """Group gene stable ids into entities: joined by Ensembl's gene history or an identical place, transitively.

        The rule of the stored meanings (:py:func:`idtrack.build.stored.meanings`), read from the graph: two stable ids
        are joined where an event of the history of one version of either names the other, or where two of their places
        (on their own assembly or carried onto a later one) are identical.
        """
        parent = {s: s for s in holders}

        def root(s: str) -> str:
            while parent[s] != s:
                parent[s] = parent[parent[s]]
                s = parent[s]
            return s

        def union(a: str, b: str) -> None:
            ra, rb = root(a), root(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

        by_place: dict[tuple, str] = {}
        for stable in sorted(holders):
            for version in self.versions_of(stable):
                if self.node_type(version) != ids.GENE:
                    continue
                for event in (*self.gene_events(version), *self.gene_events(version, reverse=True)):
                    for other in (ids.split(event.old)[0], ids.split(event.new)[0]):
                        if other in parent:
                            union(stable, other)
                for place in (*self.places(version), *self.carried_places(version)):
                    key = (place.assembly, place.region, place.strand, place.start, place.end)
                    if key in by_place:
                        union(stable, by_place[key])
                    else:
                        by_place[key] = stable
        groups: dict[str, list[str]] = {}
        for stable in sorted(holders):
            groups.setdefault(root(stable), []).append(stable)
        return [groups[r] for r in sorted(groups)]

    def genes_at_place(
        self, assembly: int, region: str, strand: int, start: int, end: int, release: int
    ) -> tuple[str, ...]:
        """Return the gene versions listed at a release at exactly this place, on their own assembly or carried onto it.

        Identical means one assembly, sequence region and strand, and the same first and last base; a place of an
        earlier assembly counts through its places carried onto this one by Ensembl's mapping
        (:py:meth:`carried_places`), at the releases of the place carried. Cost: binary searches in the place index
        and the rows returned.

        Args:
            assembly: The assembly (key of the organism table).
            region: The sequence region.
            strand: ``1`` or ``-1``.
            start: The first base.
            end: The last base.
            release: The release at which the gene lies there.

        Returns:
            tuple[str, ...]: The gene versions, by name.
        """
        self._release(release)
        store = self._frozen()
        found = store.place_index().identical(assembly, region, strand, start, end, release)
        return tuple(sorted(store.names[i] for i in found))

    def genes_overlapping(
        self, assembly: int, region: str, strand: int, start: int, end: int, release: int
    ) -> tuple[str, ...]:
        """Return the gene versions listed at a release whose place, own or carried, shares a base with these on the strand.

        Args: as :py:meth:`genes_at_place`.

        Returns:
            tuple[str, ...]: The gene versions, by name.
        """
        self._release(release)
        store = self._frozen()
        found = store.place_index().overlapping(assembly, region, strand, start, end, release)
        return tuple(sorted(store.names[i] for i in found))

    def place_class(self, one: str, release: int, other: str, other_release: int) -> str | None:
        """Return how near two gene versions lie at their releases: a key of :py:data:`idtrack.results.PLACE_CLASSES`.

        Their places at those releases are compared on one assembly; where their assemblies differ, a place of the
        earlier one through its places carried onto the later (:py:meth:`carried_places`). Of every pair compared the
        nearest class counts: ``identical`` (one region and strand, the same first and last base), ``half`` (on one
        region and strand each covers at least half of the other), ``overlap`` (a shared base on the strand), ``apart``
        (compared, and no pair shares a base on one strand of one region).
        Two places on different sequence regions are compared only where both genes lie on the reference sequence: a
        gene on a patch or an alternate locus (:py:meth:`is_non_reference`) is compared only on its own region.

        Args:
            one: A gene version.
            release: Its release.
            other: Another gene version.
            other_release: Its release.

        Returns:
            str | None: The class; ``None`` only where nothing compares them (a gene without a place at its release,
            or two assemblies that no mapping joins).

        Raises:
            UnknownIdentifierError: If a gene is not in the graph.
            UnknownReleaseError: If a release is not one of the graph.
        """

        def at(node: str, at_release: int) -> list[tuple[int, str, int, int, int]]:
            return [
                (p.assembly, p.region, p.strand, p.start, p.end) for p in self.places(node) if at_release in p.releases
            ]

        def carried(node: str, at_release: int) -> list[tuple[int, str, int, int, int]]:
            return [
                (p.assembly, p.region, p.strand, p.start, p.end)
                for p in self.carried_places(node)
                if at_release in p.releases
            ]

        self._release(release)
        self._release(other_release)
        # a pair on two sequence regions is compared only where both genes lie on the reference sequence; a patch or an
        # alternate locus is compared with what lies on its own region only
        outside = self.is_non_reference(one, release) or self.is_non_reference(other, other_release)
        mine, theirs = at(one, release), at(other, other_release)
        pairs = [
            (a, b)
            for first, second in (
                (mine, theirs),
                (carried(one, release), theirs),
                (mine, carried(other, other_release)),
            )
            for a in first
            for b in second
            if a[0] == b[0] and (a[1] == b[1] or not outside)
        ]
        classes = list(PLACE_CLASSES)
        best: int | None = classes.index("apart") if pairs else None
        for a, b in pairs:
            if a[1] != b[1] or a[2] != b[2]:
                continue
            shared = min(a[4], b[4]) - max(a[3], b[3]) + 1
            if shared <= 0:
                continue
            if a[3:] == b[3:]:
                found = 0
            elif 2 * shared >= a[4] - a[3] + 1 and 2 * shared >= b[4] - b[3] + 1:
                found = 1
            else:
                found = 2
            best = found if best is None else min(best, found)
        return None if best is None else classes[best]

    def assembly_relation(self, release: int, other_release: int) -> str:
        """Return how the assemblies of two releases relate: a key of :py:data:`idtrack.results.ASSEMBLY_RELATIONS`.

        ``same`` where one assembly serves both (:py:attr:`serving_assembly`); ``chain`` where Ensembl publishes a
        mapping of the earlier one onto the later, directly or through the assembly that follows the earlier one, as the
        build carries places (:py:attr:`idtrack.graph.GraphRecord.assembly_mappings`); else ``none``. Cost: a dictionary
        look-up.

        Raises:
            UnknownReleaseError: If a release is not one of the graph.
        """
        serving = self.serving_assembly
        for value in (release, other_release):
            if value not in serving:
                raise UnknownReleaseError(
                    f"Release {value!r} is not one of the graph ({self.first_release} to {self.snapshot_release}).",
                    argument="release",
                    value=value,
                )
        earlier, later = serving[min(release, other_release)], serving[max(release, other_release)]
        if earlier == later:
            return "same"
        found = self.__dict__.get("_c_assembly_relations")
        if found is None:
            record = self.record
            mappings = record.assembly_mappings if record is not None else {}
            found = self.__dict__["_c_assembly_relations"] = _assembly_relations(serving, mappings)
        return found.get((earlier, later), "none")

    def authority_links(
        self, node: str, relation: str | None = None, reverse: bool = False
    ) -> tuple[AuthorityLink, ...]:
        """Return what the naming authorities' own records state about a node (``reverse``: the statements that name it).

        Args:
            node: A node of the graph.
            relation: Only statements of this relation (a key of :py:data:`idtrack.results.AUTHORITY_RELATIONS`).
            reverse: Read the statements from the node they name.

        Returns:
            tuple[AuthorityLink, ...]: In stored order; :py:attr:`AuthorityLink.node` is the other end.

        Raises:
            UnknownIdentifierError: If the node is not in the graph.
            InvalidArgumentError: If *relation* is not a relation of the authorities' records.
        """
        relations = list(AUTHORITY_RELATIONS)
        if relation is not None and relation not in AUTHORITY_RELATIONS:
            raise InvalidArgumentError(
                f"`relation` must be one of {relations}, got {relation!r}.",
                argument="relation",
                value=relation,
                allowed=relations,
            )
        store = self._frozen()
        table = store.authority
        names = store.names
        found = []
        for j in table.rows_of(self._number(node), reverse):
            name = relations[int(table.relation[j])]
            if relation is not None and name != relation:
                continue
            other = int(table.src[j]) if reverse else int(table.dst[j])
            found.append(
                AuthorityLink(
                    table.sources[int(table.source[j])], name, names[other] if other >= 0 else None, int(table.date[j])
                )
            )
        return tuple(found)

    @property
    def identifier_schemes(self) -> dict[str, dict]:
        """The forms of each database's identifiers and the forms that embed another database's identifier.

        :py:attr:`idtrack.graph.GraphRecord.identifier_schemes`; empty for a graph made in memory.
        """
        record = self.record
        return dict(record.identifier_schemes) if record is not None else {}

    @property
    def census(self) -> dict:
        """For the gene ids the snapshot release no longer lists, which kinds of statement can speak.

        :py:attr:`idtrack.graph.GraphRecord.census` (counted by :py:func:`idtrack.graph.census.census`); empty for a
        graph made in memory and for a graph whose record holds none.
        """
        record = self.record
        return dict(record.census) if record is not None else {}

    # ------------------------------------------------------------------ inspection helpers

    def get_id_list(self, database: str, assembly: int, release: int) -> list[str]:
        """Return the identifiers of a database on an assembly at a release (scans every node; for tests).

        Args:
            database (str): An external database name, or an Ensembl node type (``ensembl_gene``,
                ``ensembl_transcript``, ``ensembl_translation``).
            assembly (int): Genome assembly key.
            release (int): Ensembl release.

        Returns:
            list[str]: Node names in the order of the graph; ``<id>.Void`` and ``<id>.Retired`` are left out.
        """
        store = self._frozen()
        form = ids.FORM_OF_ENSEMBL_TYPE.get(database)
        key = (database if form is None else _assembly_label(form, assembly), assembly, release)
        found = []
        for name in store.names:
            if self.is_backbone(name) and self._c_node(name).get("Version") in ids.SENTINEL_VERSIONS:
                continue
            try:
                trios = self.trios(name)
            except KeyError:
                continue
            if key in trios:
                found.append(name)
        return found

    # ------------------------------------------------------------------ files

    def save(self, path: str) -> None:
        """Write the graph to a file, atomically.

        The file is a NumPy ``.npz`` archive, deflated (no pickled objects): the node names, node types, edge arrays,
        the table of distinct connections with their release bit masks, the genes outside the reference sequence
        with their releases, the name indices, the spellings of the external ids, the places of the genes and those
        carried onto later assemblies (:py:meth:`carried_places`), Ensembl's assembly exceptions
        (:py:attr:`assembly_exceptions`), the versions of the accessions per link and release and the display names of
        the genes per release with the database each is filed under (:py:meth:`accession_versions`,
        :py:meth:`display_releases`), the tables of the graph's evidence (the members of ``_EVIDENCE_MEMBERS``: the
        groups of the gene events, the events of the parts, the holders of the parts, the labels with their records,
        the holders of the records, the meanings, the authorities' statements and the facts of every gene), and one
        JSON document with the graph's :py:attr:`record` and the tables computed from the content when it was built
        (the external ids that several genes share, the label families). It is written to a temporary file in the
        same folder and renamed, so an interrupted run leaves either the previous file or none, never a part of one.

        Args:
            path (str): File to write.

        Raises:
            IntegrityError: If the graph has no record (a graph made in memory), or holds edges or node attributes
                that the file cannot express (graphs made by hand with other attributes than a connection or a release
                pair).
        """
        store = self._frozen()
        record = self.record
        if record is None:
            raise IntegrityError("Only a built graph, which has a record of what it is, can be saved.")
        if store.other_attributes or store.node_overrides:
            raise IntegrityError(
                "Only graphs made of history edges and cross-reference edges, with nodes that carry nothing but "
                "their type, can be saved."
            )
        _ = self.shared_external_ids
        _ = self.label_families
        store.check_tables()
        for name in store.names:
            if _NAME_SEPARATOR in name:
                raise IntegrityError(f"A node name contains a NUL character: {name!r}.")
        if store.lower_hash is None:
            store.build_name_indices()

        databases: list[str] = []
        database_code: dict[str, int] = {}
        c_ptr, c_db, c_asm, c_mask = [0], [], [], []
        for connection in store.connections:
            for database, assembly, releases in connection.items:
                code = database_code.get(database)
                if code is None:
                    code = database_code[database] = len(databases)
                    databases.append(database)
                c_db.append(code)
                c_asm.append(assembly)
                c_mask.append(releases.mask)
            c_ptr.append(len(c_db))
        masks = _masks_to_words(c_mask)
        marked = sorted(store.non_reference)

        # The spellings per link as arrays (read without parsing JSON): key, database, the latest spelling, and the
        # other spellings with their releases; every text an index into one list of texts.
        spelling_items = sorted(store.spellings.items())
        texts: list[str] = []
        text_code: dict[str, int] = {}

        def code_of(text: str) -> int:
            code = text_code.get(text)
            if code is None:
                code = text_code[text] = len(texts)
                texts.append(text)
            return code

        s_key, s_db, s_latest, o_ptr, o_mask, o_text = [], [], [], [0], [], []
        for (i, target, db), (latest, otherwise) in spelling_items:
            code = database_code.get(db)
            if code is None:
                code = database_code[db] = len(databases)
                databases.append(db)
            s_key.append((i, target))
            s_db.append(code)
            s_latest.append(code_of(latest))
            for mask, text in otherwise:
                o_mask.append(mask)
                o_text.append(code_of(text))
            o_ptr.append(len(o_text))
        for text in texts:
            if _NAME_SEPARATOR in text:
                raise IntegrityError(f"A spelling contains a NUL character: {text!r}.")

        document = {
            "format_version": GRAPH_FORMAT_VERSION,
            "record": record.to_json(),
            "node_types": store.node_types,
            "databases": databases,
            "tables": {
                "shared_external_ids": _to_json(store.globals["shared_external_ids"]),
                "label_families": _to_json(store.globals["label_families"]),
                "place_regions": store.places.regions,
                "carried_regions": store.carried.regions,
                "version_databases": store.versions.databases,
                "display_databases": store.displays.databases,
                "key_databases": store.key_databases,
                "authority_sources": store.authority.sources,
                "facts_regions": store.gene_facts.regions if store.gene_facts is not None else [],
                "assembly_exceptions": [
                    [
                        row.assembly, row.region, row.start, row.end, row.type, row.ref_region, row.ref_start,
                        row.ref_end, row.ref_kind, [list(r) for r in row.releases.ranges()],
                        [list(c) for c in row.carried],
                    ]
                    for row in store.exceptions
                ],  # fmt: skip
            },
        }
        arrays = {
            "document": np.frombuffer(json.dumps(document, sort_keys=True).encode("utf-8"), dtype=np.uint8),
            "names": np.frombuffer(_NAME_SEPARATOR.join(store.names).encode("utf-8"), dtype=np.uint8),
            "s_key": np.asarray(s_key, dtype=np.int64).reshape(-1, 2),
            "s_db": np.asarray(s_db, dtype=np.int32),
            "s_latest": np.asarray(s_latest, dtype=np.int64),
            "s_texts": np.frombuffer(_NAME_SEPARATOR.join(texts).encode("utf-8"), dtype=np.uint8),
            "o_ptr": np.asarray(o_ptr, dtype=np.int64),
            "o_mask": _masks_to_words(o_mask),
            "o_text": np.asarray(o_text, dtype=np.int64),
            "ntype": store.ntype,
            "e_src": store.e_src,
            "e_dst": store.e_dst,
            "e_key": store.e_key,
            "e_kind": store.e_kind,
            "e_ref": store.e_ref,
            "in_order": store.in_order,
            "h_old": store.h_old,
            "h_new": store.h_new,
            "h_weight": store.h_weight,
            "c_ptr": np.asarray(c_ptr, dtype=np.int64),
            "c_db": np.asarray(c_db, dtype=np.int32),
            "c_asm": np.asarray(c_asm, dtype=np.int64),
            "c_mask": masks,
            "nonref_node": np.asarray(marked, dtype=np.int32),
            "nonref_mask": _masks_to_words([store.non_reference[i].mask for i in marked]),
            "lower_hash": store.lower_hash,
            "lower_idx": store.lower_idx,
            "separator_hash": store.separator_hash,
            "separator_idx": store.separator_idx,
            "p_node": store.places.node,
            "p_assembly": store.places.assembly,
            "p_region": store.places.region,
            "p_start": store.places.start,
            "p_end": store.places.end,
            "p_strand": store.places.strand,
            "p_mask": store.places.masks,
            "p_kind": store.places.kind,
            "q_node": store.carried.node,
            "q_assembly": store.carried.assembly,
            "q_region": store.carried.region,
            "q_start": store.carried.start,
            "q_end": store.carried.end,
            "q_strand": store.carried.strand,
            "q_mask": store.carried.masks,
            "q_kind": store.carried.kind,
            "v_source": store.versions.source,
            "v_target": store.versions.target,
            "v_database": store.versions.database,
            "v_version": store.versions.value,
            "v_mask": store.versions.masks,
            "d_source": store.displays.source,
            "d_target": store.displays.target,
            "d_database": store.displays.database,
            "d_mask": store.displays.masks,
            **_evidence_arrays(store, _mask_words(record)),
        }
        with replacing(path) as tmp:
            _write_arrays(tmp, arrays)

    @classmethod
    def load(
        cls, path: str, expect: Mapping[str, Any] | None = None, graph_settings: GraphSettings | None = None
    ) -> "TheGraph":
        """Read a graph file written by :py:meth:`save`. Needs no network, no table and no build module.

        Every table of the graph's evidence is checked as it is read (its dtypes, its row order, the nodes and codes
        it names), and the derived indexes are made: the order of each table by its other key (the parts of a gene,
        the records of a gene, the labels of a record, the events entering a part, the statements naming a node) and
        the index of places.

        Args:
            path (str): The graph file.
            expect (Mapping[str, Any] | None): Fields of the record that say which graph the file must hold (any of
                :py:data:`idtrack.graph.record.IDENTITY_FIELDS`), e.g. ``{"organism": "homo_sapiens",
                "primary_assembly": 38}``. See :py:meth:`idtrack.build.GraphMaker.graph_identity`.
            graph_settings (GraphSettings | None): The caches and the hyper-connectivity threshold of this graph;
                ``None`` for the defaults.

        Returns:
            TheGraph: The frozen graph.

        Raises:
            ArgumentTypeError: If *graph_settings* is not a :py:class:`idtrack.settings.GraphSettings`.
            GraphFileError: If there is no such file or it cannot be read as a graph file.
            GraphMismatchError: If the file was written by another version of the graph format, or differs from
                ``expect`` (the message names the fields).
        """
        check_graph_settings(graph_settings)
        if not os.path.isfile(path):
            raise GraphFileError(f"No graph file at `{path}`.", path)
        try:
            arrays = _read_arrays(path)
            document = json.loads(arrays["document"].tobytes().decode("utf-8"))
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, EOFError, zlib.error) as error:
            raise GraphFileError(
                f"`{path}` cannot be read as an IDTrack graph file ({type(error).__name__}: {error}). {_REBUILD_HINT}",
                path,
            ) from error
        if not isinstance(document, dict) or document.get("format_version") != GRAPH_FORMAT_VERSION:
            found = document.get("format_version") if isinstance(document, dict) else None
            raise GraphMismatchError(
                f"`{path}` has graph format version {found!r}; this version of IDTrack reads version "
                f"{GRAPH_FORMAT_VERSION}. {_REBUILD_HINT}",
                path,
            )
        try:
            record = GraphRecord.from_json(document["record"])
        except (KeyError, IntegrityError) as error:
            raise GraphFileError(
                f"`{path}` does not hold the record of a graph file of format version {GRAPH_FORMAT_VERSION} "
                f"({type(error).__name__}: {error}). {_REBUILD_HINT}",
                path,
            ) from error
        if expect:
            identity = record.identity()
            differing = {k: (identity.get(k), v) for k, v in expect.items() if identity.get(k) != _to_json(v)}
            if differing:
                details = "; ".join(
                    f"{k}: file has {have!r}, asked for {want!r}" for k, (have, want) in differing.items()
                )
                raise GraphMismatchError(
                    f"The graph file `{path}` is not the graph that was asked for ({details}). Ask for the graph "
                    f"that the file holds, or build this one. {_REBUILD_HINT}",
                    path,
                )

        try:
            names = arrays["names"].tobytes().decode("utf-8").split(_NAME_SEPARATOR) if len(arrays["ntype"]) else []
            databases = document["databases"]
            c_ptr, c_db, c_asm = arrays["c_ptr"].tolist(), arrays["c_db"].tolist(), arrays["c_asm"].tolist()
            mask_values = _words_to_masks(arrays["c_mask"])
            connections = [
                Connection.of((databases[c_db[j]], c_asm[j], ReleaseSet.from_mask(mask_values[j])) for j in range(a, b))
                for a, b in zip(c_ptr, c_ptr[1:])
            ]
            store = _Store(
                names, document["node_types"], arrays["ntype"], arrays["e_src"], arrays["e_dst"], arrays["e_key"],
                arrays["e_kind"], arrays["e_ref"], arrays["in_order"], arrays["h_old"], arrays["h_new"],
                arrays["h_weight"], connections,
            )  # fmt: skip
            store.lower_hash, store.lower_idx = arrays["lower_hash"], arrays["lower_idx"]
            store.separator_hash, store.separator_idx = arrays["separator_hash"], arrays["separator_idx"]
            tables = document["tables"]
            store.globals = {
                "shared_external_ids": {str(k): int(v) for k, v in tables["shared_external_ids"].items()},
                "label_families": {str(k): int(v) for k, v in tables["label_families"].items()},
                **_globals_of(record),
            }
            texts = arrays["s_texts"].tobytes().decode("utf-8").split(_NAME_SEPARATOR) if len(arrays["s_db"]) else []
            others = list(zip(_words_to_masks(arrays["o_mask"]), [texts[k] for k in arrays["o_text"].tolist()]))
            ptr = arrays["o_ptr"].tolist()
            store.spellings = dict(
                zip(
                    [
                        (i, target, databases[db])
                        for (i, target), db in zip(arrays["s_key"].tolist(), arrays["s_db"].tolist())
                    ],
                    [
                        (texts[latest], tuple(others[start:end]))
                        for latest, start, end in zip(arrays["s_latest"].tolist(), ptr, ptr[1:])
                    ],
                )
            )
            marked = arrays["nonref_node"].tolist()
            if any(not 0 <= i < store.n for i in marked):
                raise ValueError("a gene outside the reference sequence is not a node of the file")
            store.non_reference = dict(
                zip(marked, (ReleaseSet.from_mask(mask) for mask in _words_to_masks(arrays["nonref_mask"])))
            )
            store.places = _Places(
                arrays["p_node"], arrays["p_assembly"], arrays["p_region"], arrays["p_start"], arrays["p_end"],
                arrays["p_strand"], arrays["p_mask"], list(tables["place_regions"]), arrays["p_kind"],
            )  # fmt: skip
            store.carried = _Places(
                arrays["q_node"], arrays["q_assembly"], arrays["q_region"], arrays["q_start"], arrays["q_end"],
                arrays["q_strand"], arrays["q_mask"], list(tables["carried_regions"]), arrays["q_kind"],
            )  # fmt: skip
            for table in (store.places, store.carried):
                if len(table) and not (0 <= int(table.node[0]) and int(table.node[-1]) < store.n):
                    raise ValueError("a place belongs to no node of the file")
            store.exceptions = tuple(
                AssemblyException(
                    int(row[0]), str(row[1]), int(row[2]), int(row[3]), str(row[4]), str(row[5]), int(row[6]),
                    int(row[7]), str(row[8]), ReleaseSet.of(r for a, b in row[9] for r in range(int(a), int(b) + 1)),
                    tuple((int(c[0]), str(c[1]), int(c[2]), int(c[3])) for c in row[10]),
                )
                for row in tables["assembly_exceptions"]
            )  # fmt: skip
            store.versions = _LinkMarks(
                arrays["v_source"], arrays["v_target"], arrays["v_database"], arrays["v_version"], arrays["v_mask"],
                list(tables["version_databases"]),
            )  # fmt: skip
            store.displays = _LinkMarks(
                arrays["d_source"], arrays["d_target"], arrays["d_database"], np.zeros(len(arrays["d_source"]), np.int32),
                arrays["d_mask"], list(tables["display_databases"]),
            )  # fmt: skip
            for marks in (store.versions, store.displays):
                if len(marks) and not (
                    0 <= int(marks.source[0])
                    and int(marks.source[-1]) < store.n
                    and 0 <= int(marks.target.min())
                    and int(marks.target.max()) < store.n
                ):
                    raise ValueError("a version or a display name belongs to no link of the file")
            missing = sorted(set(_EVIDENCE_MEMBERS) - set(arrays))
            if missing:
                raise KeyError(missing[0])
            _read_evidence(store, arrays, tables, _mask_words(record))
        except (KeyError, IndexError, TypeError, ValueError, IntegrityError) as error:
            raise GraphFileError(
                f"`{path}` does not hold what a graph file of format version {GRAPH_FORMAT_VERSION} holds "
                f"({type(error).__name__}: {error}). {_REBUILD_HINT}",
                path,
            ) from error

        graph = cls()
        if graph_settings is not None:
            graph.graph_settings = graph_settings
        graph._record = record
        graph.available_forms = list(record.forms)
        graph._install(store)
        store.place_index()
        return graph

    @classmethod
    def _from_store(cls, store: _Store, record: GraphRecord) -> "TheGraph":
        """Make a frozen graph from a store and its record (used by the builder)."""
        graph = cls()
        graph._record = record
        graph.available_forms = list(record.forms)
        if store.gene_groups is None or store.part_holders is None or store.gene_facts is None:
            raise IntegrityError("A built graph holds every table of its evidence.")
        store.check_tables(_mask_words(record))
        graph._install(store)
        store.place_index()
        return graph

    def _with_record(self, record: GraphRecord) -> None:
        """Replace the record of a built graph by its final one (used by the builder once the graph's tables exist)."""
        self.__dict__["_record"] = record
        rev = self.__dict__.get("rev")
        if rev is not None:
            rev.__dict__["_record"] = record


#: The members of a graph file that hold the tables of the graph's evidence, with their dtypes and dimensions.
_EVIDENCE_MEMBERS: dict[str, tuple[Any, int]] = {
    **{name: (np.int32, 1) for name in ("h_fork", "hf_size", "h_merge", "hm_size")},
    **{name: (np.int32, 1) for name in ("pe_old", "pe_new", "pe_old_release", "pe_new_release")},
    "pe_level": (np.int8, 1),
    "pe_score": (np.float64, 1),
    **{name: (np.int32, 1) for name in ("pe_fork", "pf_size", "pe_merge", "pm_size")},
    **{name: (np.int32, 1) for name in ("hp_part", "hp_gene", "hp_via")},
    "hp_mask": (np.uint64, 2),
    **{name: (np.int32, 1) for name in ("kl_label", "kl_label_db", "kl_key", "kl_db")},
    "kl_mask": (np.uint64, 2),
    **{name: (np.int32, 1) for name in ("hk_key", "hk_db", "hk_object", "hk_gene")},
    "hk_mask": (np.uint64, 2),
    "hk_own": (np.uint64, 2),
    **{name: (np.int32, 1) for name in ("mn_label", "mn_db", "mn_key", "mn_key_db", "mn_gene")},
    "mn_mask": (np.uint64, 2),
    "au_src": (np.int32, 1),
    "au_dst": (np.int32, 1),
    "au_source": (np.int16, 1),
    "au_relation": (np.int8, 1),
    "au_date": (np.int32, 1),
    "facts_gene": (np.int32, 1),
    "facts_alive": (np.uint64, 2),
    "facts_outside": (np.uint64, 2),
    "facts_flags": (np.uint8, 1),
    "facts_seg_gene": (np.int32, 1),
    "facts_seg_kind": (np.int8, 1),
    "facts_seg_assembly": (np.int32, 1),
    "facts_seg_region": (np.int32, 1),
    "facts_seg_start": (np.int64, 1),
    "facts_seg_end": (np.int64, 1),
    "facts_seg_strand": (np.int8, 1),
    "facts_seg_mask": (np.uint64, 2),
    "facts_seq_gene": (np.int32, 1),
    "facts_seq_kind": (np.int8, 1),
    "facts_seq_name": (np.int32, 1),
    "facts_join_a": (np.int32, 1),
    "facts_join_b": (np.int32, 1),
}


def _evidence_arrays(store: _Store, words: int) -> dict[str, np.ndarray]:
    """Return the members of a graph file that hold the tables of the graph's evidence (:py:data:`_EVIDENCE_MEMBERS`).

    Every release mask is written in the graph's one width (:py:func:`_mask_words`), a table without rows too.
    """
    groups, events, holders = store.gene_groups, store.part_events, store.part_holders
    labels, keys, meanings, authority, facts = (
        store.key_labels, store.key_holders, store.meanings, store.authority, store.gene_facts,
    )  # fmt: skip
    if groups is None or holders is None or facts is None:
        raise IntegrityError("A graph is saved with every table of its evidence.")
    arrays = {
        "h_fork": groups.fork, "hf_size": groups.fork_size, "h_merge": groups.merge, "hm_size": groups.merge_size,
        "pe_old": events.old, "pe_new": events.new, "pe_old_release": events.old_release,
        "pe_new_release": events.new_release, "pe_level": events.level, "pe_score": events.score,
        "pe_fork": events.fork,
        "pf_size": events.fork_size, "pe_merge": events.merge, "pm_size": events.merge_size,
        "hp_part": holders.part, "hp_gene": holders.gene, "hp_via": holders.via, "hp_mask": holders.masks,
        "kl_label": labels.label, "kl_label_db": labels.label_db, "kl_key": labels.key, "kl_db": labels.db,
        "kl_mask": labels.masks,
        "hk_key": keys.key, "hk_db": keys.db, "hk_object": keys.object, "hk_gene": keys.gene, "hk_mask": keys.masks,
        "hk_own": keys.own,
        "mn_label": meanings.label, "mn_db": meanings.db, "mn_key": meanings.key, "mn_key_db": meanings.key_db,
        "mn_gene": meanings.gene, "mn_mask": meanings.masks,
        "au_src": authority.src, "au_dst": authority.dst, "au_source": authority.source,
        "au_relation": authority.relation, "au_date": authority.date,
        "facts_gene": facts.gene, "facts_alive": facts.alive, "facts_outside": facts.outside,
        "facts_flags": facts.flags, "facts_seg_gene": facts.seg_gene, "facts_seg_kind": facts.seg_kind,
        "facts_seg_assembly": facts.seg_assembly, "facts_seg_region": facts.seg_region,
        "facts_seg_start": facts.seg_start, "facts_seg_end": facts.seg_end, "facts_seg_strand": facts.seg_strand,
        "facts_seg_mask": facts.seg_mask, "facts_seq_gene": facts.seq_gene, "facts_seq_kind": facts.seq_kind,
        "facts_seq_name": facts.seq_name, "facts_join_a": facts.join_a, "facts_join_b": facts.join_b,
    }  # fmt: skip
    if set(arrays) != set(_EVIDENCE_MEMBERS):
        raise IntegrityError("The members of the evidence written differ from those of the format.")
    for name, (_dtype, dimensions) in _EVIDENCE_MEMBERS.items():
        if dimensions == 2:
            masks = arrays[name]
            if masks.shape[1] > words and bool(np.any(masks[:, words:])):
                raise IntegrityError(f"`{name}` holds a release after the graph's last.")
            widened = np.zeros((len(masks), words), dtype=np.uint64)
            width = min(words, masks.shape[1])
            widened[:, :width] = masks[:, :width]
            arrays[name] = widened
    return arrays


def _mask_words(record: GraphRecord) -> int:
    """Return the number of 64-bit words of every release mask of a graph's evidence: one per graph."""
    return int(record.snapshot_release) // 64 + 1


def _read_evidence(store: _Store, arrays: Mapping[str, np.ndarray], tables: Mapping[str, Any], words: int) -> None:
    """Read the tables of the graph's evidence from the members of a graph file into the store.

    Args:
        store: The store being read.
        arrays: The members of the file.
        tables: The text tables of the file's document.
        words: The number of 64-bit words of every release mask of the tables (:py:func:`_mask_words`).

    Raises:
        ValueError: If a member has another dtype or shape than the format's.
        IntegrityError: If a table is out of order, names what the graph does not have, or its masks are of another
            width than the graph's.
    """
    for name, (dtype, dimensions) in _EVIDENCE_MEMBERS.items():
        array = arrays[name]
        if array.dtype != np.dtype(dtype) or array.ndim != dimensions:
            raise ValueError(
                f"`{name}` is {array.dtype} of {array.ndim} dimensions, not {np.dtype(dtype)} of {dimensions}"
            )
    a = arrays
    databases = [str(name) for name in tables["key_databases"]]
    store.gene_groups = _EventGroups(a["h_fork"], a["hf_size"], a["h_merge"], a["hm_size"])
    store.part_events = _PartEvents(
        a["pe_old"], a["pe_new"], a["pe_old_release"], a["pe_new_release"], a["pe_level"], a["pe_score"], a["pe_fork"],
        a["pf_size"], a["pe_merge"], a["pm_size"],
    )  # fmt: skip
    store.part_holders = _PartHolders(a["hp_part"], a["hp_gene"], a["hp_via"], a["hp_mask"])
    store.key_labels = _KeyLabels(a["kl_label"], a["kl_label_db"], a["kl_key"], a["kl_db"], a["kl_mask"], databases)
    store.key_holders = _KeyHolders(
        a["hk_key"], a["hk_db"], a["hk_object"], a["hk_gene"], a["hk_mask"], a["hk_own"], databases
    )
    store.meanings = _Meanings(
        a["mn_label"], a["mn_db"], a["mn_key"], a["mn_key_db"], a["mn_gene"], a["mn_mask"], databases
    )
    store.authority = _AuthorityLinks(
        a["au_src"], a["au_dst"], a["au_source"], a["au_relation"], a["au_date"],
        [str(name) for name in tables["authority_sources"]], len(AUTHORITY_RELATIONS),
    )  # fmt: skip
    store.gene_facts = _GeneFacts(
        a["facts_gene"], a["facts_alive"], a["facts_outside"], a["facts_flags"], a["facts_seg_gene"],
        a["facts_seg_kind"], a["facts_seg_assembly"], a["facts_seg_region"], a["facts_seg_start"], a["facts_seg_end"],
        a["facts_seg_strand"], a["facts_seg_mask"], a["facts_seq_gene"], a["facts_seq_kind"], a["facts_seq_name"],
        a["facts_join_a"], a["facts_join_b"], [str(name) for name in tables["facts_regions"]],
    )  # fmt: skip
    store.check_tables(words)


def _assembly_relations(
    serving: Mapping[int, int], mappings: Mapping[str, Mapping[str, Any]]
) -> dict[tuple[int, int], str]:
    """Return ``chain`` or ``none`` for every ordered pair of the assemblies that serve releases, the earlier first.

    ``chain`` where Ensembl publishes a mapping of the earlier onto the later, or of the earlier onto the assembly that
    follows it and from there on (as the build carries places: :py:func:`idtrack.build.builder._carry`).
    """
    first: dict[int, int] = {}
    for release, assembly in serving.items():
        first[int(assembly)] = min(first.get(int(assembly), int(release)), int(release))
    order = sorted(first, key=first.__getitem__)
    chains = {(int(m["from"]), int(m["to"])) for m in mappings.values()}

    def carried(earlier: int, later: int) -> bool:
        if (earlier, later) in chains:
            return True
        following = order[order.index(earlier) + 1 :]
        if not following or following[0] == later or (earlier, following[0]) not in chains:
            return False
        return carried(following[0], later)

    return {
        (earlier, later): "chain" if carried(earlier, later) else "none"
        for position, earlier in enumerate(order)
        for later in order[position + 1 :]
    }


def _globals_of(record: GraphRecord) -> dict[str, Any]:
    """Return the graph-wide tables that a record states: the databases per assembly and their forms."""
    per_assembly = {int(a): set(names) for a, names in record.external_databases.items()}
    return {
        "available_external_databases": set().union(*per_assembly.values()) if per_assembly else set(),
        "available_genome_assemblies": set(record.releases_per_assembly),
        "available_external_databases_assembly": per_assembly,
        "external_database_connection_form": dict(record.connection_form),
    }


__all__ = ["GRAPH_FORMAT_VERSION", "TheGraph"]
