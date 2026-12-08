"""The public API of IDTrack: open a graph, convert identifiers, date and join lists, describe the graph, look up names.

An :py:class:`API` holds one loaded graph (one organism, one snapshot release) and nothing else that changes between
calls: every conversion is a function of its arguments and the graph, every result is a frozen dataclass of
:py:mod:`idtrack.results` with a strict-JSON ``to_dict()``, and every argument is checked once, here, before any
search starts. A wrong argument raises an :py:class:`idtrack.errors.InputError` that names it and the accepted
values; nothing else is the caller's fault.

Loading a graph file (:py:meth:`API.load`, or by its name: :py:meth:`API.open`) reads that one file and nothing else:
no network, no table, and none of the build stack (pandas, h5py, PyMySQL, PyYAML) is imported. Fetching a released
graph (:py:meth:`API.fetch`) and building one (:py:meth:`API.build`) are their own calls.

Conversions only read the graph, so several threads may convert at once with the same answers as one; the search
holds the interpreter lock, so a server scales with processes, not threads.
"""

from __future__ import annotations

import dataclasses
import functools
import logging
import re
import string
import time
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from idtrack import _arguments, _gene_life, ids, notes, organisms, output, reading
from idtrack.engine import decide as engine_decide
from idtrack.engine import evidence as engine_evidence
from idtrack.engine.track import _KIND_RANK, Conversion, Track
from idtrack.errors import (
    ArgumentTypeError,
    GraphMismatchError,
    InactiveAtReleaseError,
    InputError,
    InvalidArgumentError,
    MissingValueError,
    SearchBudgetExceededError,
    UnknownReleaseError,
)
from idtrack.graph import GRAPH_FORMAT_VERSION, files
from idtrack.graph.graph import TheGraph
from idtrack.graph.names import Readings
from idtrack.graph.types import RecordKey, served_mask
from idtrack.reading import Reading, is_missing_value, read_identifier
from idtrack.releases import ReleaseRange, release_date
from idtrack.results import (
    STATUS_NOTE_CODES,
    AssemblyDescription,
    Candidate,
    ConversionResult,
    ConversionTable,
    Crosswalk,
    ErrorInfo,
    ExplainedPath,
    GeneLife,
    GeneList,
    GraphDescription,
    JoinReport,
    ListDate,
    NameMatch,
    Note,
    OtherReading,
    Provenance,
    ReleaseDate,
    SharedIdentifierCheck,
    SymbolSource,
    VocabularyCard,
    VocabularyMap,
)
from idtrack.settings import GraphSettings, SearchSettings, check_graph_settings, check_search

if TYPE_CHECKING:
    from idtrack.build.database_manager import DatabaseManager

_PACKAGE_LOGGER = "idtrack"
_HANDLER_MARK = "_idtrack_console_handler"

# The explained path of a result without a path (asked for with `explain`): no node, no step.
_NO_PATH = ExplainedPath(nodes=(), steps=())


def _range(release: int | ReleaseRange | None) -> ReleaseRange | None:
    """Return a release as a range of one release, a range as it is (``None`` for none)."""
    if release is None or isinstance(release, ReleaseRange):
        return release
    return ReleaseRange(release, release)


def _public(node: str | None) -> str | None:
    """Return a node as results name it (without the graph's synonym prefix, no part of any identifier)."""
    return None if node is None else ids.public_name(node)


def _best_genes(conversion: Conversion | None) -> tuple[str, ...]:
    """Return the genes of a conversion's best answer, ascending (empty without one)."""
    if conversion is None:
        return ()
    return tuple(sorted({candidate.gene for candidate in conversion.candidates if candidate.best}))


def _asked(to_database: str) -> str | None:
    """Return the database a conversion asked for, ``None`` for Ensembl genes (no database of ids)."""
    return None if to_database in (ids.GENE, ids.BASE_GENE) else to_database


def _without_path(result: ConversionResult, explain: bool) -> ConversionResult:
    """Return a result as a caller asked for it: with its path (*explain*), or without it and its indices into it."""
    if explain:
        return result
    return dataclasses.replace(
        result,
        path=None,
        candidates=tuple(
            c if not c.path and not c.final_path else dataclasses.replace(c, path=(), final_path=())
            for c in result.candidates
        ),
    )


def _tie_of_readings(conversions: list[Conversion]) -> Conversion:
    """Join the conversions of several readings of one identifier into one answer.

    The readings exist at one release (:py:meth:`idtrack.graph.TheGraph.readings`). The best answer of every reading
    whose answer rests on the strongest kind of statement among them (:py:attr:`idtrack.engine.Conversion.first`: a
    reading answered by Ensembl's record before one answered by a shared identifier) belongs to the answer; a tie when
    that holds more than one pair. The first conversion's own fields stay; the candidates follow, each pair once (best
    where one reading has it best), the best first (in the order of the readings, each reading's own order kept) and
    the others in the order of the readings, with their explained paths joined into one (nodes, steps, and the links
    through a shared identifier each search considered, each pair of genes once), their rows of evidence and their
    record's answers. The agreement is computed over the rows of the genes read the best answer rests on, and the
    fork over every row, as :py:func:`idtrack.engine.evidence.verify` reads them.
    Only readings whose answer is of the same kind as the first's (targets in the final database, or genes standing in
    for them) join it.

    Args:
        conversions: The conversions with candidates, the reading taken first.

    Returns:
        Conversion: The joined conversion.
    """
    first = conversions[0]
    joined = [c for c in conversions if c.no_target == first.no_target and c.final_database == first.final_database]

    def strength(conversion: Conversion) -> int:
        return _KIND_RANK.get(conversion.first or "", len(_KIND_RANK))

    lead = min(strength(c) for c in joined)
    leading = [c for c in joined if strength(c) == lead]
    found: dict[tuple[str, str], Candidate] = {}
    nodes: list = []
    steps: list = []
    step_index: dict = {}
    node_ids: set[str] = set()
    bridges: dict[tuple[str, str], SharedIdentifierCheck] = {}
    for conversion in joined:
        remap: list[int] = []
        if conversion.path is not None:
            for node in conversion.path.nodes:
                if node.id not in node_ids:
                    node_ids.add(node.id)
                    nodes.append(node)
            for check in conversion.path.shared_identifiers:
                have = bridges.get((check.source, check.target))
                if have is not None and have != check:
                    check = dataclasses.replace(
                        have,
                        taken=have.taken or check.taken,
                        through=tuple(sorted(set(have.through) | set(check.through))),
                    )
                bridges[(check.source, check.target)] = check
            for step in conversion.path.steps:
                if step not in step_index:
                    step_index[step] = len(steps)
                    steps.append(step)
                remap.append(step_index[step])
        for candidate in conversion.candidates:
            key = (candidate.gene, candidate.target)
            best = candidate.best and strength(conversion) == lead
            if key in found and (found[key].best or not best):
                continue  # each pair once: where a reading has it best, as that reading has it
            found[key] = (
                dataclasses.replace(
                    candidate,
                    best=best,
                    path=tuple(remap[i] for i in candidate.path),
                    final_path=tuple(remap[i] for i in candidate.final_path),
                )
                if conversion.path is not None
                else dataclasses.replace(candidate, best=best)
            )
    # the best in the order of the readings, each reading's own order kept (the id read first in the first exception's
    # tie, then Ensembl's score, then id), then the others
    candidates = tuple([c for c in found.values() if c.best] + [c for c in found.values() if not c.best])
    read_of: dict[str, str] = {}
    for c in leading:
        for gene, entry in zip(c.answer_genes, c.answer_read):
            read_of.setdefault(gene, entry)
    answer_genes = tuple(read_of)
    answer_read = tuple(read_of.values())
    best_genes = list(answer_genes) or list(dict.fromkeys(c.gene for c in candidates if c.best))
    tie = len(best_genes) > 1 or len({(c.gene, c.target) for c in candidates if c.best}) > 1
    evidence = tuple(dict.fromkeys(row for c in joined for row in c.evidence))
    if len(leading) == 1:
        decided_by, agreed = leading[0].decided_by, (
            leading[0].agreement,
            leading[0].origins_for,
            leading[0].origins_against,
        )
    else:
        # the agreement over the rows of the genes read the answer rests on, as evidence.verify reads them
        decided_by = "tie" if len(best_genes) > 1 else leading[0].decided_by
        read = set(answer_read) or {c.entry_gene for c in candidates if c.best and c.entry_gene is not None}
        agreed = engine_evidence.agreement(
            engine_decide.named((row for row in evidence if row.entry_gene in read), leading[0].assembly_relation),
            best_genes,
        )
    stated = [c.record_answer for c in conversions if c.record_answer is not None]
    return dataclasses.replace(
        first,
        record_answer=tuple(sorted(set().union(*stated))) if stated else None,
        from_databases=tuple(sorted(set().union(*(c.from_databases for c in joined)))),
        candidates=candidates,
        tie=tie,
        decided_by=decided_by,
        agreement=agreed[0],
        origins_for=agreed[1],
        origins_against=agreed[2],
        first=leading[0].first,
        evidence=evidence,
        answer_genes=answer_genes,
        answer_read=answer_read,
        fork=engine_evidence.forked(evidence, best_genes),
        route=engine_evidence.route(evidence, best_genes),
        alternative_locus_genes=tuple(sorted(set().union(*(c.alternative_locus_genes for c in joined)))),
        no_target_genes=tuple(sorted(set().union(*(c.no_target_genes for c in joined)))),
        path=(
            None
            if first.path is None
            else ExplainedPath(
                nodes=tuple(nodes),
                steps=tuple(steps),
                shared_identifiers=tuple(bridges[pair] for pair in sorted(bridges)),
            )
        ),
    )


class API:
    """The public interface of IDTrack over one loaded graph.

    Make one with :py:meth:`fetch` (a released graph, fetched by name into the repository), :py:meth:`open` (a graph
    by its name in the repository: an organism, ``<organism>@<release>``, a content digest or a file), :py:meth:`load`
    (a graph file), :py:meth:`build` (from Ensembl, or the file of the same graph in a local repository) or
    ``API(graph)`` (a graph in memory).

    Attributes:
        graph (TheGraph): The graph.
        engine (Track): The conversion engine over the graph.
    """

    def __init__(self, graph: TheGraph, *, search: SearchSettings | None = None) -> None:
        """Hold a graph.

        Args:
            graph: The graph (:py:meth:`idtrack.graph.TheGraph.load`, or built by :py:class:`idtrack.build.GraphMaker`).
            search: The default search settings; ``None`` for the defaults of :py:class:`idtrack.settings.SearchSettings`.

        Raises:
            ArgumentTypeError: If *graph* is not a :py:class:`idtrack.graph.TheGraph`, or *search* not a
                :py:class:`idtrack.settings.SearchSettings`.
        """
        if not isinstance(graph, TheGraph):
            raise ArgumentTypeError(
                f"`graph` must be an IDTrack graph (TheGraph), got {type(graph).__name__}; load a file with "
                "`API.load(path)`.",
                argument="graph",
            )
        self.log = logging.getLogger(__name__)
        self.graph = graph
        self.engine = Track(graph, search)

    @property
    def search(self) -> SearchSettings:
        """The default budget and bridge rules of a conversion (the engine's; a call can give its own budget).

        Returns:
            SearchSettings: The settings.
        """
        return self.engine.search

    # ------------------------------------------------------------------------------------------------------------
    # Loading and building

    @classmethod
    def load(
        cls, path: str, *, search: SearchSettings | None = None, graph_settings: GraphSettings | None = None
    ) -> API:
        """Load the graph in a file. Never builds, never uses the network, never imports the build stack.

        The file's own record says which graph it holds (organism, window, selection of external databases); it is
        checked against the format this version of IDTrack reads and against the organism table of this process
        (an organism registered otherwise than when the graph was built would order its assemblies otherwise).

        Args:
            path: The graph file (``graph_<organism>_assembly<key>_min<first>_max<last>.npz``).
            search: The default search settings of the API; ``None``: the defaults of
                :py:class:`idtrack.settings.SearchSettings`.
            graph_settings: The caches and hyper-connectivity threshold of the graph; ``None``: the defaults of
                :py:class:`idtrack.settings.GraphSettings`.

        Returns:
            API: An API over the graph.

        Raises:
            ArgumentTypeError: If *path* is not a string or path-like, or *search* or *graph_settings* is not of its
                class.
            idtrack.errors.GraphFileError: If there is no such file or it cannot be read as a graph file.
            idtrack.errors.GraphMismatchError: If the file is of another format, or its organism is not registered as
                it was when the graph was built.
            idtrack.errors.UnknownOrganismError: If the graph's organism is not in the organism table.
        """
        path = _arguments.path(path, "path")
        check_graph_settings(graph_settings)
        check_search(search)
        graph = TheGraph.load(path, graph_settings=graph_settings)
        record = graph.record
        organism = organisms.check_organism(graph.organism)
        if record is not None and record.organism_table_fingerprint != files.table_fingerprint(organism):
            raise GraphMismatchError(
                f"The graph file `{path}` was built with another organism table for {organism} (its assemblies, "
                "their releases or their order differ from `idtrack.organisms.ORGANISM_TABLE` of this process); "
                "build the graph again with this table.",
                path,
            )
        return cls(graph, search=search)

    @classmethod
    def open(
        cls,
        graph: str,
        *,
        repository: str | None = None,
        search: SearchSettings | None = None,
        graph_settings: GraphSettings | None = None,
    ) -> API:
        """Load a graph by its name: a file path, an organism, ``<organism>@<release>`` or a content digest.

        The name is resolved in the repository without the network (:py:func:`idtrack.catalogue.resolve`): an
        organism (at a release) names the released graph of this version's catalogue (for an organism alone, the newest
        snapshot it lists), which the repository must hold with the catalogue's content digest; ``idtrack fetch``
        (:py:meth:`fetch`) puts it there. Where the catalogue lists no graph of the organism (at that release), the
        name means the graph :py:meth:`build` writes for the organism's whole window (for an organism alone, the
        newest snapshot the repository holds). A content digest names the one graph of the catalogue or of the
        repository whose digest starts with it. The graph is then loaded as :py:meth:`load` loads it.

        Args:
            graph: The name of the graph (``"human"``, ``"human@116"``, ``"0c48a186f46a"``, or a file).
            repository: The folder of graph files; ``None``: the environment variable ``IDTRACK_REPOSITORY``, else
                ``idtrack_cache``.
            search: The default search settings of the API (as in :py:meth:`load`).
            graph_settings: The caches and hyper-connectivity threshold of the graph (as in :py:meth:`load`).

        Returns:
            API: An API over the graph.

        Raises:
            idtrack.errors.GraphFileError: If the repository does not hold the graph (the message names the command that
                fetches or builds it), or the file cannot be read as a graph file.
            idtrack.errors.GraphMismatchError: If the repository holds another graph under the released graph's name,
                or the file is of another format or organism table (:py:meth:`load`).
            idtrack.errors.ArgumentTypeError: If *graph* is not a string, or another argument is not of its type.
            idtrack.errors.InvalidArgumentError: If the name is none of the forms of a graph's name, or a digest's start
                fits several graphs.
            idtrack.errors.UnknownOrganismError: If the name names no organism of the organism table.
        """
        from idtrack import catalogue

        return cls.load(catalogue.resolve(graph, repository), search=search, graph_settings=graph_settings)

    @classmethod
    def fetch(
        cls,
        organism: str | None = None,
        release: int | None = None,
        *,
        digest: str | None = None,
        repository: str | None = None,
        source: str | None = None,
        search: SearchSettings | None = None,
        graph_settings: GraphSettings | None = None,
    ) -> API:
        """Fetch a released graph into the repository (unless it holds it already) and load it.

        The graph is one of this version's catalogue (:py:func:`idtrack.catalogue.catalogue`), named by its organism
        (and snapshot release; ``None``: the newest listed) or by its content digest. The file is downloaded from the
        catalogue's addresses (the assets of the GitHub release that published it), or copied from *source* (a
        mirror), and is accepted only when the content digest computed from its content is the catalogue's
        (:py:func:`idtrack.catalogue.fetch`). A repository that holds the graph already is not fetched from again.
        Among the calls that make an API, only this one and :py:meth:`build` use the network.

        Args:
            organism: The organism (``"human"``, ``"homo_sapiens"``, ...), or ``None`` with *digest*.
            release: The graph's snapshot release; ``None``: the newest the catalogue lists for the organism.
            digest: The content digest (its first 12 characters or more), instead of *organism*.
            repository: The folder of graph files, made if missing; ``None``: the environment variable
                ``IDTRACK_REPOSITORY``, else ``idtrack_cache``.
            source: A mirror to fetch from instead of the catalogue's addresses: a folder, a ``file://`` address, an
                ``https://`` address of the folder of the graph files, or the address of the file itself.
            search: The default search settings of the API (as in :py:meth:`load`).
            graph_settings: The caches and hyper-connectivity threshold of the graph (as in :py:meth:`load`).

        Returns:
            API: An API over the graph.

        Raises:
            idtrack.errors.InputError: If the catalogue lists no such graph (an
                :py:class:`~idtrack.errors.UnknownReleaseError` for an organism, or at a release, it does not list; an
                :py:class:`~idtrack.errors.InvalidArgumentError` for no name, both names, or a digest that fits no
                entry or several), the organism is unknown, or an argument is not of its type.
            idtrack.errors.GraphMismatchError: If every address served a file of another content digest, or the
                repository holds another graph under the released graph's name (it is never replaced).
            idtrack.errors.GraphFileError: If no address served the file.
        """
        from idtrack import catalogue

        entry = catalogue.released_graph(organism, release, digest=digest)
        fetched = catalogue.fetch(entry, repository, source)
        return cls.load(fetched.path, search=search, graph_settings=graph_settings)

    def provenance(self, options: dict[str, Any] | None = None) -> Provenance:
        """Return the provenance of an output made now with this API's graph and *options*.

        Every output of IDTrack carries it (:py:mod:`idtrack.output`: the header of a table, the ``provenance`` of a
        JSON file, a sheet of a workbook): the package's version, the graph's organism, releases, format and content
        digest (what a paper cites), the options of the call that change an answer, and the time.

        Args:
            options: The options of the call, as JSON data (a range of releases written as ``"74-75"``); ``None``: none.

        Returns:
            Provenance: The provenance (``command`` is ``None``: the command line fills it).
        """
        from idtrack import __version__

        graph = self.graph
        record = graph.record
        return Provenance(
            package_version=__version__,
            graph_digest=None if record is None else record.content_digest,
            organism=str(graph.organism),
            first_release=int(min(graph.releases)),
            snapshot_release=int(graph.snapshot_release),
            graph_format=None if record is None else GRAPH_FORMAT_VERSION,
            options=dict(options or {}),
            command=None,
            written=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )

    @staticmethod
    def graph_path(
        organism: str,
        snapshot_release: int,
        local_repository: str,
        *,
        first_release: int | None = None,
    ) -> str:
        """Return the file a graph of :py:meth:`build` is written to (and read from).

        Args:
            organism: The organism (:py:func:`idtrack.organisms.supported_organisms`).
            snapshot_release: The last release of the graph.
            local_repository: The folder of the graph files and the downloaded tables.
            first_release: The first release of the window; ``None``: the organism's first release.

        Returns:
            str: The path.

        Raises:
            idtrack.errors.InputError: For an unknown organism, a release that is not an integer, or a window that ends
                before it begins.
        """
        organism = organisms.check_organism(organism)
        first, snapshot = API._window(organism, first_release, snapshot_release)
        local_repository = _arguments.path(local_repository, "local_repository")
        # The primary assembly of a graph is the organism's preferred assembly that has the snapshot.
        assembly = organisms.primary_assembly(organism, snapshot)
        return files.graph_file_path(local_repository, organism, assembly, first, snapshot)

    @staticmethod
    def _window(organism: str, first_release: Any, snapshot_release: Any) -> tuple[int, int]:
        """Return ``(first release, snapshot release)`` of a graph's window, checked.

        The first release defaults to the organism's first release.
        """
        snapshot = _arguments.release(snapshot_release, "snapshot_release")
        if first_release is None:
            first = organisms.first_release(organism)
        else:
            first = _arguments.release(first_release, "first_release")
        if first > snapshot:
            raise InvalidArgumentError(
                f"`first_release`={first} is after `snapshot_release`={snapshot}.",
                argument="first_release",
                value=first,
            )
        return first, snapshot

    @staticmethod
    def database_manager(
        organism: str,
        snapshot_release: int,
        local_repository: str,
        *,
        assembly: int | None = None,
        first_release: int | None = None,
    ) -> DatabaseManager:
        """Return the manager of an organism's Ensembl tables (needed to build a graph and to run its self-tests).

        Args:
            organism: The organism.
            snapshot_release: The last release to include; later releases are ignored.
            local_repository: The folder of the downloaded tables (it must exist).
            assembly: The assembly whose tables the manager reads; ``None``: the preferred assembly that has
                *snapshot_release*.
            first_release: The first release of the window; ``None``: the organism's first release.

        Returns:
            idtrack.build.DatabaseManager: The manager.

        Raises:
            idtrack.errors.InputError: For an unknown organism, a release that is not an integer, a window that ends
                before it begins, or what the manager refuses (:py:class:`idtrack.build.DatabaseManager`).
        """
        from idtrack.build.database_manager import DatabaseManager

        organism = organisms.check_organism(organism)
        # Checked here; the default of the first release stays the manager's (one default for both).
        API._window(organism, first_release, snapshot_release)
        return DatabaseManager(
            organism=organism,
            release=None,
            first_release=first_release,
            snapshot_release=snapshot_release,
            form=ids.BACKBONE_FORM,
            local_repository=local_repository,
            assembly=assembly,
        )

    @classmethod
    def build(
        cls,
        organism: str,
        snapshot_release: int,
        local_repository: str,
        *,
        first_release: int | None = None,
        rebuild: bool = False,
        search: SearchSettings | None = None,
        graph_settings: GraphSettings | None = None,
    ) -> API:
        """Build the graph of an organism and snapshot release from Ensembl's tables, and load it.

        The graph holds every release from *first_release* to *snapshot_release*, on the organism's assemblies in
        their order of the organism table; its primary assembly is the preferred one that has *snapshot_release*.
        Tables already in *local_repository* are not downloaded again. If the repository holds the file of this graph
        (:py:meth:`graph_path`), and it is the graph asked for (the same selection of external databases and organism
        table), it is loaded instead of built, unless *rebuild*; a file of another graph under the same name is an
        error (:py:class:`idtrack.errors.GraphMismatchError`), never silently replaced.

        Args:
            organism: The organism.
            snapshot_release: The last release of the graph; later releases are ignored.
            local_repository: An existing folder for the tables and the graph file.
            first_release: The first release of the window; ``None``: the organism's first release.
            rebuild: Build even if the file exists, and replace it.
            search: The default search settings of the API (as in :py:meth:`load`).
            graph_settings: The caches and hyper-connectivity threshold of the graph (as in :py:meth:`load`).

        Returns:
            API: An API over the graph.

        Raises:
            idtrack.errors.InputError: For an unknown organism, release or assembly, a folder that does not exist, or an
                argument that is not of its type.
            idtrack.errors.GraphMismatchError: If the file holds another graph than the one asked for.
            idtrack.errors.BuildError: If Ensembl cannot be reached or its tables cannot be built into a graph.
        """
        import os

        from idtrack.build.builder import GraphMaker

        organism = organisms.check_organism(organism)
        rebuild = _arguments.boolean(rebuild, "rebuild")
        check_search(search)
        check_graph_settings(graph_settings)
        local_repository = _arguments.path(local_repository, "local_repository")
        if not os.path.isdir(local_repository):
            raise InvalidArgumentError(
                f"`local_repository` must be an existing folder, got {local_repository!r}.",
                argument="local_repository",
                value=local_repository,
            )
        path = cls.graph_path(organism, snapshot_release, local_repository, first_release=first_release)
        if os.path.isfile(path) and not rebuild:
            # The file of this graph: loaded and checked against what is asked for, with no manager and no network.
            graph = GraphMaker.load_graph(
                local_repository,
                organism,
                int(snapshot_release),
                first_release=first_release,
                graph_settings=graph_settings,
            )
        else:
            manager = cls.database_manager(
                organism,
                snapshot_release,
                local_repository,
                first_release=first_release,
            )
            maker = GraphMaker(manager)
            graph = maker.get_graph(create_even_if_exist=True)
            if graph_settings is not None:
                graph = TheGraph.load(maker.create_file_name(), graph_settings=graph_settings)
        return cls(graph, search=search)

    # ------------------------------------------------------------------------------------------------------------
    # Process-wide helpers

    @staticmethod
    def configure_logger(level: int | str | None = None) -> None:
        """Show the messages of IDTrack on the console, at *level* and above.

        Attaches one console handler (time, level, logger name, message) to the package logger ``"idtrack"`` and
        sets that logger's level. Only IDTrack's loggers are affected. Calling it again changes the level and never
        adds a second handler. Applications that configure logging themselves can instead set
        ``logging.getLogger("idtrack").setLevel(...)`` and leave this method alone.

        Args:
            level: Logging level (e.g. ``logging.INFO``, ``"DEBUG"``). ``None`` means :py:data:`logging.INFO`.
        """
        logger = logging.getLogger(_PACKAGE_LOGGER)
        logger.setLevel(logging.INFO if level is None else level)
        if not any(getattr(h, _HANDLER_MARK, False) for h in logger.handlers):
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("%(asctime)s %(levelname)s:%(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
            )
            setattr(handler, _HANDLER_MARK, True)
            logger.addHandler(handler)

    @staticmethod
    def ensembl_organism(name: str | int) -> tuple[str, int]:
        """Resolve an organism's name and fetch Ensembl's latest release of it (Ensembl REST: needs the network).

        A name of IDTrack's own table (``homo_sapiens``, ``human``) resolves without the network
        (:py:func:`idtrack.organisms.resolve_organism`); for the latest release, and for other names (common names,
        taxon ids, assembly names), Ensembl's species list is read (kept for the process for a day).

        Args:
            name: Organism descriptor in any supported form (e.g. ``"human"``, ``"hsapiens"``, ``9606``,
                ``"Macaca mulatta"``, ``"Mmul_10"`` or ``"homo_sapiens"``). Matching is case-insensitive. A common name
                that several Ensembl species share raises an error that lists the candidates.

        Returns:
            tuple[str, int]: ``(formal_name, latest_release)``.

        Raises:
            idtrack.errors.ArgumentTypeError: If *name* is neither a string nor an integer.
            idtrack.errors.MissingValueError: If *name* is an empty string.
            idtrack.errors.UnknownOrganismError: If no species of Ensembl has that name.
            idtrack.errors.InvalidArgumentError: If several species have it.
            idtrack.errors.EnsemblRestError: If Ensembl's species list cannot be read.
        """
        from idtrack.build.species import VerifyOrganism

        found = VerifyOrganism(name)
        return found.get_formal_name(), int(found.get_latest_release())

    # ------------------------------------------------------------------------------------------------------------
    # What the graph holds

    def releases(self) -> list[int]:
        """Return the Ensembl releases the graph covers, ascending (the valid ``from_release`` and ``to_release``).

        Returns:
            list[int]: The releases.
        """
        return [int(r) for r in self.graph.releases]

    def release_dates(self) -> dict[int, ReleaseDate | None]:
        """Return the month Ensembl published each release of the graph (:py:func:`idtrack.releases.release_date`).

        The dates are Ensembl's, the same for every graph: they are read from the table that ships with the package,
        not from the graph.

        Returns:
            dict[int, ReleaseDate | None]: Every release of :py:meth:`releases`, ascending, to its date (``None`` where
            the table states none).
        """
        return {release: release_date(release) for release in self.releases()}

    def external_databases(self) -> list[str]:
        """Return the external databases of the graph, sorted (the valid ``from_database``).

        Returns:
            list[str]: The databases.
        """
        return list(self.engine._reader.external_databases)

    def final_databases(self, to_release: int | None = None) -> list[str]:
        """Return the values accepted as ``to_database`` for a target release, sorted.

        These are the external databases of the genome assembly that serves *to_release* (a release of an earlier
        assembly has that assembly's databases) and the two Ensembl gene namespaces (``ensembl_gene`` with version
        and ``base_ensembl_gene`` without).

        Args:
            to_release: The target release; ``None`` means the graph's snapshot release.

        Returns:
            list[str]: The databases.

        Raises:
            idtrack.errors.ArgumentTypeError: If *to_release* is not an integer.
            idtrack.errors.UnknownReleaseError: If it is not a release of the graph.
        """
        return self.engine.final_databases(to_release)

    def databases_by_assembly(self) -> dict[str, list[str]]:
        """Return ``{assembly (as a string, a JSON key): sorted external databases}`` of the graph.

        Returns:
            dict[str, list[str]]: The databases of each assembly.
        """
        by_assembly = self.graph.available_external_databases_assembly
        return {str(int(a)): sorted({ids.public_name(d) for d in by_assembly[a]}) for a in sorted(by_assembly)}

    def database_forms(self) -> dict[str, str]:
        """Return ``{external database: Ensembl form it connects through}`` (``"gene"``, ``"transcript"``, ...).

        Returns:
            dict[str, str]: The form of each database.
        """
        forms = self.graph.external_database_connection_form
        found: dict[str, str] = {}
        for database in sorted(forms, key=lambda d: (ids.is_synonym_database(str(d)), str(d))):
            found.setdefault(ids.public_name(str(database)), str(forms[database]))  # a database's own form first
        return dict(sorted(found.items()))

    def describe(self) -> GraphDescription:
        """Describe the loaded graph: organism, releases, assemblies, databases and what built it. No network.

        Returns:
            GraphDescription: The description.
        """
        graph = self.graph
        record = graph.record
        organism = str(graph.organism)
        serving = {int(r): int(a) for r, a in sorted(graph.serving_assembly.items())}
        serves: dict[int, list[int]] = {}
        for release, assembly in serving.items():
            serves.setdefault(assembly, []).append(release)
        by_assembly = graph.available_external_databases_assembly
        table = organisms.ORGANISM_TABLE[organism]
        order = {a: i for i, a in enumerate(organisms.assemblies_by_priority(organism))}

        def every(databases) -> tuple[str, ...]:
            return tuple(sorted({ids.public_name(d) for d in databases}))

        def synonyms(databases) -> tuple[str, ...]:
            # the databases that record synonyms, by their own names
            return tuple(sorted({ids.public_name(d) for d in databases if ids.is_synonym_database(d)}))

        assemblies = tuple(
            AssemblyDescription(
                assembly=int(a),
                name=organisms.assembly_name(organism, a) if int(a) in table else None,
                releases=tuple(int(r) for r in releases),
                serves=tuple(serves.get(int(a), ())),
                external_databases=every(by_assembly.get(a, ())),
                synonym_databases=synonyms(by_assembly.get(a, ())),
            )
            for a, releases in sorted(graph.assembly_releases.items(), key=lambda kv: order.get(int(kv[0]), len(order)))
        )
        counts = {str(k): int(v) for k, v in (record.counts if record is not None else {}).items()}
        return GraphDescription(
            organism=organism,
            primary_assembly=graph._primary(),
            snapshot_release=int(graph.snapshot_release),
            releases=tuple(self.releases()),
            assemblies=assemblies,
            serving_assembly={str(r): a for r, a in serving.items()},
            external_databases=every(graph.available_external_databases),
            synonym_databases=synonyms(graph.available_external_databases),
            final_databases=tuple(self.final_databases()),
            forms=tuple(graph.available_forms or ()),
            format_version=None if record is None else GRAPH_FORMAT_VERSION,
            package_version=None if record is None else record.package_version,
            package_commit=None if record is None else record.package_commit,
            content_digest=None if record is None else record.content_digest,
            build_date=None if record is None else record.build_date,
            counts=counts,
        )

    # ------------------------------------------------------------------------------------------------------------
    # Names

    def genes_named(self, name: str, fold_case: bool = False) -> list[NameMatch]:
        """Return every gene a name of an external database names, per database and release.

        See :py:meth:`idtrack.graph.TheGraph.genes_named`.

        Args:
            name: The name as written.
            fold_case: Match without letter case; ``False``: as the database wrote the name at the release.

        Returns:
            list[NameMatch]: The genes, databases and releases; empty when the name names no gene.

        Raises:
            idtrack.errors.ArgumentTypeError: If *name* is not a string or *fold_case* not a boolean.
            idtrack.errors.InvalidArgumentError: If *name* begins with the graph's internal prefix of synonyms.
        """
        return self.graph.genes_named(name, fold_case=_arguments.boolean(fold_case, "fold_case"))

    def names_of(self, gene: str, release: int | None = None) -> list[NameMatch]:
        """Return the names external databases attach to a gene, per version, database and release.

        A gene id with its version names that version; an id without version names every version of it the graph
        holds: without a release, the names of all its versions, and at a release, those of the version listed there
        (none where no version is). Each :py:class:`idtrack.results.NameMatch` names its version. A name counts at a
        release only on the assembly that serves it and while the version lies on the reference sequence there; names
        attached to the gene's transcripts or translations are not included (:py:meth:`idtrack.graph.TheGraph.names_of`,
        the look-up of one version).

        Args:
            gene: An Ensembl gene id, with or without its version (``ENSG00000141510`` or ``ENSG00000141510.18``).
            release: Only names that hold at this release; ``None`` for all.

        Returns:
            list[NameMatch]: The names, sorted by database, names before synonyms, name and first release.

        Raises:
            idtrack.errors.ArgumentTypeError: If *gene* is not a string or *release* not an integer.
            idtrack.errors.InvalidArgumentError: If *gene* is one of the graph's internal names (``<id>.Void``, ``<id>.Retired``).
            idtrack.errors.UnknownIdentifierError: If *gene* is no gene id of the graph.
            idtrack.errors.UnknownVersionError: If *gene* has a version the graph does not hold.
            idtrack.errors.UnknownReleaseError: If *release* is not a release of the graph.
        """
        _, versions, given = _gene_life.read_gene_id(self.graph, gene)
        wanted = None if release is None else self.engine._check_release(release, "release")
        if given is not None:
            versions = (given,)
        elif wanted is not None:
            versions = tuple(version for version in versions if self.graph.is_active(version, wanted))
        found = [match for version in versions for match in self.graph.names_of(version, wanted)]
        return sorted(found, key=lambda m: (m.database, m.synonym, m.name, m.releases[0], m.gene))

    def gene_page(self, gene: str) -> GeneLife:
        """Return a gene id's whole life over the releases of the graph: its versions, places, names and links.

        The answer is for the gene id as a whole, given with or without its version: every version the graph holds,
        with the releases at which it is listed, those at which it lies outside the reference sequence and its places
        on the assembly that serves each release; the releases at which the id is listed and the release that no longer
        lists it; every name external databases attach to any of its versions, per database and releases; and every
        event of Ensembl's gene id history the graph stores between its own versions, from another gene id into one of
        its versions and from one of its versions to another gene id, in the order of releases. It is what Ensembl's
        records say of this id, read from the graph's stored look-ups: a conversion reads more (the transcripts a gene
        holds, places, the records of other databases) and chooses among genes, which this call does not.

        A name is not a gene id: turn it into its genes first, by :py:meth:`genes_named` (every gene it names, per
        database and release) or by a conversion (:py:meth:`convert`).

        Args:
            gene: An Ensembl gene id, with or without its version (``ENSG00000141510`` or ``ENSG00000141510.18``).

        Returns:
            GeneLife: The gene id's life.

        Raises:
            ArgumentTypeError: If *gene* is not a string.
            InvalidArgumentError: If *gene* is one of the graph's internal names (``<id>.Void``, ``<id>.Retired``).
            UnknownIdentifierError: If *gene* is no gene id of the graph (a name, a transcript id, a string the graph
                does not hold).
            UnknownVersionError: If *gene* has a version the graph does not hold.
        """
        return _gene_life.gene_life(self.graph, gene)

    def verify_evidence(self, result: ConversionResult) -> tuple[str, ...]:
        """Find every row of evidence of a result again in this graph's stored tables, and the answer again from the rows.

        Each row is checked by the look-ups of its kind, not by the engine that made it, and the answer's genes,
        ``decided_by``, agreement, fork and class are computed again from the rows
        (:py:func:`idtrack.engine.evidence.verify`, which says what no row holds and is not checked again).

        Args:
            result: A result of :py:meth:`convert` on this graph.

        Returns:
            tuple[str, ...]: One sentence per row or field not found again; empty where everything is.
        """
        return engine_evidence.verify(self.graph, result)

    def gene_to_database(self, gene: str, to_database: str, release: int | None = None) -> tuple[list[str], int]:
        """Return the ids of a database that a gene carries at a release (the final hop of a conversion alone).

        The answer depends on the gene, the database and the release only
        (:py:meth:`idtrack.engine.Track.gene_to_database`).

        Args:
            gene: An Ensembl gene id with version that exists at the release.
            to_database: A database of :py:meth:`final_databases` of the release (``ensembl_gene``: the gene itself),
                matched without letter case.
            release: The release; ``None``: the graph's snapshot release.

        Returns:
            tuple[list[str], int]: The ids as the database wrote them at the release, sorted (empty when the gene has
            none), and the confidence (0: attached at the release; 1: attached to a transcript or translation the gene
            had at another release).

        Raises:
            idtrack.errors.ArgumentTypeError: If *gene* or *to_database* is not a string, or *release* not an integer.
            idtrack.errors.UnknownReleaseError: If *release* is not a release of the graph.
            idtrack.errors.UnknownDatabaseError: If *to_database* is not one of :py:meth:`final_databases` of the
                release.
            idtrack.errors.UnknownIdentifierError: If *gene* is not a gene id with version active at the release.
        """
        return self.engine.gene_to_database(gene, to_database, release)

    # ------------------------------------------------------------------------------------------------------------
    # Arguments: the engine's checks (one rule and one message each), and the reading of a user's identifier

    @staticmethod
    def _identifier(identifier: Any, from_database: str | None) -> Reading:
        """Read a user's identifier as it is looked up (:py:func:`idtrack.reading.read_identifier`), or refuse it."""
        return read_identifier(identifier, "identifier", from_database)

    def _search(self, budget_states: int | None, budget_seconds: float | None) -> SearchSettings:
        """Return the search settings of one call: :py:attr:`search` with the call's budget (checked by the settings)."""
        if budget_states is None and budget_seconds is None:
            return self.search
        changes: dict[str, Any] = {}
        if budget_states is not None:
            changes["budget_states"] = budget_states
        if budget_seconds is not None:
            changes["budget_seconds"] = budget_seconds
        return self.search.replace(**changes)

    def _conversion_arguments(
        self, from_release: Any, to_release: Any, to_database: Any, from_database: Any
    ) -> tuple[int | ReleaseRange | str | None, int, str, str | None]:
        """Check the arguments shared by single and batch conversions with the engine's checks.

        Returns:
            tuple: ``(from_release, to_release, to_database, from_database)``; ``from_release`` is a release, a range
            of several releases, ``"infer"`` or ``None``.
        """
        engine = self.engine
        to_rel = engine._check_target_release(to_release)
        return (
            self._from_release(from_release),
            to_rel,
            engine._check_to_database(to_database, to_rel),
            engine._check_from_database(from_database),
        )

    def _from_release(self, value: Any) -> int | ReleaseRange | str | None:
        """Check a ``from_release``: a release of the graph, a range of releases, ``"infer"`` or ``None``.

        A range of one release is that release; a range is accepted where one of its releases is in the graph (the
        others are not read).

        Raises:
            idtrack.errors.ArgumentTypeError: For a value of another type (a string other than ``"infer"``).
            idtrack.errors.UnknownReleaseError: For a release, or a range, of which the graph covers no release.
        """
        if value is None or value == "infer":
            return value
        if isinstance(value, ReleaseRange):
            if value.release is not None:
                return self.engine._check_release(value.release, "from_release")
            covered = [int(r) for r in self.graph.releases if int(r) in value]
            if not covered:
                releases = self.releases()
                raise UnknownReleaseError(
                    f"`from_release`={value} holds no release of this graph, which covers the Ensembl releases "
                    f"{releases[0]} to {releases[-1]}.",
                    argument="from_release",
                    value=str(value),
                    allowed=releases,
                )
            return value
        if isinstance(value, str):
            raise ArgumentTypeError(
                f"`from_release` must be a release, a range of releases (`idtrack.ReleaseRange(74, 75)`, "
                f'`idtrack.releases.in_use(2014)`) or "infer", got {value!r}.',
                argument="from_release",
                value=value,
            )
        return self.engine._check_release(value, "from_release")

    # ------------------------------------------------------------------------------------------------------------
    # Conversion

    def convert(
        self,
        identifier: str,
        from_release: int | ReleaseRange | str | None = None,
        to_release: int | None = None,
        to_database: str | None = None,
        *,
        from_database: str | None = None,
        explain: bool = False,
        inference: bool = True,
        budget_states: int | None = None,
        budget_seconds: float | None = None,
    ) -> ConversionResult:
        """Convert one identifier to a target release and database: the answer, what decided it, and every candidate.

        The identifier is resolved to a node of the graph (:py:meth:`idtrack.graph.TheGraph.resolve_name`): between
        the nodes the string can mean, one that exists at *from_release* (without one: at *to_release*, or, where none
        exists there, at the latest release at which one does; one release decides both the node and where it is read)
        is taken before one that does not (with *from_database*: as an id of that database), and an Ensembl id
        is never passed over. Among those it is matched exactly (as a database wrote the identifier at the release
        it is read at), then ignoring letter case, then taking ``-``, ``_`` and ``.`` as one character, then without
        the version of a sequence accession, each step on names and then on synonyms before the next begins. How it
        matched is reported (:py:attr:`idtrack.results.ConversionResult.match`). The engine
        (:py:meth:`idtrack.engine.Track.convert`) then finds its Ensembl gene(s) at *to_release* and their ids in
        *to_database* by the kinds of statement read at the target release, and marks the best answer
        (:py:mod:`idtrack.engine.decide`): the first kind of statement that names a gene (Ensembl's gene record, then
        the transcripts, then the identical place) gives the answer, and where it names several genes the answer is a
        tie of them; the records of other databases and the nearest place are rows of evidence beside the genes named
        and decide nothing. ``result.decided_by``, ``result.record_answer``, ``result.agreement`` and the rows of
        ``result.evidence`` say what the answer rests on; ``result.view("best")`` and ``result.view("all")`` are the two
        views of the one conversion. What came back is the result's ``status``; what became of the identifier is
        its ``change``, and what a reader should weigh is in its ``notes`` (:py:class:`idtrack.results.Note`), sentences
        made from the result and its path (:py:mod:`idtrack.notes`): the path of every candidate is built for them
        whether or not *explain* is asked. Readings of the string beside the one taken are its ``other_readings``
        (:py:data:`idtrack.results.READING_REASONS`), among them its meanings at other releases, a name that is also
        another gene's synonym, the symbols a spreadsheet turned into the date a string writes, and a string with its
        Greek letters as their Latin initials; none of them changes the answer, but the readings the same step of name
        resolution reached (``same_step``), whose genes join the answer.

        Args:
            identifier: Ensembl id (with or without version), symbol or other external id. Surrounding white space is
                ignored.
            from_release: ``None`` (the default): the default reading, what the identifier denotes
                (:py:func:`idtrack.dating.read_by_meanings`): read where it holds at *to_release*, else at the latest
                release at which it does, every other meaning of it listed in ``other_readings`` with its releases. A
                release, a range of releases (:py:class:`idtrack.releases.ReleaseRange`) or ``"infer"`` asks the other
                question, what became of what that release called so: the identifier is read as that release wrote it
                (``"infer"``: at the range its own dating gives, :py:meth:`date_list`; for a batch, the batch's; where
                the dating finds no range, by the rule without a release, its other meanings not listed). If a
                release is given at which the graph does not hold the identifier, it is read by the rule without a
                release, and the result says so (``read_at_fallback``, and the note ``read_at_another_release``: an
                answer to what the identifier meant where it was read). A range reads the identifier at each release of
                the range at which the graph holds it: one answer where they agree, else the tie of the answers with the
                note ``answers_differ_in_range`` (:py:func:`idtrack.dating.read_at_range`).
            to_release: Target Ensembl release; ``None`` means the graph's snapshot release.
            to_database: Database of the targets (:py:meth:`final_databases` of *to_release*, matched
                case-insensitively); ``None`` means ``"ensembl_gene"``.
            from_database: The external database *identifier* is meant as (one of :py:meth:`external_databases`);
                ``None`` reads it in any database.
            explain: Add :py:attr:`idtrack.results.ConversionResult.path`, the paths of the candidates as data (no
                step when there is no candidate), with every bridge the search considered and the rule that took or
                refused it (the paths are built either way; without *explain* they are left out of the result).
            inference: Read IDTrack's inferences beside Ensembl's record: the identical place (which can decide), the
                records of other databases, the nearest place and the genes that only overlap (rows that decide
                nothing), and, where every kind is silent, a link through an identifier two genes carried
                (:py:meth:`idtrack.engine.track.Track.convert`). ``False`` reads Ensembl's record of the genes and of
                their transcripts alone.
            budget_states: The budget of each search of this call in search states, the steps of its work
                (:py:class:`idtrack.settings.SearchSettings`; default: :py:attr:`search`'s). The same search stops
                at the same state on every machine.
            budget_seconds: A limit of time for each search of this call (default: :py:attr:`search`'s, which is
                none: no conversion reads the clock). Under a limit of time an asking can raise
                :py:class:`~idtrack.errors.SearchBudgetExceededError` on one machine and answer on another.

        Returns:
            ConversionResult: The result. A string the graph does not hold is a result too (status ``not_found``, or
            ``unknown_version`` for a version the graph does not hold), not an error.

        Raises:
            idtrack.errors.InputError: For an argument that is not valid (the subclass names which): an
                :py:class:`~idtrack.errors.ArgumentTypeError` for an identifier that is not a string, a release that is
                not an integer (or a string other than ``"infer"``) or a flag that is not a boolean; a
                :py:class:`~idtrack.errors.MissingValueError` for an empty identifier or a spelling of a missing value
                (``NA``) without *from_database*; an :py:class:`~idtrack.errors.InvalidArgumentError` for an identifier
                longer than any identifier or one of the graph's internal names, or a budget that is not positive; an
                :py:class:`~idtrack.errors.UnknownReleaseError` for a release (or a range) the graph does not cover;
                an :py:class:`~idtrack.errors.UnknownDatabaseError` for a database the graph does not have (at
                *to_release*).
            idtrack.errors.SearchBudgetExceededError: If the search of the answer needs more than its budget. A
                reading that is only listed beside the answer never raises it: where its search needs more than the
                budget, the answer is returned and the reading is listed as not followed (``other_readings``, reason
                ``not_followed``; the note ``other_reading_not_followed``).
        """
        given, to_rel, database, source = self._conversion_arguments(
            from_release, to_release, to_database, from_database
        )
        query = self._identifier(identifier, source)
        search = self._search(budget_states, budget_seconds)
        explain, inference = _arguments.boolean(explain, "explain"), _arguments.boolean(inference, "inference")
        if given is None:  # the default reading: what the identifier denotes
            return _without_path(self._by_default(identifier, query, to_rel, database, source, inference, search),
                                 explain)  # fmt: skip
        from_rel, _ = self._read_from(given, [identifier])
        return self._convert(identifier, query, from_rel, to_rel, database, source, explain, inference, search)

    def _convert(
        self,
        identifier: str,
        reading: Reading,
        from_release: int | ReleaseRange | None,
        to_release: int,
        to_database: str,
        from_database: str | None,
        explain: bool,
        inference: bool,
        search: SearchSettings,
    ) -> ConversionResult:
        """Convert a checked query (see :py:meth:`convert`), read as :py:func:`idtrack.reading.read_identifier` reads it."""
        return _without_path(self._answer(identifier, reading, from_release, to_release, to_database, from_database,
                                          inference, search), explain)  # fmt: skip

    @property
    def _facts(self) -> notes.Facts:
        """The graph's look-ups that the notes read (:py:class:`idtrack.notes.Facts`), made once per API."""
        facts = self.__dict__.get("_note_facts")
        if facts is None:
            facts = self.__dict__["_note_facts"] = notes.Facts(self.graph, self.engine)
        return facts

    def _answer(
        self,
        identifier: str,
        reading: Reading,
        from_release: int | ReleaseRange | None,
        to_release: int,
        to_database: str,
        from_database: str | None,
        inference: bool,
        search: SearchSettings,
        beside: tuple[str, ...] = (),
        whole: bool = True,
    ) -> ConversionResult:
        """Convert a checked query with the path of every candidate, and give it its change and its notes.

        The path is built for every conversion, whether or not it was asked for: the notes read it
        (:py:mod:`idtrack.notes`); :py:meth:`_convert` leaves it out where ``explain`` was not asked. The other
        readings of the string are converted without a path (only their genes are reported). Read at a range of
        releases, the string is answered by :py:func:`idtrack.dating.read_at_range`. A string the graph does not hold
        is read by its form where it has one (:py:meth:`_by_form`); *beside* are the other identifiers the same
        string embeds, read alike and joined to the answer. Without *whole*, only the answer is made (its genes, its
        reading and its status), for a result that is itself one reading listed beside another answer: no path, no
        change, no notes beyond those of its status, and no readings beside it but those joined to its answer.
        """
        if isinstance(from_release, ReleaseRange):
            from idtrack import dating

            return dating.read_at_range(
                self, identifier, reading, from_release, to_release, to_database, from_database, inference, search
            )
        graph = self.graph
        query = reading.text
        arguments: dict[str, Any] = {
            "to_release": to_release,
            "to_database": to_database,
            "from_database": from_database,
            "inference": inference,
            "return_ensembl_alternative": True,
            "explain": whole,
            "search": search,
        }
        plain = {**arguments, "explain": False}  # for a reading reported beside the answer

        found, fallback = self._read_where(query, from_release, from_database, to_release)
        read_at = None if fallback else from_release
        graph_id, match = found.taken[0] if found.taken else (None, None)
        known_versions: tuple[str, ...] = ()
        conversion: Conversion | None = None
        if graph_id is None:
            known_versions = tuple(graph.known_versions(query))
            held = () if known_versions else graph.versions_of(query)
            if held:
                # A transcript or translation id without version: the engine reads it as its version of the
                # release (an id typed in another letter case than Ensembl's capitals matches by case).
                graph_id, match = query, "exact" if held[0].startswith(ids.versions_prefix(query)) else "case"
        # A string the graph does not hold (or not at the release given) may hold an identifier in a form that embeds
        # it (the rules of an identifier's form, `_by_form`): a record Ensembl attaches as written, else the identifier
        # inside it, at the release given.
        form: _Inner | _Held | None = None
        if graph_id is None and not known_versions:
            form = self._by_form(query, from_release, from_database, to_release)
        elif fallback and self._embedded(query, from_database) is not None:
            form = self._by_form(query, from_release, from_database, to_release)
            if form is not None:
                graph_id, match, found = None, None, Readings(())
        if form is not None:
            if isinstance(form, _Inner):
                return self._answer(
                    identifier, Reading(form.text, (*reading.kinds, form.kind)), from_release, to_release,
                    to_database, form.database, inference, search, form.beside, whole,
                )  # fmt: skip
            if isinstance(form, _Held):
                found_at = [self._reading(gene, form.release, arguments) for gene in form.genes]
                read = [c for c in found_at if c is not None and c.candidates]
                if read:
                    joined = _tie_of_readings(read) if len(read) > 1 else read[0]
                    conversion = dataclasses.replace(joined, graph_id=query, from_release=form.release)
                    graph_id, match = query, "exact"
                    reading = Reading(reading.text, (*reading.kinds, "isoform"))  # read as written, and said so
        if graph_id is not None and conversion is None:
            # The engine is given the string (its arguments checked by the engine's checks) and reads it by the same
            # rule at the release decided above.
            conversion = self.engine._convert(query, from_release=read_at, **arguments)
        # The other readings: those of the same step (a tie) and those a rule set aside (letter case, make-unique suffixes).
        others: list[OtherReading] = []
        partners: list[Conversion] = []
        for node, how in found.taken[1:]:
            partner = self._reading(node, read_at, arguments)
            if partner is not None and partner.candidates:
                partners.append(partner)
            others.append(OtherReading(ids.public_name(node), reading.prefix + how, "same_step", _best_genes(partner)))
        for text in beside:
            # another identifier that the same string embeds (a part of a header): read alike, its answer joined
            partner = self._reading(text, read_at, arguments)
            if partner is not None and partner.candidates:
                partners.append(partner)
            others.append(OtherReading(text, reading.prefix + "exact", "same_step", _best_genes(partner)))
        for node, how, why in found.set_aside if whole else ():
            others.append(self._beside(node, reading.prefix + how, why, read_at, plain))
        for node, how, releases in found.other_releases if whole else ():
            # what the string meant at other releases only: read where it had that meaning
            others.append(self._beside(node, reading.prefix + how, "other_release", releases[-1], plain, releases))
        if whole:
            others += self._damaged_readings(
                query, from_release, from_database, to_release, plain, {o.graph_id for o in others}
            )
        if partners:
            conversion = _tie_of_readings([c for c in (conversion, *partners) if c is not None and c.candidates])
        lrg = False
        record = self._lrg_record(conversion)
        if record is not None and conversion is not None:
            # Every id of an LRG record (the record's, its transcripts' and translations') answers the gene
            # the record describes, the record itself listed apart.
            described = self._lrg_conversion(conversion, arguments, record)
            if described is not None:
                conversion, lrg = described, True
        if "par_y" in reading.kinds and conversion is not None and conversion.candidates:
            # GENCODE's Y copy of a pseudoautosomal gene answers the gene; its Y copy is listed apart.
            twins = self._par_y_twins(conversion, to_release)
            if twins:
                conversion = dataclasses.replace(
                    conversion, alternative_locus_genes=tuple(sorted(set(conversion.alternative_locus_genes) | twins))
                )
        # The conversion when it found candidates, else None.
        hit = conversion if conversion is not None and conversion.candidates else None
        # Every note of the status that applies, the one of the status first: why there is no target, then that the
        # identifier was read at another release than the one given, then that a version written was not judged.
        status_codes: list[str] = []
        if graph_id is None:
            status = "unknown_version" if known_versions else "not_found"
            status_codes.append("unknown_version" if known_versions else "not_in_graph")
        elif hit is None:
            status = "unresolved"
            status_codes.append(
                conversion.reason if conversion is not None and conversion.reason else "no_path_to_target"
            )
        elif hit.no_target:
            # The candidates are genes standing in for the missing id of the requested database.
            status = "no_target"
            status_codes.append("no_id_in_final_database")
        else:
            status = "tie" if hit.tie else "converted"
        if graph_id is not None and fallback:
            status_codes.append("read_at_another_release")
        if graph_id is not None and match is not None and match.endswith("version_not_judged"):
            status_codes.append("version_not_judged")  # said in the result, never silently
        result = ConversionResult(
            query_id=identifier,
            graph_id=_public(hit.graph_id if hit is not None else graph_id),
            match=None if match is None else reading.prefix + ("lrg:" if lrg else "") + match,
            known_versions=known_versions,
            # the release the identifier was read at, also where it leads to no gene (the engine's reading); a string
            # the graph holds as no identifier was read at none (not found), whatever release was given
            read_at=_range(conversion.from_release if conversion is not None else None),
            read_at_given=_range(from_release),
            read_at_fallback=fallback,
            from_databases=hit.from_databases if hit is not None else (),
            to_release=to_release,
            final_database=hit.final_database if hit is not None else None,
            candidates=hit.candidates if hit is not None else (),
            status=status,
            route=hit.route if hit is not None else None,
            change=None,
            notes=tuple(Note.of(code) for code in status_codes),
            tie=hit.tie if hit is not None else False,
            # the kind of statement that produced the answer, and how many independent origins agree on it
            decided_by=hit.decided_by if hit is not None else None,
            # what Ensembl's gene record alone names from the genes read (None where no gene was read)
            record_answer=conversion.record_answer if conversion is not None else None,
            agreement=hit.agreement if hit is not None else None,
            origins_for=hit.origins_for if hit is not None else (),
            origins_against=hit.origins_against if hit is not None else (),
            assembly_relation=hit.assembly_relation if hit is not None else None,
            fork=hit.fork if hit is not None else None,
            alternative_locus_genes=hit.alternative_locus_genes if hit is not None else (),
            no_target=hit.no_target if hit is not None else False,
            no_target_genes=hit.no_target_genes if hit is not None else (),
            answer_genes=hit.answer_genes if hit is not None else (),
            answer_read=hit.answer_read if hit is not None else (),
            other_readings=tuple(others),
            evidence=hit.evidence if hit is not None else (conversion.evidence if conversion is not None else ()),
            error=None,
            path=(conversion.path if conversion is not None and conversion.path is not None else _NO_PATH),
        )
        if not whole:
            return result
        return self._worded(result, query, to_database, from_database, inference, status_codes)

    def _worded(
        self,
        result: ConversionResult,
        text: str,
        to_database: str,
        from_database: str | None,
        inference: bool,
        status_codes: list[str],
    ) -> ConversionResult:
        """Return a result (with its path) with its change and its notes (:py:mod:`idtrack.notes`)."""
        return notes.worded(
            result,
            self._facts,
            status_codes=status_codes,
            text=text,
            asked=_asked(to_database),
            inference=inference,
            source=from_database,
        )

    def _damaged_readings(
        self,
        text: str,
        from_release: int | None,
        from_database: str | None,
        to_release: int,
        arguments: dict[str, Any],
        known: set[str],
    ) -> list[OtherReading]:
        """Return the readings of a string that a spreadsheet or a Greek letter made: offered beside the answer, never as it.

        A string written as a spreadsheet writes a date (``1-Mar``) is read as each symbol a spreadsheet turns into that
        date (:py:func:`idtrack.reading.spreadsheet_names`: ``MARCH1``), and a string with a Greek letter with the
        letter as its Latin initial (:py:func:`idtrack.reading.latin_forms`: ``IL-1β`` as ``IL-1B`` and ``IL1B``). Each
        form is read by the rule of a conversion (:py:meth:`_read_where`: at *from_release* where the graph holds it
        there, else as without a release) and converted with the call's arguments; a form the graph does not hold is
        no reading. The answer of the string itself is never changed.

        Args:
            text: The string as read.
            from_release: The release given.
            from_database: The database named as its source.
            to_release: The target release.
            arguments: The engine's arguments, without a path.
            known: The nodes already reported as readings of the string.

        Returns:
            list[OtherReading]: One per node reached, with reason ``spreadsheet_date`` or ``greek_letter``.
        """
        found: list[OtherReading] = []
        seen = set(known)
        for why, forms in (
            ("spreadsheet_date", reading.spreadsheet_names(text)),
            ("greek_letter", reading.latin_forms(text)),
        ):
            for form in forms:
                readings, fallback = self._read_where(form, from_release, from_database, to_release)
                if not readings.taken:
                    continue
                node, how = readings.taken[0]
                public = ids.public_name(node)
                if public in seen:
                    continue
                seen.add(public)
                found.append(self._beside(node, how, why, None if fallback else from_release, arguments))
        return found

    def _lrg_record(self, conversion: Conversion | None) -> str | None:
        """Return the LRG record an Ensembl id of a conversion is an id of, at the release it was read at.

        An LRG record (a fixed reference sequence of one gene) is annotated by Ensembl as a gene of its own on a sequence
        region of its own, both named by the record's id (``LRG_321``), with its transcripts and translations; in the
        GRCh37 releases the gene had an id of its own (``LRG_7_g1`` on the region ``LRG_7``). An Ensembl id (of the
        record, its gene, a transcript or a translation) whose one entry gene is such a record at the starting release
        (named by a record's id, or lying on a region so named) is an id of the record: whatever its form, it answers as
        the record does.

        Args:
            conversion: The engine's conversion of the identifier.

        Returns:
            str | None: The record's gene (with version) at the starting release; ``None`` for any other conversion.
        """
        graph = self.graph
        if conversion is None or not conversion.candidates or conversion.from_release is None:
            return None
        if graph.node_type(conversion.graph_id) == ids.EXTERNAL:
            return None  # a name or an accession is no id of a record
        entries = {candidate.entry_gene for candidate in conversion.candidates}
        if len(entries) != 1:
            return None
        (entry,) = entries
        start = conversion.from_release
        on_record = bool(ids.LRG_ID.match(entry)) or any(
            ids.LRG_ID.match(place.region) and place.releases.mask >> start & 1 for place in graph.places(entry)
        )
        return entry if on_record else None

    def _lrg_conversion(self, conversion: Conversion, arguments: dict[str, Any], record: str) -> Conversion | None:
        """Convert the gene an LRG record describes in place of the record.

        The record's gene at the release it is read at is the gene of the reference sequence to which a symbol database
        of the organism gives the record's symbol there (Ensembl gives an LRG record the HGNC symbol of its gene).

        Args:
            conversion: The conversion of an id of the LRG record (the record's own gene its answer).
            arguments: The engine's arguments of the conversion.
            record: The record's gene at the starting release (:py:meth:`_lrg_record`).

        Returns:
            Conversion | None: The conversion of the described gene from the same release, with the LRG id as its
            ``graph_id`` and the record's gene at the target release listed apart; ``None`` when no such gene exists.
        """
        graph = self.graph
        start = conversion.from_release
        if start is None:
            return None
        symbols = set(organisms.SYMBOL_DATABASES.get(graph.organism or "", ()))
        line = graph.serving_line

        def symbol_at(connection: Any) -> bool:
            return any(served_mask(connection.items, line, symbol) >> start & 1 for symbol in symbols)

        genes: set[str] = set()
        # the record's own links (an LRG record lies outside the reference sequence, so `names_of` leaves it out)
        for name, connection in graph.xref_edges(record, reverse=True):
            if graph.node_type(name) != ids.EXTERNAL or ids.is_synonym_database(name) or not symbol_at(connection):
                continue
            for gene, link in graph.xref_edges(name):
                if gene != record and graph.node_type(gene) == ids.GENE and symbol_at(link):
                    if graph.is_active(gene, start) and not graph.is_non_reference(gene, start):
                        genes.add(gene)
        # the Y copy of a pseudoautosomal gene is not the gene the record describes, beside its X gene
        y_copies = graph.y_copies(genes, start)
        genes -= y_copies
        found = [
            c for c in (self._reading(g, start, arguments) for g in sorted(genes)) if c is not None and c.candidates
        ]
        if not found:
            return None
        described = _tie_of_readings(found) if len(found) > 1 else found[0]
        own = {candidate.gene for candidate in conversion.candidates}
        own |= {gene for gene in y_copies - genes if graph.is_active(gene, arguments["to_release"])}
        return dataclasses.replace(
            described,
            graph_id=conversion.graph_id,
            from_release_inferred=conversion.from_release_inferred,  # the LRG id's own starting release
            alternative_locus_genes=tuple(sorted(set(described.alternative_locus_genes) | own)),
        )

    def _par_y_twins(self, conversion: Conversion, to_release: int) -> set[str]:
        """Return the Y copies of the genes of a conversion's best answer at the target release.

        A Y copy is a gene in a pseudoautosomal region of Y (:py:meth:`idtrack.graph.TheGraph.in_pseudoautosomal_y`)
        to which a symbol database gives a symbol of the gene on X at that release.

        Args:
            conversion: The conversion of the id read from ``<id>_PAR_Y``.
            to_release: The target release.

        Returns:
            set[str]: The Y copies (empty before Ensembl gave them ids of their own, release 110).
        """
        graph = self.graph
        symbols = set(organisms.SYMBOL_DATABASES.get(graph.organism or "", ()))
        twins: set[str] = set()
        best = {candidate.gene for candidate in conversion.candidates if candidate.best}
        for gene in best:
            for name in graph.names_of(gene, to_release):
                if name.synonym or name.database not in symbols:
                    continue
                for match in graph.genes_named(name.name):
                    if to_release in match.releases and graph.in_pseudoautosomal_y(match.gene, to_release):
                        twins.add(match.gene)
        return twins - best

    def _reading(self, node: str, from_release: int | None, arguments: dict[str, Any]) -> Conversion | None:
        """Convert one other reading of an identifier (a node of the graph) with the arguments of the conversion.

        Args:
            node: The node.
            from_release: The release the identifier was read at (``None``: as the engine chooses).
            arguments: The engine's arguments of the conversion.

        Returns:
            Conversion | None: The engine's conversion; ``None`` when the node never is active.
        """
        try:
            return self.engine._convert(node, from_release=from_release, **arguments)
        except InactiveAtReleaseError:
            return self.engine._convert(node, from_release=None, **arguments)

    def _beside(
        self,
        node: str,
        match: str,
        reason: str,
        from_release: int | None,
        arguments: dict[str, Any],
        releases: Iterable[int] = (),
    ) -> OtherReading:
        """Return a reading that is listed beside the answer, converted with the call's arguments for its genes.

        A reading beside the answer never changes the answer: where the search that follows it needs more than its
        budget, the answer stands and the reading is listed as not followed (``not_followed``, without genes).

        Args:
            node: The node the string is also read as.
            match: How the string matched it.
            reason: Why it is reported (a key of :py:data:`idtrack.results.READING_REASONS`).
            from_release: The release it is read at (``None``: as the engine chooses).
            arguments: The engine's arguments of the conversion.
            releases: For a meaning of other releases, those releases.

        Returns:
            OtherReading: The reading, with the genes of its best answer, or as not followed.
        """
        try:
            other = self._reading(node, from_release, arguments)
        except SearchBudgetExceededError:
            return OtherReading(ids.public_name(node), match, "not_followed", (), tuple(releases))
        return OtherReading(ids.public_name(node), match, reason, _best_genes(other), tuple(releases))

    def convert_many(
        self,
        identifiers: Iterable[str],
        from_release: int | ReleaseRange | str | None = None,
        to_release: int | None = None,
        to_database: str | None = None,
        *,
        from_database: str | None = None,
        explain: bool = False,
        inference: bool = True,
        budget_states: int | None = None,
        budget_seconds: float | None = None,
        progress: bool = False,
    ) -> ConversionTable:
        """Convert a batch of identifiers with the same arguments; one identifier's error never stops the batch.

        The arguments are checked once, before any conversion: a batch that is not a sequence of strings raises with
        the positions of the items that are neither strings nor missing values, as do invalid releases or databases.
        Each item is read as :py:meth:`convert` reads its identifier; an item that is refused there (an empty string
        or a spelling of a missing value: :py:class:`idtrack.errors.MissingValueError`; a string longer than any
        identifier or one of the graph's internal names: :py:class:`idtrack.errors.InvalidArgumentError`), an item
        that is a missing value as Python, NumPy or pandas hold it (``None``, NaN, ``pd.NA``, ``NaT``: what a column of
        a table holds in an empty cell; a :py:class:`idtrack.errors.MissingValueError`, its ``query_id`` the value
        written as text) and any other error of one identifier (an exceeded budget, an internal error) is that item's
        :py:attr:`idtrack.results.ConversionResult.error`, with status ``error``, and the batch goes on. Each
        distinct identifier is converted once; repeated identifiers get the same (immutable) result. An item is
        answered as :py:meth:`convert` answers it alone, but for the copies of other items made unique by a single-cell
        tool (below).

        Args:
            identifiers: The identifiers (a list, tuple, NumPy array, pandas Index or Series of strings, which may hold
                missing values; not a str).
            from_release: See :py:meth:`convert`; ``"infer"`` dates the batch (:py:meth:`date_list`) and reads every
                item at its range (where the dating finds no range, every item by the rule without a release, its
                other meanings not listed), and the provenance names the range and the dating.
            to_release: See :py:meth:`convert`.
            to_database: See :py:meth:`convert`.
            from_database: See :py:meth:`convert`.
            explain: See :py:meth:`convert`.
            inference: See :py:meth:`convert`.
            budget_states: See :py:meth:`convert` (per identifier).
            budget_seconds: See :py:meth:`convert` (per identifier).
            progress: Show a progress bar on the console.

        Returns:
            ConversionTable: One result per input identifier, in input order, with the provenance of the call (the
            package's version, the graph and its digest, the options).

        Raises:
            idtrack.errors.InputError: For a batch or an argument that is not valid: an
                :py:class:`~idtrack.errors.ArgumentTypeError` for a single string, a value that is not iterable, or
                items that are neither strings nor missing values (their positions named); the errors of
                :py:meth:`convert` for the other arguments.
        """
        items = _arguments.strings(identifiers, "identifiers", missing=True)
        given, to_rel, database, source = self._conversion_arguments(
            from_release, to_release, to_database, from_database
        )
        search = self._search(budget_states, budget_seconds)
        explain, inference = _arguments.boolean(explain, "explain"), _arguments.boolean(inference, "inference")
        default = given is None  # the default reading: what each identifier denotes
        from_rel, dated = (None, None) if default else self._read_from(given, items)
        distinct = list(dict.fromkeys(items))
        # An item that is another item with a make-unique suffix (and no exact name of its own) is that
        # item's copy; it is answered after the item it copies (read at a range: a copy at every release of it).
        copies = self._copies_at(distinct, from_rel, source, to_rel)
        distinct = [identifier for identifier in distinct if identifier not in copies]
        loop: Iterable[str] = distinct
        if _arguments.boolean(progress, "progress"):
            from tqdm import tqdm

            loop = tqdm(distinct, mininterval=0.25, ncols=100)
        by_identifier: dict[str, ConversionResult] = {}
        texts: dict[str, str] = {}  # the text each item was read as
        for identifier in loop:
            if not isinstance(identifier, str):  # a missing value as a table holds it
                error = MissingValueError(
                    f"`identifiers` holds a missing value ({identifier!r}), not an identifier.",
                    argument="identifiers",
                    value=str(identifier),
                )
                by_identifier[identifier] = self._error_result(str(identifier), from_rel, to_rel, error, explain)
                continue
            try:
                read = self._identifier(identifier, source)
                texts[identifier] = read.text
                by_identifier[identifier] = (
                    self._by_default(identifier, read, to_rel, database, source, inference, search)
                    if default
                    else self._answer(identifier, read, from_rel, to_rel, database, source, inference, search)
                )
            except Exception as error:  # noqa: BLE001 - one identifier's error is that item's answer
                by_identifier[identifier] = self._error_result(identifier, from_rel, to_rel, error, explain)
        for identifier in sorted(copies, key=len):  # a copy of a copy follows the copy it copies
            copied = by_identifier[copies[identifier]]
            match = None if copied.match is None else f"copy:{copied.match}"
            if copied.status == "error":
                by_identifier[identifier] = dataclasses.replace(copied, query_id=identifier, match=match)
                continue
            # the copy is read as the item it copies: its words are that item's, and it says it is a copy
            copy = dataclasses.replace(copied, query_id=identifier, match=match)
            codes = [code for code in copied.note_codes() if code in STATUS_NOTE_CODES]
            text = texts.get(copies[identifier], copies[identifier])
            by_identifier[identifier] = dataclasses.replace(
                copy,
                notes=notes.notes_of(
                    copy,
                    self._facts,
                    status_codes=codes,
                    text=text,
                    asked=_asked(database),
                    inference=inference,
                    source=source,
                ),
            )
        by_identifier = {
            identifier: result if result.status == "error" else _without_path(result, explain)
            for identifier, result in by_identifier.items()
        }
        options = {
            "from_release": str(from_rel) if isinstance(from_rel, ReleaseRange) else from_rel,
            "to_release": to_rel,
            "to_database": database,
            "from_database": source,
            "inference": inference,
        }
        if given == "infer":
            options["from_release"] = "infer"
            options["read_at"] = None if from_rel is None else str(from_rel)
            options["dating"] = None if dated is None else dated.sentence
        return ConversionTable(
            tuple(by_identifier[identifier] for identifier in items),
            self.provenance(options),
            SymbolSource(functools.partial(output.authority_symbols, self)),
        )

    def _by_default(
        self,
        identifier: str,
        reading: Reading,
        to_release: int,
        to_database: str,
        from_database: str | None,
        inference: bool,
        search: SearchSettings,
    ) -> ConversionResult:
        """Answer a checked string by the default reading (:py:func:`idtrack.dating.read_by_meanings`), with its path."""
        from idtrack import dating

        return dating.read_by_meanings(
            self, identifier, reading, to_release, to_database, from_database, inference, search
        )

    def _read_where(
        self, text: str, from_release: int | None, from_database: str | None, to_release: int
    ) -> tuple[Readings, bool]:
        """Decide where a string is read, for a conversion and for the batch's copies alike: one rule, one place.

        At *from_release* where the graph holds the string there (:py:meth:`idtrack.engine.Track.reads_at`, the
        engine's own test); otherwise (a release given at which the graph does not hold the string, or no release) by
        the rule without *from_release*: the target release if one of its readings exists there, else the latest
        release at which one does (:py:meth:`idtrack.graph.TheGraph.readings`).

        Args:
            text: The string as read (:py:func:`idtrack.reading.read_identifier`).
            from_release: The release given, or ``None``.
            from_database: The database named as its source.
            to_release: The target release.

        Returns:
            tuple[Readings, bool]: The readings at the release decided, and ``True`` when the release given was set
            aside (``read_at_fallback``).
        """
        if from_release is not None and not self.engine.reads_at(text, from_release, to_release, from_database):
            return self.graph.readings(text, None, from_database, to_release), True
        return self.graph.readings(text, from_release, from_database, to_release), False

    @property
    def _embedding_forms(self) -> tuple[tuple[str, str, re.Pattern[str], str], ...]:
        """The forms in which one database's identifiers embed another's, as the graph measured them.

        From :py:attr:`idtrack.graph.TheGraph.identifier_schemes` (each entry of ``embeds``: a prefix before the other
        database's identifier, ``LOC<NCBI gene id>``, or a suffix after it, ``<UniProt accession>-<n>``), with the
        suffix as a pattern (``#`` its digits). A suffix of ``.<digits>`` is a version, which name resolution reads
        already (the step ``version``), and is left out. Made once per API.

        Returns:
            tuple: ``(embedding database, prefix, pattern of the string, embedded database)``, the pattern's group 1
            the embedded identifier.
        """
        forms = self.__dict__.get("_forms")
        if forms is None:
            found: dict[tuple[str, str, str], tuple[str, str, re.Pattern[str], str]] = {}
            for database, scheme in sorted(self.graph.identifier_schemes.items()):
                for embed in scheme.get("embeds", ()):
                    prefix, suffix, inner = str(embed["prefix"]), str(embed["suffix"]), str(embed["database"])
                    if suffix.startswith(ids.ID_VERSION_DELIMITER) or not (prefix or suffix):
                        continue
                    tail = "".join("[0-9]+" if c == "#" else re.escape(c) for c in suffix)
                    pattern = re.compile(rf"^{re.escape(prefix)}(.+?){tail}$", re.DOTALL)
                    key = (ids.public_name(database), prefix, suffix)
                    found.setdefault(key, (ids.public_name(database), prefix, pattern, inner))
            forms = self.__dict__["_forms"] = tuple(found.values())
        return forms

    def _embedded(self, text: str, from_database: str | None) -> tuple[str, str, str, str] | None:
        """Return the identifier a string embeds in a form the graph measured, or ``None``.

        A string of an embedding form (:py:attr:`_embedding_forms`) embeds an identifier where the part the form leaves
        is an identifier of the embedded database that the graph holds as a link of that database (``LOC7157``: the
        NCBI gene id ``7157``; ``P04637-2``: the Swiss-Prot accession ``P04637``). A rule of the string alone (and of
        the graph), never of a batch. Where the call names a database, only that database's forms and the forms that
        embed its identifiers are read.

        Args:
            text: The string as read.
            from_database: The database the call names, or ``None``.

        Returns:
            tuple | None: ``(kind, identifier, embedded database, embedding database)``: kind ``isoform_entry`` for a
            suffix after the identifier, ``embedded`` for a prefix before it.
        """
        graph = self.graph
        for database, prefix, pattern, inner in self._embedding_forms:
            if from_database is not None and from_database not in (database, inner):
                continue
            matched = pattern.match(text)
            if matched is None:
                continue
            identifier = matched.group(1)
            if identifier not in graph.nodes or graph.node_type(identifier) != ids.EXTERNAL:
                continue
            if any(inner in connection.databases for _gene, connection in graph.xref_edges(identifier)):
                return ("embedded" if prefix else "isoform_entry", identifier, inner, database)
        return None

    @property
    def _delimiters(self) -> frozenset[str]:
        """The punctuation that no identifier of the graph holds (its synonyms aside).

        Such a character joins identifiers into one string (a FASTA header ``sp|P04637|P53_HUMAN``) and is part of none,
        so a string the graph does not hold is read at it as its parts (:py:meth:`_by_form`). Measured over the node
        names of the graph once per API; a synonym is text a database wrote about a gene, not an identifier. White space
        is never a delimiter: it separates the words of a description (a header's text after its identifiers), and
        ``TP 53`` is no list of two identifiers.
        """
        found = self.__dict__.get("_delimiter_set")
        if found is None:
            held: set[str] = set()
            for name in self.graph._frozen().names:
                if not name.startswith(ids.SYNONYM_PREFIX):
                    held.update(c for c in name if not c.isalnum())
            found = self.__dict__["_delimiter_set"] = frozenset(set(string.punctuation) - held - set(ids.SEPARATORS))
        return found

    def _by_form(
        self, text: str, from_release: int | None, from_database: str | None, to_release: int
    ) -> _Inner | _Held | None:
        """Read a string the graph does not hold by its form: the rules of an identifier's form, of the string alone.

        In this order:

        1. **A record Ensembl attaches as written**: a string of an embedding form that is itself a record of the
           embedding database (an isoform accession ``P04637-2``, which Ensembl attaches to translations) is read as
           written where Ensembl attaches it at the release read (*from_release*; without it the target where it is
           attached there, else the latest release at which it is): the genes that hold it there are the reading.
        2. **The identifier it embeds** (:py:meth:`_embedded`): ``P04637-2`` where no translation holds the isoform at
           the release read, as its entry ``P04637`` (match prefix ``isoform_entry``); ``LOC7157`` as the NCBI gene id
           ``7157`` (match prefix ``embedded``).
        3. **The parts of a string joined by characters no identifier holds** (:py:attr:`_delimiters`): a part is
           read only where it is an accession (:py:meth:`_accession`: an Ensembl id, or a record of a database whose
           identifiers are records, written with letters and digits), or an isoform of one; never as a name, a synonym
           or a bare number, which are identifiers only as the whole string. The first such part is read (match prefix
           ``embedded``), the others beside it, so that parts that name other genes make a tie
           (``sp|P04637|P53_HUMAN`` as ``P04637``; ``MAGED4+MAGED4B`` and ``{0}{1}`` stay not found).

        A spelling of a missing value (:py:func:`idtrack.reading.is_missing_value`, ``<NA>``, ``#N/A``) has no such
        form: named with a database, it is looked up as written only.

        Args:
            text: The string as read.
            from_release: The release given, or ``None``.
            from_database: The database the call names, or ``None``.
            to_release: The target release.

        Returns:
            _Inner | _Held | None: How to read it, or ``None`` where it has no such form.
        """
        if is_missing_value(text):
            return None  # a spelling of a missing value is looked up as written only, never by a rule of form
        graph = self.graph
        embedded = self._embedded(text, from_database)
        if embedded is not None:
            kind, identifier, inner, database = embedded
            key = RecordKey(database, text)
            releases = graph.key_releases(key)
            if from_release is not None:  # the release given decides: the record as written where it is held there
                at: int | None = int(from_release) if int(from_release) in releases else None
            else:  # as without a release: the target where it is held there, else the latest release it is held at
                at = int(to_release) if int(to_release) in releases else max((int(r) for r in releases), default=None)
            genes = () if at is None else tuple(sorted({h.gene for h in graph.holders_of_key(key, at)}))
            if at is not None and genes:
                return _Held(at, genes)
            return _Inner(kind, identifier, inner if from_database is None else from_database)
        if not any(c in string.punctuation and c not in ids.SEPARATORS for c in text):
            return None  # no character that could join identifiers (the delimiters are measured only when needed)
        delimiters = self._delimiters
        if not any(c in delimiters for c in text):
            return None
        parts = [p for p in re.split("[" + re.escape("".join(sorted(delimiters))) + "]+", text) if p]
        found: list[str] = []
        for part in dict.fromkeys(parts):
            if part == text:
                continue
            embedded = self._embedded(part, from_database)
            if self._accession(part) or (embedded is not None and embedded[0] == "isoform_entry"):
                found.append(part)
        if not found:
            return None
        return _Inner("embedded", found[0], from_database, tuple(found[1:]))

    def _accession(self, text: str) -> bool:
        """Tell whether a part of a longer string is an accession, which is read as a part (:py:meth:`_by_form`).

        An accession holds letters and digits, and is an Ensembl id of the graph (with or without its version) or a
        record of a database whose identifiers are records (a key of the graph:
        :py:meth:`idtrack.graph.TheGraph.key_releases`, in a database that :py:meth:`idtrack.graph.TheGraph.meanings`
        counts as naming records: a label of its own beside the accession, or an accession scheme the build measured).
        A name, a synonym or a bare number is no accession: it is an identifier only as the whole string. A string
        that is both, a record key and a name that a name authority of the organism gives a gene
        (:py:attr:`idtrack.graph.TheGraph.authority_databases`), is a name unless it is written in the accession scheme
        of a database that keeps it as a record (:py:func:`idtrack.ids.identifier_form`): Ensembl's rows list a few
        symbols in a column of accessions, and a few accessions in a column of names.
        """
        if not (any(c.isalpha() for c in text) and any(c.isdigit() for c in text)):
            return False
        graph = self.graph
        if text not in graph.nodes:  # an Ensembl id without its version (or with one the graph does not hold)
            return bool(graph.versions_of(text) or graph.versions_of(ids.stable_id_of(text)))
        if graph.node_type(text) != ids.EXTERNAL:
            return True  # an Ensembl id of the graph
        databases = {d for _target, connection in graph.xref_edges(text) for d in connection.databases}
        records = {d for d in databases if graph._names_records(d) and graph.key_releases(RecordKey(d, text))}
        if not records:
            return False
        if not graph.authority_databases & (databases - records):
            return True
        form = ids.identifier_form(text)
        return any(graph.identifier_schemes.get(d, {}).get("scheme") == form for d in records)

    def _copies_at(
        self,
        identifiers: list[str],
        from_release: int | ReleaseRange | None,
        from_database: str | None,
        to_release: int,
    ) -> dict[str, str]:
        """Find the copies of a batch (:py:meth:`_copies`); read at a range, the items that are copies at each release."""
        if not isinstance(from_release, ReleaseRange):
            return self._copies(identifiers, from_release, from_database, to_release)
        covered = [int(r) for r in self.graph.releases if int(r) in from_release]
        found = [self._copies(identifiers, release, from_database, to_release) for release in covered]
        return {item: base for item, base in found[0].items() if all(other.get(item) == base for other in found[1:])}

    def _copies(
        self, identifiers: list[str], from_release: int | None, from_database: str | None, to_release: int
    ) -> dict[str, str]:
        """Find the items of a batch that are copies of other items made unique by a single-cell tool.

        An item is a copy when it is another item followed by ``-<digits>``, ``.<digits>`` or ``_<digits>`` (scanpy's,
        R's and other tools' suffixes for repeated names), is no identifier in a form that embeds another
        (:py:meth:`_embedded`: an isoform accession ``P04637-2`` beside ``P04637`` is read by its form, as alone), is
        not itself an exact name at the release its own
        conversion reads it at nor a label of the graph at any release (``IGHV3-30-2``, ``MIR486-2`` are names of their
        own; so is ``RNU6-16``, HGNC's symbol at releases 68 to 72 and a synonym since), is not read by the graph (as a
        synonym) beside an item that the graph does not read at all (``NKX2.2``, a synonym of NKX2-2, beside ``NKX2``,
        which names nothing: a tool repeats the names of an annotation, which the graph reads), and the item it extends is no
        Ensembl or LRG id (``ENSG00000141510.5`` beside ``ENSG00000141510`` is a version) and no versioned accession
        that the item writes with a version (``NM_000546.5`` beside ``NM_000546`` is a version of it, read as one,
        not judged, or a version the accession never had,
        :py:meth:`idtrack.graph.TheGraph.known_versions`). The release is the one
        :py:meth:`convert` reads the item at: *from_release* where the graph holds the item there, else (as without
        *from_release*) the target release if one of its readings exists there, else the latest release at which one
        does, decided by the one rule of :py:meth:`_read_where`. So every item that is not a copy is answered in a batch
        as :py:meth:`convert` answers it alone.

        Args:
            identifiers: The distinct items, as given.
            from_release: The release the items are read at (``None``: as the conversion chooses).
            from_database: The database named as their source.
            to_release: The target release.

        Returns:
            dict[str, str]: ``{copy: the item it copies}``.
        """
        given = set(identifiers)
        copies: dict[str, str] = {}
        for identifier in identifiers:
            if not isinstance(identifier, str):
                continue  # a missing value
            suffix = ids.NUMBERED_SUFFIX.match(identifier.strip())
            if suffix is None or suffix.group(1) not in given or ids.STABLE_ID.match(suffix.group(1).strip()):
                continue  # an Ensembl or LRG id with a version is that id's version, never a copy
            try:
                text = read_identifier(identifier, "identifier", from_database).text
                found, _ = self._read_where(text, from_release, from_database, to_release)  # where convert reads it
            except InputError:  # an item refused by the reading is not a copy; its conversion says why
                continue
            if self._embedded(text, from_database) is not None:
                continue  # an identifier in a form that embeds another (an isoform accession): read by its form
            # an exact name, a label of the graph at another release (a name of its own then, read alone as a synonym
            # now), or an Ensembl id of the graph that names no node (a transcript or translation id without version,
            # as `_convert` reads it): an id of its own, never a copy
            exact = (
                (bool(found.taken) and found.taken[0][1] == "exact")
                or (text in self.graph.nodes and self.graph.node_type(text) == ids.EXTERNAL)
                or (not found.taken and bool(self.graph.versions_of(text)))
            )
            version = bool(found.taken) and (
                self.graph.reading_version(text, *found.taken[0]) is not None
                or found.taken[0][1] == "version_not_judged"
            )
            if exact or version or (not found.taken and self.graph.known_versions(text)):
                continue
            if found.taken and not self._read_anywhere(suffix.group(1), from_release, from_database, to_release):
                continue  # a string the graph reads beside one it does not: no copy of a name, an identifier of its own
            copies[identifier] = suffix.group(1)
        return copies

    def _read_anywhere(
        self, identifier: str, from_release: int | None, from_database: str | None, to_release: int
    ) -> bool:
        """Tell whether the graph reads an item of a batch at all, where :py:meth:`convert` reads it (:py:meth:`_copies`)."""
        try:
            text = read_identifier(identifier, "identifier", from_database).text
            found, _ = self._read_where(text, from_release, from_database, to_release)
        except InputError:
            return False
        return bool(found.taken) or bool(self.graph.versions_of(text))

    def _error_result(
        self,
        identifier: str,
        from_release: int | ReleaseRange | None,
        to_release: int,
        error: BaseException,
        explain: bool,
    ) -> ConversionResult:
        """Return the batch result of an identifier whose conversion raised (with *explain*, an empty path)."""
        result = ConversionResult(
            query_id=identifier,
            graph_id=getattr(error, "identifier", None),
            match=None,
            known_versions=(),
            read_at=_range(from_release),
            read_at_given=_range(from_release),
            read_at_fallback=False,
            from_databases=(),
            to_release=to_release,
            final_database=None,
            candidates=(),
            status="error",
            route=None,
            change=None,
            notes=(Note.of("error"),),
            tie=False,
            decided_by=None,
            record_answer=None,
            agreement=None,
            origins_for=(),
            origins_against=(),
            assembly_relation=None,
            fork=None,
            alternative_locus_genes=(),
            no_target=False,
            no_target_genes=(),
            error=ErrorInfo(type=type(error).__name__, message=str(error), input_error=isinstance(error, InputError)),
            path=_NO_PATH if explain else None,
        )
        return dataclasses.replace(result, notes=notes.notes_of(result, self._facts, status_codes=("error",)))

    # ------------------------------------------------------------------------------------------------------------
    # Where a list comes from

    def date_list(
        self, identifiers: Iterable[str] | GeneList, *, written: str | int | None = None, changes: bool = False
    ) -> ListDate:
        """Date a list by its identifiers: the range of releases they fit alike, or that it cannot tell.

        Each kind of identifier (Ensembl ids; names) is counted at every release at which the graph reads it as that
        release wrote it, and the releases the list is found at alike are its range (:py:mod:`idtrack.dating` states
        the rule). Read the list at its range with ``from_release=listdate.range`` (or ``from_release="infer"``).

        Args:
            identifiers: A :py:class:`idtrack.results.GeneList` (:py:func:`idtrack.lists.read_gene_list`), whose ids
                and names are dated apart, or a sequence of strings (which may hold missing values; not a str).
            written: When the list was written, a year or a month (``2014``, ``"2014-06"``); the range is cut to the
                releases in use then (:py:func:`idtrack.releases.in_use`). ``None``: no time is given.
            changes: Also count what reading the list at its range changes (``changes_if_read_today``,
                ``differ_within_range``); it costs a conversion of the list at every release of the range.

        Returns:
            ListDate: The dating (:py:class:`idtrack.results.ListDate`).

        Raises:
            idtrack.errors.InputError: For an argument that is not valid (the subclass names which).
        """
        from idtrack import dating

        return dating.date_list(self, identifiers, written=written, changes=changes)

    def _read_from(
        self, from_release: int | ReleaseRange | str | None, identifiers: list[Any]
    ) -> tuple[int | ReleaseRange | None, ListDate | None]:
        """Return where a batch is read: a checked ``from_release`` as it is, or for ``"infer"`` the batch's dating.

        Returns:
            tuple: The release or range (``None`` for none, or where ``"infer"`` finds nothing), and the dating
            (``None`` unless ``"infer"`` was given).
        """
        if not isinstance(from_release, str):
            return from_release, None
        from idtrack import dating

        dated = dating.date_list(self, identifiers)  # "infer", the one string `_from_release` passes
        return dated.range, dated

    # ------------------------------------------------------------------------------------------------------------
    # Reports

    def join(
        self,
        a: Any,
        b: Any,
        *,
        to_release: int | None = None,
        to_database: str | None = None,
        from_release_a: int | ReleaseRange | str | None = "infer",
        from_release_b: int | ReleaseRange | str | None = "infer",
        counts_a: Iterable[float] | None = None,
        counts_b: Iterable[float] | None = None,
    ) -> JoinReport:
        """Join two gene lists through identifier history, beside every exact join, with a report of both.

        Each list is read as the package reads a list (:py:func:`idtrack.report.read_list`: by default dated from its
        own identifiers and read at that range) and each feature carried to *to_release*; two features are joined
        where their answers share a gene. Beside it, the exact joins a reader would otherwise make (by gene id without
        version, by symbol, by gene id then symbol) and the release-aware baseline (each list's own release, Ensembl's
        gene record walked) are computed by stated rules (:py:mod:`idtrack.join`). Every feature gets a class of
        ``REPORT_CLASSES["join"]`` (:py:func:`idtrack.report.join_class`); nothing in the report decides a gene.

        Args:
            a: The first list: a :py:class:`idtrack.results.GeneList`, or anything
                :py:func:`idtrack.lists.read_gene_list` reads (a file, a 10x matrix folder, a table or a sequence of
                identifiers).
            b: The second list, likewise.
            to_release: The target release; ``None`` means the graph's snapshot release.
            to_database: The database of the targets shown (``"HGNC Symbol"``); it names the column ``target`` and
                never changes which features are joined. ``None`` means Ensembl gene ids.
            from_release_a: Where the first list is read: ``"infer"`` (dated from its identifiers), a release, a range
                or ``None`` (each identifier where the graph holds it, as :py:meth:`convert` without a release).
            from_release_b: Where the second list is read, likewise.
            counts_a: The first list's counts, one number per feature (molecules summed over cells); ``None``: those the
                list was read with (a 10x matrix folder), if any.
            counts_b: The second list's counts, likewise.

        Returns:
            JoinReport: The table (one row per feature of either list: the standard columns, the exact keys, the
            partners, the counts, what each method does and the class), the summary (per list, by class, route and
            method, by features and by counts), the most counted features of each class and the provenance. Its page
            and sentence: :py:meth:`~idtrack.results.JoinReport.to_html`,
            :py:meth:`~idtrack.results.JoinReport.methods_sentence`; its table:
            :py:meth:`~idtrack.results.JoinReport.to_tsv`.

        Raises:
            idtrack.errors.InputError: For an argument that is not valid (the subclass names which).
        """
        from idtrack import join

        return join.join(
            self,
            a,
            b,
            to_release=to_release,
            to_database=to_database,
            from_release_a=from_release_a,
            from_release_b=from_release_b,
            counts_a=counts_a,
            counts_b=counts_b,
        )

    def crosswalk(self, from_release: int, to_release: int, *, all_ids: bool = False) -> Crosswalk:
        """Return what became of every gene id of one release at another: a whole-release table.

        Every gene id (without version) active at *from_release* that is not active at *to_release* (every one with
        *all_ids*) is converted from *from_release* to *to_release* and classed (``REPORT_CLASSES["crosswalk"]``,
        :py:func:`idtrack.report.crosswalk_class`) by the fields of its conversion (:py:mod:`idtrack.crosswalk`).

        Args:
            from_release: The earlier release (any release of the graph; a later one walks the history backwards).
            to_release: The release the ids are carried to.
            all_ids: Every gene id of *from_release*, not only those not active at *to_release*.

        Returns:
            Crosswalk: The table (:py:data:`idtrack.crosswalk.CROSSWALK_COLUMNS`) and its provenance; written with
            :py:meth:`~idtrack.results.Crosswalk.to_tsv` or :py:meth:`~idtrack.results.Crosswalk.to_parquet` (the extra
            ``parquet``).

        Raises:
            idtrack.errors.InputError: For a release the graph does not cover, or *all_ids* not a boolean.
        """
        from idtrack import crosswalk

        engine = self.engine
        return crosswalk.crosswalk(
            self,
            engine._check_release(from_release, "from_release"),
            engine._check_release(to_release, "to_release"),
            all_ids=_arguments.boolean(all_ids, "all_ids"),
        )

    def map_to_vocabulary(
        self,
        features: Any,
        vocabulary: Any,
        *,
        from_release: int | ReleaseRange | str | None = "infer",
        vocabulary_release: int | ReleaseRange | str | None = "infer",
        ties: str = "none",
    ) -> VocabularyMap:
        """Map a dataset's features onto a model's vocabulary: which feature feeds which token, by a written rule for ties.

        The tokens are read as a gene list (dated unless *vocabulary_release* is given) and carried to the
        vocabulary's release (the last release of their range); the features are read as the package reads a list
        and carried there too, and a feature feeds the tokens its answer's genes have. Where that is several tokens,
        the one written as the feature is, among the tokens of its one gene; else the tie policy *ties*
        (:py:data:`idtrack.results.TIE_POLICIES`): IDTrack never chooses (:py:mod:`idtrack.vocabulary`).

        Args:
            features: The dataset's features in the order of its matrix's columns (``adata.var_names``; a sequence is
                taken position by position), or a file or :py:class:`idtrack.results.GeneList` read as a gene list.
            vocabulary: The vocabulary's tokens (gene ids or symbols), in order: a sequence, a file or a gene list.
            from_release: Where the features are read: ``"infer"`` (dated from them), a release, a range or ``None``.
            vocabulary_release: Where the tokens are read, likewise; a release or a range also names the vocabulary's
                release (a range: its last release); ``None`` reads the tokens as without a release, and the
                vocabulary's release is the graph's snapshot release (so is it where ``"infer"`` finds no range).
            ties: ``"none"`` (default), ``"split"`` or ``"each"``.

        Returns:
            VocabularyMap: The map: the token of each feature (``index``), the plan of what each token sums, the mask
            of the tokens that receive a measured feature, the table per feature with its class, the tie policy and the
            provenance. Its counts: :py:meth:`~idtrack.results.VocabularyMap.report`; a matrix in the vocabulary's
            order: :py:meth:`~idtrack.results.VocabularyMap.apply`.

        Raises:
            idtrack.errors.InputError: For an argument that is not valid (the subclass names which).
        """
        from idtrack import vocabulary as vocabulary_module

        return vocabulary_module.map_to_vocabulary(
            self, features, vocabulary, from_release=from_release, vocabulary_release=vocabulary_release, ties=ties
        )

    def vocabulary_card(self, vocabulary: Any) -> VocabularyCard:
        """Describe a vocabulary: its digest, its dating, what became of its tokens, and tokens that reach one gene.

        Args:
            vocabulary: The tokens, in order: a sequence, a file or a :py:class:`idtrack.results.GeneList`.

        Returns:
            VocabularyCard: The card: the sha256 of the tokens (one per line, UTF-8), their number, their dating, the
            tokens per change at the graph's snapshot release (read at their dated range; ``none`` for a token without
            a change), and the genes that two or more tokens reach (of status ``converted`` or ``no_target``), with the
            cause (:py:data:`idtrack.vocabulary.TWO_TOKEN_CAUSES`). As JSON data:
            :py:func:`idtrack.vocabulary.card_data`.

        Raises:
            idtrack.errors.InputError: For a vocabulary that is not valid.
        """
        from idtrack import vocabulary as vocabulary_module

        return vocabulary_module.vocabulary_card(self, vocabulary)


@dataclasses.dataclass(frozen=True)
class _Inner:
    """A string read as an identifier it embeds (:py:meth:`API._by_form`).

    Attributes:
        kind: The match prefix that says so (``isoform_entry`` or ``embedded``).
        text: The identifier inside the string.
        database: The database whose identifier it is (``None``: as the call named one, or none).
        beside: The other identifiers the same string embeds (parts of a header), read alike.
    """

    kind: str
    text: str
    database: str | None
    beside: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class _Held:
    """A string that is itself a record Ensembl attaches (:py:meth:`API._by_form`): its holders at a release."""

    release: int
    genes: tuple[str, ...]


__all__ = ["API"]
