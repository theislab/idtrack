"""IDTrack: tracks gene identifiers through Ensembl releases, genome assemblies and external databases.

A graph of one organism (:py:class:`idtrack.TheGraph`) holds Ensembl's gene, transcript and translation ids of the
releases it covers, Ensembl's history between the gene ids and the identifiers of external databases that Ensembl
attaches to them. :py:class:`idtrack.API` opens a graph by its name (:py:meth:`idtrack.API.open`: an organism,
``<organism>@<release>``, a content digest or a file), fetches a released graph (:py:meth:`idtrack.API.fetch`), loads
a graph file (:py:meth:`idtrack.API.load`) or builds one from Ensembl (:py:meth:`idtrack.API.build`), and answers on
it. :py:meth:`idtrack.API.convert` and :py:meth:`idtrack.API.convert_many` answer two questions: without a release,
what an identifier denotes (read where the graph holds it, its other meanings over the releases listed); with a
release, a range of releases or ``"infer"``, what became of what that release called so. Both return the typed results
of :py:mod:`idtrack.results`, each with what it rests on: its route, its change, notes, rows of evidence and, asked
for, its path.

The names of the package, each ``idtrack.<name>``:

- the entry point: :py:class:`~idtrack.API`;
- the results: :py:class:`~idtrack.ConversionResult` (with :py:class:`~idtrack.Candidate`,
  :py:class:`~idtrack.Note`, :py:class:`~idtrack.OtherReading`, :py:class:`~idtrack.ErrorInfo`,
  :py:class:`~idtrack.ExplainedPath`, :py:class:`~idtrack.PathNode`, :py:class:`~idtrack.PathStep` and
  :py:class:`~idtrack.GenePlace`), :py:class:`~idtrack.ConversionTable` with its :py:class:`~idtrack.Provenance`,
  :py:class:`~idtrack.NameMatch`, :py:class:`~idtrack.SourceInference`, :py:class:`~idtrack.GraphDescription`,
  :py:class:`~idtrack.AssemblyDescription`, :py:class:`~idtrack.ReleaseDate` (the month Ensembl published a
  release, :py:mod:`idtrack.releases`), :py:class:`~idtrack.GeneList`, :py:class:`~idtrack.ListDate`,
  :py:class:`~idtrack.JoinReport`, :py:class:`~idtrack.Crosswalk`, :py:class:`~idtrack.VocabularyMap`,
  :py:class:`~idtrack.VocabularyCard`, :py:class:`~idtrack.GeneLife` and :py:class:`~idtrack.GeneVersion`; the words
  of every output are the tables of :py:mod:`idtrack.results` (:py:data:`idtrack.results.STATUSES`,
  :py:data:`idtrack.results.ROUTES`, :py:data:`idtrack.results.CHANGES`, :py:data:`idtrack.results.NOTE_CODES`, ...);
- :py:class:`~idtrack.ReleaseRange`: a range of releases (:py:mod:`idtrack.releases`), what an identifier is read at,
  and :py:func:`~idtrack.in_use`: the releases a list written in a year can be at;
- :py:func:`~idtrack.read_gene_list`: a gene list read from the files people have (:py:mod:`idtrack.lists`), which
  :py:meth:`idtrack.API.date_list` dates (:py:mod:`idtrack.dating`);
- the settings: :py:class:`~idtrack.SearchSettings` (how a search runs) and :py:class:`~idtrack.GraphSettings`
  (the graph's caches, and when an external id is too common to identify a gene);
- the graph, its self-tests and building: :py:class:`~idtrack.TheGraph`, :py:class:`~idtrack.GraphChecks` and
  :py:class:`~idtrack.CheckResult`, :py:class:`~idtrack.GraphMaker`, :py:class:`~idtrack.DatabaseManager` and
  :py:class:`~idtrack.ExternalDatabases`;
- the errors: :py:class:`~idtrack.IdtrackError` and the classes derived from it (:py:mod:`idtrack.errors`);
- :py:class:`~idtrack.HarmonizeFeatures`, which converts the features of several AnnData files to one list of genes
  (it needs the ``harmonize`` extra).

The names are imported on first access (``idtrack.API`` imports the query side only: the graph, the engine
and the results; building a graph imports the build stack; ``idtrack.HarmonizeFeatures`` needs the ``harmonize``
extra), so that ``import idtrack`` itself is cheap. ``__all__``, and so ``from idtrack import *``, holds the names
that every install has; ``HarmonizeFeatures`` is imported by its name only.

Modules: :py:mod:`idtrack.api` (the API), :py:mod:`idtrack.results` (typed results), :py:mod:`idtrack.errors`
(the error hierarchy), :py:mod:`idtrack.settings`, :py:mod:`idtrack.organisms` (the organism table),
:py:mod:`idtrack.catalogue` (graphs by name, the catalogue of released graphs, fetching),
:py:mod:`idtrack.releases` (the months Ensembl published its releases), :py:mod:`idtrack.reading` (how a string is
read before it is looked up), :py:mod:`idtrack.lists` (reading gene lists), :py:mod:`idtrack.dating` (dating a list,
reading by meanings and at a range of releases), :py:mod:`idtrack.notes` (the change and the notes of an answer),
:py:mod:`idtrack.output` (the files a conversion table is written to), :py:mod:`idtrack.join`,
:py:mod:`idtrack.crosswalk` and :py:mod:`idtrack.vocabulary` (the join of two lists, whole-release tables, the map
onto a model's vocabulary), :py:mod:`idtrack.ids` (the graph's vocabulary), :py:mod:`idtrack.graph` (the graph and
its file), :py:mod:`idtrack.engine` (the search and the rules that decide an answer), :py:mod:`idtrack.checks` (the
self-tests of a graph), :py:mod:`idtrack.build` (Ensembl access, tables and the graph builder) and
:py:mod:`idtrack.harmonize`.
"""

import importlib
from typing import Any

from idtrack._version import package_version

__version__: str = package_version()

_EXPORTS: dict[str, str] = {
    "API": "idtrack.api",
    # results
    "AssemblyDescription": "idtrack.results",
    "Candidate": "idtrack.results",
    "ConversionResult": "idtrack.results",
    "ConversionTable": "idtrack.results",
    "Crosswalk": "idtrack.results",
    "ErrorInfo": "idtrack.results",
    "ExplainedPath": "idtrack.results",
    "GeneLife": "idtrack.results",
    "GeneList": "idtrack.results",
    "GenePlace": "idtrack.results",
    "GeneVersion": "idtrack.results",
    "GraphDescription": "idtrack.results",
    "JoinReport": "idtrack.results",
    "ListDate": "idtrack.results",
    "NameMatch": "idtrack.results",
    "Note": "idtrack.results",
    "PathNode": "idtrack.results",
    "PathStep": "idtrack.results",
    "OtherReading": "idtrack.results",
    "Provenance": "idtrack.results",
    "ReleaseDate": "idtrack.results",
    "SourceInference": "idtrack.results",
    "VocabularyCard": "idtrack.results",
    "VocabularyMap": "idtrack.results",
    "ReleaseRange": "idtrack.releases",
    "in_use": "idtrack.releases",
    "read_gene_list": "idtrack.lists",
    # settings
    "GraphSettings": "idtrack.settings",
    "SearchSettings": "idtrack.settings",
    # the graph, the self-tests, building
    "TheGraph": "idtrack.graph",
    "CheckResult": "idtrack.checks",
    "GraphChecks": "idtrack.checks",
    "DatabaseManager": "idtrack.build",
    "ExternalDatabases": "idtrack.build",
    "GraphMaker": "idtrack.build",
    # errors
    "ArgumentTypeError": "idtrack.errors",
    "BuildError": "idtrack.errors",
    "EnsemblAccessError": "idtrack.errors",
    "EnsemblDownloadError": "idtrack.errors",
    "EnsemblRestError": "idtrack.errors",
    "EnsemblSchemaError": "idtrack.errors",
    "ExternalsError": "idtrack.errors",
    "ExternalsReleaseNotCoveredError": "idtrack.errors",
    "GraphFileError": "idtrack.errors",
    "GraphMismatchError": "idtrack.errors",
    "HistoryValidationError": "idtrack.errors",
    "IdtrackError": "idtrack.errors",
    "InactiveAtReleaseError": "idtrack.errors",
    "InputError": "idtrack.errors",
    "IntegrityError": "idtrack.errors",
    "InvalidArgumentError": "idtrack.errors",
    "MissingValueError": "idtrack.errors",
    "SearchBudgetExceededError": "idtrack.errors",
    "TableFormatError": "idtrack.errors",
    "UnknownAssemblyError": "idtrack.errors",
    "UnknownDatabaseError": "idtrack.errors",
    "UnknownIdentifierError": "idtrack.errors",
    "UnknownOrganismError": "idtrack.errors",
    "UnknownReleaseError": "idtrack.errors",
    "UnknownVersionError": "idtrack.errors",
}

# Names that need the `harmonize` extra: reachable by name, left out of `__all__` so that a star import works on the
# plain install (the extra is optional).
_EXTRA_EXPORTS: dict[str, str] = {"HarmonizeFeatures": "idtrack.harmonize"}

__all__: list[str] = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    """Import a public name on first access (PEP 562).

    Args:
        name: The name.

    Returns:
        Any: The object.

    Raises:
        AttributeError: For a name the package does not export.
    """
    module = _EXPORTS.get(name) or _EXTRA_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the module's names, including the public names not imported yet.

    Returns:
        list[str]: The names.
    """
    return sorted(set(globals()) | set(_EXPORTS) | set(_EXTRA_EXPORTS))
