=========
Reference
=========

Every public class, function and constant of IDTrack, one page per module. Names without a leading underscore are
public. The names a user needs most are importable from ``idtrack`` itself (``from idtrack import API``); they are
documented under the module that holds them.

.. automodule:: idtrack


The public API at a glance
--------------------------

**Loading, building and converting** (:doc:`api`): :py:class:`idtrack.API`.

.. list-table::
    :header-rows: 1
    :widths: 36 64

    * - Method
      - Does
    * - :py:meth:`~idtrack.API.fetch`, :py:meth:`~idtrack.API.open`
      - Fetch a released graph by name into the repository and load it; load a graph by its name (an organism,
        ``<organism>@<release>``, a content digest or a file) without the network (:doc:`catalogue`).
    * - :py:meth:`~idtrack.API.build`, :py:meth:`~idtrack.API.load`, :py:meth:`~idtrack.API.graph_path`
      - Build a graph (or load its file from the local repository); load a graph file; the path of a graph's file.
    * - :py:meth:`~idtrack.API.provenance`
      - The provenance every output carries: version, graph and digest, options, time.
    * - :py:meth:`~idtrack.API.convert`, :py:meth:`~idtrack.API.convert_many`
      - Convert one identifier, or a batch.
    * - :py:meth:`~idtrack.API.date_list`
      - Date a list from its identifiers: the range of releases it fits alike, or that it cannot tell.
    * - :py:meth:`~idtrack.API.genes_named`, :py:meth:`~idtrack.API.names_of`, :py:meth:`~idtrack.API.gene_to_database`
      - Which genes a name names; the names of a gene; a gene's ids in a database.
    * - :py:meth:`~idtrack.API.describe`, :py:meth:`~idtrack.API.releases`, :py:meth:`~idtrack.API.external_databases`,
        :py:meth:`~idtrack.API.final_databases`, :py:meth:`~idtrack.API.databases_by_assembly`,
        :py:meth:`~idtrack.API.database_forms`
      - What a graph holds.
    * - :py:meth:`~idtrack.API.release_dates`
      - The month Ensembl published each release of the graph.
    * - :py:meth:`~idtrack.API.join`, :py:meth:`~idtrack.API.crosswalk`, :py:meth:`~idtrack.API.map_to_vocabulary`,
        :py:meth:`~idtrack.API.vocabulary_card`
      - Two lists joined, with the report; what became of every gene id of a release; a dataset's features onto a
        model's vocabulary, and the vocabulary's card.
    * - :py:meth:`~idtrack.API.ensembl_organism`, :py:meth:`~idtrack.API.database_manager`,
        :py:meth:`~idtrack.API.configure_logger`
      - Ensembl's name and newest release of an organism (network); the manager of a graph's tables; logging.

**Results** (:doc:`results`): :py:class:`idtrack.results.ConversionResult` with its
:py:class:`~idtrack.results.Candidate` objects, its :py:class:`~idtrack.results.Note` objects,
:py:class:`~idtrack.results.OtherReading`, :py:class:`~idtrack.results.ErrorInfo` and, with ``explain=True``,
:py:class:`~idtrack.results.ExplainedPath` (:py:class:`~idtrack.results.PathNode`,
:py:class:`~idtrack.results.PathStep`, :py:class:`~idtrack.results.SharedIdentifierCheck`) and its rows of evidence
(:py:class:`~idtrack.results.EvidenceRow`); a batch's
:py:class:`~idtrack.results.ConversionTable` with its :py:class:`~idtrack.results.Provenance`;
:py:class:`~idtrack.results.NameMatch`, :py:class:`~idtrack.results.SourceInference`,
:py:class:`~idtrack.results.GraphDescription`, :py:class:`~idtrack.results.AssemblyDescription`,
:py:class:`~idtrack.results.ReleaseDate` and :py:class:`idtrack.releases.ReleaseRange`; and the results of lists,
joins, crosswalks, vocabularies and genes (:py:class:`~idtrack.results.GeneList`,
:py:class:`~idtrack.results.ListDate`, :py:class:`~idtrack.results.JoinReport`,
:py:class:`~idtrack.results.Crosswalk`, :py:class:`~idtrack.results.VocabularyMap`,
:py:class:`~idtrack.results.VocabularyCard`, :py:class:`~idtrack.results.GeneLife`). Their vocabularies (every word
with its meaning, gathered in the :doc:`../glossary`): :py:data:`~idtrack.results.STATUSES`,
:py:data:`~idtrack.results.ROUTES`, :py:data:`~idtrack.results.CHANGES`, :py:data:`~idtrack.results.NOTE_CODES`,
:py:data:`~idtrack.results.NOTE_TONES`, :py:data:`~idtrack.results.REPORT_CLASSES`,
:py:data:`~idtrack.results.STEP_KINDS`, :py:data:`~idtrack.results.STATEMENTS`, :py:data:`~idtrack.results.ORIGINS`,
:py:data:`~idtrack.results.EVIDENCE_KINDS`, :py:data:`~idtrack.results.DECIDED_BY`,
:py:data:`~idtrack.results.AGREEMENTS`, :py:data:`~idtrack.results.PLACE_CLASSES`,
:py:data:`~idtrack.results.ASSEMBLY_RELATIONS`, :py:data:`~idtrack.results.WRITERS`,
:py:data:`~idtrack.results.AUTHORITY_RELATIONS`,
:py:data:`~idtrack.results.MATCH_STEPS`, :py:data:`~idtrack.results.MATCH_PREFIXES`,
:py:data:`~idtrack.results.READING_REASONS`, :py:data:`~idtrack.results.STEP_REASONS`,
:py:data:`~idtrack.results.SHARED_IDENTIFIER_RULES` (explained in :doc:`../concepts`).

**Outputs** (:doc:`output`): the standard columns of a table and its provenance, written as TSV, JSON or xlsx
(:py:meth:`idtrack.results.ConversionTable.to_tsv` and the other writers) and read back.

**Graphs by name** (:doc:`catalogue`): the catalogue of released graphs, the names of a graph, fetching.

**Errors** (:doc:`errors`): every error is an :py:class:`idtrack.errors.IdtrackError`; a caller's mistake is an
:py:class:`~idtrack.errors.InputError` that names the argument and the valid values.

**Settings** (:doc:`settings`): :py:class:`idtrack.settings.SearchSettings` (budget and bridges of a search),
:py:class:`~idtrack.settings.GraphSettings` (a loaded graph's caches), :py:func:`~idtrack.settings.configure_ensembl`
(how Ensembl is reached).

**Release dates** (:doc:`releases`): :py:func:`idtrack.releases.release_date`,
:py:func:`~idtrack.releases.release_dates`, :py:func:`~idtrack.releases.releases_in`,
:py:func:`~idtrack.releases.in_use`, :py:func:`~idtrack.releases.archive_site` and
:py:func:`~idtrack.releases.provenance`, from the table that ships with the package (:doc:`../releases`).

**Lists and dating** (:doc:`lists`, :doc:`dating`): :py:func:`idtrack.lists.read_gene_list` reads the files people
have, without a graph; :py:func:`idtrack.dating.date_list` (through :py:meth:`idtrack.API.date_list`) dates a list and
:py:func:`idtrack.dating.read_at_range` reads an identifier at a range of releases (:doc:`../dating`).

**Reports** (:doc:`join`, :doc:`crosswalk`, :doc:`vocabulary`, :doc:`report`): a join of two lists with its table, page
and Methods sentence (:py:meth:`idtrack.results.JoinReport.to_html`,
:py:meth:`~idtrack.results.JoinReport.methods_sentence`), the whole-release table
(:py:meth:`idtrack.results.Crosswalk.to_tsv`), the vocabulary map with :py:meth:`idtrack.results.VocabularyMap.apply`
and the card; their classes and writers (:py:func:`idtrack.report.write_table`) in :py:mod:`idtrack.report`
(:doc:`../joining`, :doc:`../crosswalks`, :doc:`../vocabularies`).

**Harmonization** (:doc:`harmonize`): :py:class:`idtrack.harmonize.HarmonizeFeatures` and its pure core.

**The command line**: :doc:`../cli`.


Modules
-------

.. toctree::
   :maxdepth: 1

   api
   catalogue
   results
   output
   errors
   settings
   organisms
   releases
   lists
   dating
   join
   crosswalk
   vocabulary
   report
   reading
   notes
   harmonize
   ids
   graph
   engine
   checks
   build
