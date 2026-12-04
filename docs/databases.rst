.. _databases:

==================
External Databases
==================

Which external databases a graph holds, why the names that :py:meth:`idtrack.API.external_databases` and
:py:meth:`idtrack.API.final_databases` list are not the names of the externals configuration, which name to pass as
``to_database`` or ``from_database``, and how to change the selection.


.. _selected-databases:

The selection a graph is built with
-----------------------------------

Ensembl's tables attach the identifiers of dozens of external databases to its genes, transcripts and translations.
A graph holds those of the **selected databases**: the entries with ``Include: true`` of the organism's **externals
configuration**, a YAML file of ``(form, database, assembly)`` entries with the releases at which Ensembl has each.
Every organism ships one, ``idtrack/default_config/<organism>_externals_modified.yml``, written from the organism's
template (``<organism>_externals_template.yml``, every database Ensembl has for it) by the allowlists of
:py:data:`idtrack.build.default_externals.DEFAULT_EXTERNALS`. The shipped selections follow one set for every
organism, with the species' own symbol databases:

.. list-table::
    :header-rows: 1
    :widths: 16 84

    * - Form
      - Selected (where the organism's template has them)
    * - gene
      - the species' symbol databases (``HGNC Symbol``, ``MGI Symbol``, ``RGD Symbol``, ``ZFIN``, ``VGNC Symbol``),
        NCBI's gene ids and symbols (``EntrezGene``, ``NCBI gene (formerly Entrezgene)``), ``UniProtKB Gene Name``,
        ``RFAM`` and ``miRBase`` with their labels, Havana, Vega and clone-based names, and the synonyms that the
        symbol databases, NCBI and ``UniProtKB Gene Name`` record
    * - transcript
      - ``CCDS`` with its labels, Havana transcripts, RefSeq mRNA and ncRNA, curated and predicted
        (``RefSeq_mRNA``, ``RefSeq_ncRNA``, ``RefSeq_mRNA_predicted``, ``RefSeq_ncRNA_predicted``), NCBI's gene ids
        and symbols with the synonyms NCBI records
    * - translation
      - Havana translations, RefSeq peptides (``RefSeq_peptide``, ``RefSeq_peptide_predicted``), UniProt
        (``Uniprot/SWISSPROT``, ``Uniprot/SPTREMBL``), NCBI's gene ids and symbols with the synonyms NCBI records

**Records.** An entry of the configuration may carry ``Class: records`` (:py:data:`idtrack.build.externals.CLASSES`;
an entry without a class is of the class ``identifier``). The accessions of a database selected as records are
nodes of the graph and rows of its key tables (who holds the record at each release, whether it is the gene's own:
:py:meth:`idtrack.TheGraph.holders_of_key`, :py:meth:`idtrack.TheGraph.keys_of`), and never links: no conversion reads
or follows them, so a string that only such a database writes is not found (:ref:`reading`), but for an isoform
accession, which is read by the rules of its form (:ref:`reading-forms`). The shipped
configurations select as records the symbol committees' own record ids, the accessions of the rows whose labels are
the species' symbols (``HGNC``, ``MGI``, ``VGNC``, ``RGD``, ``ZFIN_ID``: ``HGNC:11998``, ``MGI:98834``,
``ZDB-GENE-...``), and UniProt's isoform accessions (``Uniprot_isoform``: ``P04637-2``), each where the organism's
template has them (:py:data:`idtrack.build.default_externals.DEFAULT_RECORDS`). A record is one key whatever its
spelling: where a database changed how it writes its accessions (HGNC's ids are bare numbers up to release 75 and
carry ``HGNC:`` from 76), the build measures from Ensembl's rows which forms are spellings of one scheme and names
each record by the spelling of the latest release; the graph's record states what it found per database
(:py:attr:`idtrack.graph.GraphRecord.identifier_schemes`, ``spellings`` and ``scheme``).

Not selected in any shipped configuration: RNAcentral, UniProt's secondary accessions and entry names, and most
databases of other kinds (ArrayExpress, Reactome, ...); nor the symbols of another species that Ensembl attaches to
some genes (HGNC symbols on mouse, rat and zebrafish genes, MGI symbols on rat genes). An identifier of a database the
graph does not hold, or holds as records only, is not found, never another gene (:ref:`limitation-databases`).
Whatever the selection, the graph holds every gene's **display name** at every release (Ensembl's own name of the gene
there, :ref:`concept-ranking`), under whatever database Ensembl filed it.

A graph records the selection it was built with (:py:class:`idtrack.graph.GraphRecord`), and a graph file under the
expected name that was built with another selection is refused by :py:meth:`idtrack.API.build` with
:py:class:`idtrack.errors.GraphMismatchError`, which names the difference: a graph never answers for another.


.. _database-filing:

How Ensembl's names are filed under a selected database
-------------------------------------------------------

A selected database is named by what it is today, but Ensembl renamed and refiled databases over the releases. The
graph reads each selected database, at every release, as every database of Ensembl whose links continue it
(:py:mod:`idtrack.build.continuity`; :py:meth:`idtrack.DatabaseManager.database_filing`):

* RefSeq's mRNA and ncRNA accessions were ``RefSeq_dna`` up to release 63 (``RefSeq_mRNA`` and ``RefSeq_ncRNA`` from
  64), the predicted ones ``RefSeq_dna_predicted``; each accession goes by its form (``NM_`` to ``RefSeq_mRNA``,
  ``NR_`` to ``RefSeq_ncRNA``). In human, Ensembl's tables still hold links under ``RefSeq_dna`` at GRCh37's releases
  65, 67, 68 and 70 and at 76, the first of GRCh38; their accessions are read by the same rule;
* Rfam's and miRBase's accessions and labels lay on transcripts up to release 62; in human, CCDS's ids lay on
  translations up to 53 and UniProt's gene names on translations at 62;
* the HGNC symbols projected onto the genes of pig, the macaques, marmoset, chimpanzee, gorilla, rabbit and mouse lemur
  were ``HGNC_curated_gene`` and ``HGNC_automatic_gene`` up to release 60 (a graph names them by their labels,
  ``HGNC (curated)`` and ``HGNC (automatic)``).

An Ensembl database continues a selected one where, between two adjacent releases, at least half of the links (an
identifier and its gene) of the database that leaves move to the other
(:py:data:`idtrack.build.continuity.CONTINUITY_SHARE`, 0.5), and, where the selected database is the one that leaves,
they are also at least half of the other's links (:py:mod:`idtrack.build.continuity` states the rule in full): rhesus
``WikiGene``, which at release 54 takes over nearly all of NCBI's symbols on genes, is refused, since they are a small
share of its own links: it mirrors NCBI's symbols rather than continuing them. What each selected database holds is in
the graph's record; the databases that Ensembl filed under other names or forms at some releases, in human:

.. literalinclude:: examples/databases/01_filing.py
    :language: python

.. literalinclude:: examples/databases/01_filing.out
    :language: text

and in pig and the macaques (cynomolgus has no such refiling):

.. literalinclude:: examples/databases/02_other_organisms.py
    :language: python

.. literalinclude:: examples/databases/02_other_organisms.out
    :language: text


.. _database-names:

The names a graph lists
-----------------------

Three things make the names of a graph differ from the names of its configuration:

1. **One name means one kind of identifier.** Where Ensembl gives the labels and the accessions of a database one
   name, the labels take a name of their own, the same at every release: NCBI's symbols are ``NCBI gene (formerly
   Entrezgene)`` (``EntrezGene`` is NCBI's gene numbers), the labels of ``RFAM``, ``miRBase`` and ``CCDS`` are
   ``RFAM label``, ``miRBase label`` and ``CCDS label``. The graph's record gives these names
   (``record.label_names``, and ``record.renamed_databases`` for names of earlier releases that are no databases of
   the graph: passing one raises :py:class:`idtrack.errors.UnknownDatabaseError`, whose message names the graph's
   name).
2. **Display names are held under the name of their database's labels.** A gene's display name that no selected
   database gives it is held as a label of the database Ensembl filed it under: ``HGNC (curated)`` and ``HGNC
   (automatic)`` (HGNC's projections), ``UniProtKB/Swiss-Prot``, ``UniProtKB/TrEMBL`` and ``UniProtKB/SpliceVariant``
   (UniProt's entry names), ``RefSeq DNA`` and ``RefSeq peptide`` (RefSeq's), ``RFAM gene name``, ``miRBase gene
   name``, ``IMGT/GENE-DB``. They are not in the configuration, since
   they are held whatever it selects.
3. **Synonyms are read under their database's name.** The configuration selects the synonyms a database records as
   ``synonym_id::<database>``; a graph has no database of that name: ``from_database="HGNC Symbol"`` covers HGNC's
   synonyms, and a synonym is never a target (:ref:`reading-match`).

:py:meth:`idtrack.API.external_databases` lists every external database of the graph, at any release and on any
assembly: the values ``from_database`` accepts. :py:meth:`idtrack.API.final_databases` lists, for one target release,
the databases of the assembly that serves it, and the two Ensembl gene namespaces (``ensembl_gene``, the id with its
version, and ``base_ensembl_gene``, without): the values ``to_database`` accepts there (letter case ignored).
:py:meth:`idtrack.API.databases_by_assembly` and :py:meth:`idtrack.API.database_forms` say on which assembly and form
each lies. For human at 115:

.. literalinclude:: examples/databases/03_names.py
    :language: python

.. literalinclude:: examples/databases/03_names.out
    :language: text

Which name to pass:

.. list-table::
    :header-rows: 1
    :widths: 36 64

    * - To get
      - ``to_database``
    * - The Ensembl gene id with version (default) / without
      - ``ensembl_gene`` / ``base_ensembl_gene``
    * - The symbol of the organism's name authority
      - The organism's symbol databases (:ref:`organisms`, :py:data:`idtrack.organisms.SYMBOL_DATABASES`):
        ``HGNC Symbol`` (human, gorilla, rabbit), ``MGI Symbol`` (mouse), ``RGD Symbol`` (rat), ``ZFIN`` (zebrafish),
        ``VGNC Symbol`` and ``HGNC Symbol`` (pig, the macaques, marmoset, chimpanzee, mouse lemur)
    * - NCBI's gene id / NCBI's symbol
      - ``EntrezGene`` / ``NCBI gene (formerly Entrezgene)``
    * - RefSeq accessions
      - ``RefSeq_mRNA``, ``RefSeq_ncRNA``, ``RefSeq_peptide``, and their ``_predicted`` forms (``XM_``, ``XR_``,
        ``XP_``)
    * - UniProt accessions
      - ``Uniprot/SWISSPROT`` (reviewed), ``Uniprot/SPTREMBL`` (unreviewed)
    * - UniProt's gene names
      - ``UniProtKB Gene Name``

A gene can have no id in the database asked for: the result is then ``no_target`` (:ref:`concept-statuses`).


.. _changing-the-selection:

Changing the selection
----------------------

A file ``<organism>_externals_modified.yml`` in the local repository replaces the shipped selection for every graph
built in that repository; a graph built so records it and is refused under another. A selection is changed by
setting ``Include`` (and ``Class``) of entries of the template, by hand or with
:py:func:`idtrack.build.default_externals.apply_allowlist`, and written with
:py:func:`idtrack.build.externals.write_externals_yaml`. The tutorial on the externals configuration,
:doc:`_notebooks/07_externals_configuration`, walks through it, and keeps several selections (profiles) in their own
local repositories. Selecting more databases makes the graph larger and its build longer; selecting fewer leaves out
identifiers that would otherwise be found, and with them evidence that ranks candidates (support).

A release after the last one a configuration lists takes that last release's settings, and the graph's record says
so; ``ExternalDatabases.extend_modified_yaml`` (:py:class:`idtrack.build.ExternalDatabases`) extends a file to new
releases. The shipped files list Ensembl releases up to 116.
