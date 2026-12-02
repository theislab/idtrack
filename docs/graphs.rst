.. _graphs-by-name:

==============
Graphs by Name
==============

IDTrack answers from a graph of one organism's identifier history (:ref:`concept-graph`). A graph is built once from
Ensembl's tables (``idtrack build``: hours for human, :doc:`performance`) or **fetched**: each version of IDTrack lists
the graphs released with it, and ``idtrack fetch`` puts one into a folder in seconds, checked by its content digest.
Every command and function that takes a graph then takes its **name**.


Fetch a graph
-------------

.. code-block:: console

    $ idtrack fetch human
    $ idtrack graphs

``idtrack fetch human`` downloads the newest graph this version lists for human into the repository (below), then
prints the file, its size, where it came from and the time, and the line ``content digest: ok (<digest>)``. The file
is written under a temporary name; the content digest is computed from its content and only when it is the
catalogue's does the file take its name, so a broken or tampered download is never taken for the graph. A graph the
repository holds already is checked and kept. From Python, :py:meth:`idtrack.API.fetch` fetches (unless the
repository holds the graph) and loads in one call:

.. code-block:: python

    from idtrack import API

    api = API.fetch("human")                # the newest graph this version lists; API.fetch("human", 115) pins it
    print(api.provenance().graph_digest)

``idtrack graphs`` lists what this version's catalogue holds and what the repository holds, one tab-separated line
each: the name, the releases, the graph format, the first 12 characters of the content digest (itself a name of the
graph), the size, and the state. ``present``: the repository holds the graph; ``absent``: it does not; ``other_graph``:
a file under the released graph's name records another digest (a graph of your own, which the released graph's name
never opens); ``not_readable``: the graph is of a format this version does not read; ``not_listed``: a graph of the
repository that the catalogue does not list (one you built). ``--json`` gives the full digests and the paths.
:py:func:`idtrack.catalogue.states` is the same list in Python.

``idtrack fetch --digest <digest>`` fetches the graph of a digest (12 or more of its characters), ``--all`` every
graph of the catalogue. Fetching is the only thing besides a build that uses the network for graphs; it costs the
download of the file (the sizes are in :doc:`performance`) and a check of seconds.


The names of a graph
--------------------

.. list-table::
    :header-rows: 1
    :widths: 34 66

    * - Name
      - The graph
    * - ``idtrack_cache/graph_homo_sapiens_assembly38_min48_max115.npz``
      - That file (any path; a string that holds a path separator or ends in ``.npz`` is a path).
    * - ``human``, ``homo_sapiens``, ``Homo sapiens``
      - The organism's released graph of the newest snapshot release the catalogue lists (:doc:`organisms`).
    * - ``human@115``
      - The organism's released graph of that snapshot release.
    * - ``f922779314f8`` (12 to 64 characters)
      - The graph whose content digest starts so, of the catalogue or of the repository.

``idtrack convert human TP53``, ``idtrack info human@115``, ``idtrack verify f922779314f8``,
``API.open("human")``: each resolves the name in the repository and never uses the network. A released graph the
repository does not hold is an error that names the command that fetches it:

.. code-block:: text

    idtrack: error: The repository `idtrack_cache` does not hold the graph homo_sapiens@115 (content digest
    f922779314f8); fetch it with `idtrack fetch homo_sapiens@115`.

Where the catalogue lists no graph of an organism (or of that release), its name means the graph ``idtrack build``
writes for the organism's whole window (the newest snapshot the repository holds, for an organism alone), so that a
graph you built is named the same way.

**The repository** is the folder of graph files: ``-r``/``--repository`` of every command and ``repository=`` of
:py:meth:`idtrack.API.fetch` and :py:meth:`idtrack.API.open`; without them the environment variable
``IDTRACK_REPOSITORY``; without it ``idtrack_cache`` in the working folder. It is the folder ``idtrack build`` writes
its tables and graphs into, so fetched and built graphs live side by side.


The content digest
------------------

A graph's **content digest** (64 hexadecimal characters) is computed from its content: its identifiers, links,
names, places and marks. Two builds of one graph from the same tables give the same digest on any machine, while their
files differ in their bytes (a file records the date it was built), so the digest, not the file's checksum, says
which graph a file holds. It is what a paper cites: every output of IDTrack carries it
(:ref:`cli-outputs`), and ``idtrack verify <graph>`` computes it again from the file and says whether the graph is one
this version lists:

.. code-block:: text

    format and record: ok (homo_sapiens, releases 48 to 115)
    content digest: ok (f922779314f8a27dd1d1a7a4f24e7b6a316fa7fb8f7b071f3d66857095682cfb)
    released graph: homo_sapiens@115 of this version's catalogue
    verified

To pin a project to one graph, name it by its digest (``idtrack fetch --digest f922779314f8`` and
``idtrack convert f922779314f8 ...``): another graph never answers under that name.


Mirrors
-------

``--from`` (``source=`` of :py:meth:`idtrack.API.fetch`) fetches from a mirror instead of the catalogue's addresses:
a folder (a copy on a shared disk, for a cluster without internet access), a ``file://`` address, or the address of a
folder on a web server (an institute's copy, a deposit of the files). The digest still decides: a mirror can serve a
file only if its content is the released graph.

.. code-block:: console

    $ idtrack fetch human --from /shared/idtrack_graphs

.. code-block:: text

    idtrack_cache/graph_homo_sapiens_assembly38_min48_max115.npz	155.6 MB	from /shared/idtrack_graphs/graph_homo_sapiens_assembly38_min48_max115.npz (the published file)	7.1 s
    content digest: ok (f922779314f8a27dd1d1a7a4f24e7b6a316fa7fb8f7b071f3d66857095682cfb)

``(the published file)`` says that the file's bytes are those of the published file (its sha256 is the catalogue's);
a file of the same content built elsewhere reads ``(a file of the same content)``.


The catalogue
-------------

The catalogue ships with the package (``idtrack/default_config/released_graphs.json``; in Python
:py:func:`idtrack.catalogue.catalogue`). Each entry (:py:class:`idtrack.catalogue.ReleasedGraph`) holds the organism,
the primary assembly, the first and the snapshot release, the graph format, the content digest, the file's name, size
and sha256, the IDTrack version and commit that built it, and the addresses it can be fetched from, tried in order.
The addresses are the assets of the GitHub release of IDTrack's repository that published the graph; a graph that
does not change between two versions keeps its address. The maintainers write the catalogue from the graph files
themselves (``tools/make_catalogue.py``), never by hand.

A version of IDTrack reads one graph format (:py:data:`idtrack.graph.record.GRAPH_FORMAT_VERSION`): it fetches by name only
the graphs of that format, and a graph file of another format is refused when it is loaded. A graph fetched with one
version therefore serves every version that lists its digest.


.. _graphs-sources:

The records of other databases
------------------------------

Beside Ensembl's record, a graph holds what the databases whose identifiers IDTrack reads state about their own
identifiers, each statement with its source and its date: the naming committees' records (HGNC's complete set and
withdrawn records for human; MGI's marker list with its withdrawn markers, and its pairs of markers with Ensembl genes,
for mouse; VGNC's set for chimpanzee, marmoset, mouse lemur, pig and the two macaques), NCBI Gene's table of genes, its
history of discontinued and replaced gene ids and its own pairs with Ensembl genes, and UniProtKB's secondary and
deleted accessions. RGD's and ZFIN's files are not read (:ref:`limitation-authority-files`). The statements are a table
of the graph, read with :py:meth:`idtrack.TheGraph.authority_links`:

.. code-block:: python

    api = idtrack.API.load("idtrack_cache/graph_homo_sapiens_assembly38_min48_max115.npz")
    api.graph.authority_links("INSL3")

.. code-block:: text

    (AuthorityLink(source='HGNC', relation='approved_symbol', node='HGNC:6086', date=19931102),
     AuthorityLink(source='NCBI Gene', relation='approved_symbol', node='3640', date=20261201))

Each statement is a relation of :py:data:`idtrack.results.AUTHORITY_RELATIONS`, in one direction: a symbol to the record
whose approved or previous symbol or alias it is; a committee's record to the record it was merged or split into, or to
nothing where it was withdrawn (a withdrawn record keeps its last symbol as its approved symbol); an NCBI gene id to the
id that replaced it, or to nothing where it was discontinued; a record or an NCBI gene id to the Ensembl gene its source
pairs it with (the gene's id without version, the base gene node); a secondary accession to its primary accession; a
deleted accession to nothing. A withdrawn MGI marker has no id: its symbol is a previous symbol of the markers it went
into. The date (``yyyymmdd``) is the one the source gives for the statement where it gives one (a committee's approved
symbol: the date of its last change of symbol, else the date the record was approved; its previous symbols: the date of
the last change; NCBI's history: the date the id was discontinued), else the date of the file. ``reverse=True`` reads
the statements that name a node. One string is one node, whoever names it: ``TP53`` is the node of Ensembl's links and
of HGNC's and NCBI's statements alike, each statement naming its source. A string that no Ensembl link carries becomes
a node that carries no link, which no reading of a string reads (:ref:`reading-not-read`), and no conversion reads
the table: the statements change no answer. The record of a graph's
build counts what the files state that the table leaves out: a pair with an Ensembl gene the graph does not hold
(``authority_pairs_without_gene``), a string that is an Ensembl id (``authority_strings_of_ensembl``), a statement made
twice (``authority_repeated_statements``, kept once with its earliest date), a withdrawn MGI marker that names no
current marker (``mgi_withdrawn_symbols_without_successor``), and the rows of a record of no gene that the cut files
leave out (``authority_rows_left_out_by_type``: MGI's markers of other types, NCBI's ids of the type
``biological-region``).

**The files.** Each source publishes current files that change daily, so a version of IDTrack pins one fetch of them.
The package ships a manifest (``idtrack/default_config/authority_sources.json``; :py:mod:`idtrack.build.authority`) that
lists, per organism and file, the source, the address and the date of the original, when it was retrieved, the
original's size and sha256, the source's licence and the address of its terms, how it was cut to the organism (NCBI's
files by taxon, and its table of genes to the rows of a gene, without the type ``biological-region``; MGI's list to the
markers whose type is a gene's; UniProtKB's lists, which hold every organism, and VGNC's withdrawn records, whose taxon
is empty, to the identifiers the organism's graph holds), the rows it left out by their type, and the cut file's name,
size and sha256. The cut files are attached to the GitHub release beside the graphs, with the file ``NOTICE``, which says
for each of them its source, licence, terms, original, date and the rows it keeps; wherever the cut files are copied,
their notice goes with them. ``idtrack build`` reads each cut file of its organism from the folder
``authority_sources`` of the repository, else fetches it there (from ``--authority-source``, a mirror folder or
address, else from the manifest's addresses), and reads it only when its sha256 is the manifest's: two builds of one
version read the same records, and a build of your own gives the released graph's digest.

.. code-block:: console

    $ idtrack build human 115 --authority-source /shared/idtrack_authority_sources

``--current-authorities`` (``current_authorities=True`` of :py:meth:`idtrack.API.build`) builds from the files as
their sources serve them today instead: it fetches the originals (about 1.5 GB, into
``authority_sources/current/<date>`` of the repository, once a day), cuts them in the build, and the graph's record
names those files. It is always a build, and of another graph: its content digest differs from the released graph's.

**In the record and in every output.** The graph's record lists each file it read
(:py:attr:`idtrack.graph.GraphRecord.sources`: the source, the original's address, date, retrieval time, size and
sha256, and the sha256 of the cut file read). The content digest covers the table and each original's sha256, so a
graph built from another file of a source is another graph, and ``idtrack build`` loads a graph file it finds in the
repository only when its record names the files this version pins. ``idtrack info`` lists the sources with their dates and their files, and
every output's provenance carries the line ``# sources`` (:ref:`cli-outputs`):

.. code-block:: text

    # sources Ensembl 48-115; HGNC 2026-11-19; NCBI Gene 2026-12-01; UniProtKB 2026-11-04

**Licences and citation.** The sources' terms allow their files to be redistributed; MGI and UniProtKB ask that they be
attributed. A work that uses these records cites the sources as they ask:

.. list-table::
    :header-rows: 1
    :widths: 14 22 64

    * - Source
      - Licence
      - Terms; how to cite
    * - HGNC
      - CC0 1.0
      - https://www.genenames.org/about/license/; attribution recommended: Seal RL, Braschi B, Gray K, McClay J, Tweedie
        S, Bruford EA. Genenames.org: the HGNC and PGNC resources in 2026. Nucleic Acids Research (Database issue).
    * - VGNC
      - CC0 1.0
      - https://vertebrate.genenames.org/about/license/; attribution recommended: Tweedie S, Braschi B, Gray K, Jones
        TEM, Seal RL, Yates B, Bruford EA. Genenames.org: the HGNC and VGNC resources in 2021. Nucleic Acids Research
        (Database issue).
    * - MGI
      - CC BY 4.0
      - https://www.informatics.jax.org/mgihome/other/copyright.shtml; Baldarelli RM, Smith CL, Ringwald M, Richardson
        JE, Bult CJ, Mouse Genome Informatics Group. Mouse Genome Informatics: an integrated knowledgebase system for the
        laboratory mouse. Genetics 227(1):iyae031 (2024).
    * - NCBI Gene
      - no restrictions stated by NCBI
      - https://www.ncbi.nlm.nih.gov/home/about/policies/ (NCBI places no restrictions on the use or distribution of its
        data; submitters of the original data may claim rights in it).
    * - UniProtKB
      - CC BY 4.0
      - https://www.uniprot.org/help/license; The UniProt Consortium. UniProt: the Universal Protein Knowledgebase in
        2025. Nucleic Acids Research 53:D609-D617 (2025).
