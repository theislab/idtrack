==========
Quickstart
==========

From a list of gene identifiers to their genes at one Ensembl release, in a few minutes. Install IDTrack first
(``pip install idtrack``; :doc:`installation`). What an answer means is on :doc:`concepts`; when it can be wrong, on
:doc:`limitations`. The outputs on this page are written by running its code on the graphs of Ensembl 116.


1. Get a graph
--------------

IDTrack answers from a **graph** of one organism's identifier history, built from Ensembl's tables
(:ref:`concept-graph`). Each version of IDTrack lists the graphs released with it; ``idtrack fetch`` downloads one into
the **repository**, a folder of graph files (``idtrack_cache`` in the working folder unless ``-r`` or the environment
variable ``IDTRACK_REPOSITORY`` names another), and accepts it only when the content digest it computes is the one
listed (:doc:`graphs`):

.. literalinclude:: examples/usage/01_fetch.out
    :language: console

Afterwards the graph opens by its name (``human``, ``human@116``, the start of its digest, or its file), without
network:

.. literalinclude:: examples/usage/02_open.py
    :language: python

.. literalinclude:: examples/usage/02_open.out
    :language: text

``API.fetch("human")`` does both in Python. ``116`` is the graph's **snapshot release**, the last Ensembl release it
holds: the same graph gives the same answers in every run, and a graph of release 116 converts to and from every
release from the organism's first one (human 48) to 116. Ensembl published release 48 in December 2007 and 116 in
June 2026: ``api.release_dates()`` dates every release of the graph (:doc:`releases`). An organism or a release
that no version lists is built from Ensembl's tables (``API.build`` or ``idtrack build``; :doc:`installation`): hours
for human, minutes for the smallest graphs (:doc:`performance`).


2. Convert an identifier
------------------------

.. literalinclude:: examples/usage/03_convert.py
    :language: python

.. literalinclude:: examples/usage/03_convert.out
    :language: text

The target is the Ensembl gene id with its version at the target release; ``result.route`` says what the answer rests
on and ``result.change`` what became of the identifier (:doc:`notes`). ``result.targets()`` is the best answer; it
holds several targets when the evidence names several genes (``status == "tie"``: IDTrack returns a tie rather than a
guess; :ref:`concept-ties` says when). A result without a target says why:

.. literalinclude:: examples/usage/04_no_target.py
    :language: python

.. literalinclude:: examples/usage/04_no_target.out
    :language: text

``not_found`` (the string is no identifier of the graph), ``unknown_version`` (a version that does not exist;
``result.known_versions`` lists those that do), ``unresolved`` (in the graph, but no gene descends from it at the
target release: a retired id), ``no_target`` (the gene has no id in the database asked for) and ``tie``: every status
and note, with what to do, is in :ref:`concept-statuses`; ``result.notes`` hold the sentences (a tie has one note per
gene, saying what put it there).


3. Two questions: another release, another database
-----------------------------------------------------

A call without a release asks *what does this label denote?*: the string is read where the graph holds it (at the
target release where it is an identifier there), and its other meanings at other releases are listed in
``result.other_readings``, never taken as the answer. A call with ``from_release`` asks *what became of what that
release called so?*: the identifier is read as that release wrote it and followed through Ensembl's history of
retired, merged and split ids to the target (:ref:`the two questions <reading-two-questions>`). Give the release your
table was made with when its identifiers are that release's gene models (a count matrix made with one annotation).
``to_release`` converts to any release of the graph, ``to_database`` to another database:

.. literalinclude:: examples/usage/05_release_database.py
    :language: python

.. literalinclude:: examples/usage/05_release_database.out
    :language: text

``api.final_databases()`` lists the databases you can convert to; :ref:`database-names` says which name to pass.


4. A batch
----------

.. literalinclude:: examples/usage/06_batch.py
    :language: python

.. literalinclude:: examples/usage/06_batch.out
    :language: text

The arguments are checked once, before any conversion, and each distinct identifier is converted once. An error of
one item (an empty string, a missing value such as ``nan``, a search past its budget) does not stop the batch: that
item has ``status == "error"`` and the error in ``result.error``, whose ``type`` tells a search stopped at its budget
(``SearchBudgetExceededError``) from an item refused (``input_error``) and from a fault of the package (any other
type). An item that repeats another item of the batch with
a suffix of a single-cell tool (``SRF.1`` beside ``SRF``) is that item's copy (:ref:`reading-rules`). The batch is a
:py:class:`idtrack.results.ConversionTable`: a sequence of results with the provenance of the call
(``results.provenance``: the version of IDTrack, the graph's content digest and the options); ``summary()`` counts its
results by status, route, change and note, and ``to_tsv``, ``to_json``, ``to_xlsx`` and ``to_frame`` write it with
its provenance (:ref:`cli-outputs`). Gene lists in files (a 10x feature file, an AnnData file, a table) are read by
:py:func:`idtrack.read_gene_list` (:doc:`dating`).


5. Another organism
-------------------

One :py:class:`idtrack.API` holds one graph; use one object per organism:

.. literalinclude:: examples/usage/07_mouse.py
    :language: python

.. literalinclude:: examples/usage/07_mouse.out
    :language: text

Human, mouse, rat, zebrafish, pig, rhesus and cynomolgus macaque, common marmoset, chimpanzee, gorilla, rabbit and
grey mouse lemur are supported (:doc:`organisms`).


6. Why this answer
------------------

Every answer says what decided it (``result.decided_by``), what Ensembl's gene record alone gives
(``result.record_answer``) and its class (:ref:`concept-ranking`). ``explain=True`` adds the path behind the answer:
how the string was read and each step of Ensembl's history (:ref:`concept-explained-path`):

.. literalinclude:: examples/usage/08_explain.py
    :language: python

.. literalinclude:: examples/usage/08_explain.out
    :language: text

Which genes a name names, in which database, at which release, is :py:meth:`idtrack.API.genes_named`;
:py:meth:`idtrack.API.names_of` gives the names of a gene:

.. literalinclude:: examples/usage/09_names.py
    :language: python

.. literalinclude:: examples/usage/09_names.out
    :language: text

``TP53`` names ENSG00000141510 in HGNC, NCBI and UniProt, and NCBI recorded it as a synonym of another gene,
ENSG00000067369 (TP53BP1), at releases 84 to 87; ``fold_case=True`` ignores letter case.


7. Without Python
-----------------

.. literalinclude:: examples/usage/10_command_line.out
    :language: console

The table starts with its provenance (the version of IDTrack, the graph and its content digest, the command, the
options, the time); :doc:`cli` describes every command, option and column.


Where next
----------

.. list-table::
    :widths: 32 68

    * - :doc:`concepts`
      - What an answer means: history, content, places, ties, statuses and notes.
    * - :doc:`reading`
      - Why a string was read as it was: the two questions, cleaning, matching, versions.
    * - :doc:`limitations`
      - When an answer can be wrong or missing, and how often.
    * - :doc:`harmonization`
      - Converting and merging ``.h5ad`` datasets.
    * - :doc:`tutorials`
      - The tutorials, from the two questions to the externals configuration.
