=========
Tutorials
=========

.. toctree::
   :maxdepth: 1
   :hidden:

   _notebooks/01_two_questions
   _notebooks/02_graphs
   _notebooks/03_conversions
   _notebooks/04_lists_dated_joined
   _notebooks/05_harmonization
   _notebooks/06_other_organisms
   _notebooks/07_externals_configuration

Jupyter notebooks that teach IDTrack by cases that run, in the order a reader needs them: the two questions a gene
label can be asked and what an answer carries; a graph fetched, built or opened; conversions of one identifier and of
a batch; a list dated and joined; a count matrix harmonized; another organism; and, for maintainers, the externals
configuration. Installing IDTrack is on :doc:`installation`, and the rules each notebook uses are on the pages it links
(:doc:`concepts`, :doc:`notes`, :doc:`reading`, :doc:`limitations`).

Every output shown was made by running the notebook from its first cell to its last, with this version of IDTrack, on
the graphs of the snapshot release each notebook pins (``tools/run_notebooks.py``; nothing is typed in). The data the
notebooks read are made by IDTrack itself from its graphs, except the orthology table of
:doc:`_notebooks/06_other_organisms`, which it fetches from Ensembl once and keeps, with its address, date and
checksum. Each page has a "Download notebook" link; run it with the graphs in your repository folder
(``IDTRACK_REPOSITORY``, default ``idtrack_cache``: :doc:`graphs`).

.. list-table::
    :header-rows: 1
    :class: idtrack-tutorials-table

    * - Part
      - What you will learn
      - Notebook
    * - 1
      - What a label denotes (asked without a release) and what became of what a release called so (with a release,
        a range or ``"infer"``); what an answer carries: its status, route and change, its notes, its rows of
        evidence, its path, ties and other readings
      - :doc:`_notebooks/01_two_questions`
    * - 2
      - A released graph fetched by name, a graph built from Ensembl's tables, graph files opened; what a graph and
        its file record; the self-checks of a graph
      - :doc:`_notebooks/02_graphs`
    * - 3
      - The arguments of a conversion, how a string is read, the candidates beside the best answer, a batch with its
        table, counts and provenance, the questions to ask the graph
      - :doc:`_notebooks/03_conversions`
    * - 4
      - Gene lists read from files, dated from their own identifiers and read at that range; two lists joined beside
        the exact joins; what became of every gene id of one release at another
      - :doc:`_notebooks/04_lists_dated_joined`
    * - 5
      - Datasets of two releases harmonized to one, each dated from its features, merged with nothing dropped
        silently; a dataset mapped onto a model's fixed vocabulary
      - :doc:`_notebooks/05_harmonization`
    * - 6
      - Mouse and pig converted with their own graphs; their genes brought to human orthologs, with the step that is
        IDTrack's and the step that is an orthology table's said apart
      - :doc:`_notebooks/06_other_organisms`
    * - 7
      - For maintainers: the externals configuration of an organism, a selection of one's own, a new Ensembl release,
        another organism
      - :doc:`_notebooks/07_externals_configuration`
