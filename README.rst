IDTrack
=======

|PyPI| |Python Version| |License| |Downloads| |Docs| |Tests| |Build| |Dependencies| |Codecov|

.. |PyPI| image:: https://img.shields.io/pypi/v/idtrack.svg
   :target: https://pypi.org/project/idtrack/
   :alt: The version on PyPI
.. |Python Version| image:: https://img.shields.io/pypi/pyversions/idtrack.svg
   :target: https://pypi.org/project/idtrack/
   :alt: Supported Python versions
.. |License| image:: https://img.shields.io/pypi/l/idtrack.svg
   :target: https://github.com/theislab/idtrack/blob/main/LICENSE
   :alt: License: BSD 3-Clause
.. |Downloads| image:: https://static.pepy.tech/badge/idtrack
   :target: https://pepy.tech/project/idtrack
   :alt: Downloads from PyPI
.. |Docs| image:: https://img.shields.io/readthedocs/idtrack/stable.svg?label=docs
   :target: https://idtrack.readthedocs.io/en/stable/
   :alt: The documentation at https://idtrack.readthedocs.io/
.. |Tests| image:: https://github.com/theislab/idtrack/actions/workflows/run_tests.yml/badge.svg?branch=main
   :target: https://github.com/theislab/idtrack/actions/workflows/run_tests.yml
   :alt: The tests on main
.. |Build| image:: https://github.com/theislab/idtrack/actions/workflows/build_package.yml/badge.svg?branch=main
   :target: https://github.com/theislab/idtrack/actions/workflows/build_package.yml
   :alt: The package build on main
.. |Dependencies| image:: https://github.com/theislab/idtrack/actions/workflows/dependency_compatibility.yml/badge.svg?branch=main
   :target: https://github.com/theislab/idtrack/actions/workflows/dependency_compatibility.yml
   :alt: The tests with the oldest and the newest supported dependencies
.. |Codecov| image:: https://codecov.io/gh/theislab/idtrack/branch/main/graph/badge.svg
   :target: https://codecov.io/gh/theislab/idtrack
   :alt: Test coverage

.. image:: https://raw.githubusercontent.com/theislab/idtrack/main/docs/_logo/logo.png
    :width: 350
    :alt: IDTrack logo

Cross-Temporal and Cross-Database Biological Identifier Mapping
--------------------------------------------------------------------

.. The documentation's first page (docs/index.rst) includes this file from here on.

**IDTrack** is a complete tool for matching gene identifiers: history travel, and better matching overall, both from
one connected graph of an organism's releases. It converts Ensembl gene, transcript and translation ids, symbols, and
the ids of external databases such as HGNC, NCBI Gene, RefSeq and UniProt to the genes of one chosen Ensembl release,
or to their ids in a chosen database. An answer is what Ensembl's records support, and it comes with the path that led
to it.

It answers two questions. Asked without a release, *what does this label denote?*: the string is read where the graph
holds it, and its other meanings over the releases are listed beside the answer. Asked with a release (or a range of
releases, or ``"infer"`` to date a list from its own identifiers), *what became of what that release called so?*: the
identifier is read as that release wrote it and followed through Ensembl's history to the target release. Where the
evidence names several genes, the answer is a tie of them, never a guess.

It supports human, mouse, rat, zebrafish, pig, rhesus macaque, cynomolgus macaque, common marmoset, chimpanzee,
gorilla, rabbit and grey mouse lemur, on Python 3.12 to 3.15.

.. code-block:: console

    $ pip install idtrack
    $ idtrack fetch human
    $ idtrack convert human TP53 ENSG00000141510 --to-database "HGNC Symbol"

``idtrack fetch`` downloads the released graph of an organism once into a local folder (``idtrack_cache``) and checks
it by its content digest; every conversion after it runs without network. In Python:

.. example: readme/01_python

.. code-block:: python

    from idtrack import API

    api = API.fetch("human")  # downloaded once into the repository (./idtrack_cache), then loaded from there
    print(api.convert("TP53").targets())
    print(api.convert("ENSG00000141510", from_release=100, to_database="HGNC Symbol").targets())

.. code-block:: text

    ('ENSG00000141510.20',)
    ('TP53',)

What it does
------------

* **Across releases**: an identifier of any release from the organism's first one in IDTrack to the graph's snapshot
  release converts to any other, through Ensembl's id history (new versions, replacements, splits, merges), and where
  that history ends, through the gene's transcripts, its place on the genome and the identifiers two genes carried.
* **Across assemblies**: identifiers of earlier genome builds (human NCBI36 and GRCh37, mouse NCBIM37 and GRCm38, ...)
  convert to the build Ensembl maintains at the target release.
* **Across databases**: symbols and ids of external databases convert to Ensembl genes and back, read as each
  database wrote them at each release.
* **Evidence with every answer**: a status, what the answer rests on (its route), what became of the identifier (its
  change), notes in sentences, rows of evidence a program can check against the graph, and with ``explain=True`` the
  path as data.
* **Lists and datasets**: batches, gene lists read from the files people have (10x feature files, AnnData, tables),
  the dating of a list, the join of two lists with a report of what exact matching loses, the table of what became of
  every gene id of a release, a dataset mapped onto a model's vocabulary, and the harmonization of ``.h5ad`` datasets
  onto one release (``pip install "idtrack[harmonize]"``).
* **Reproducible**: a graph is fixed by its organism, snapshot release and selection of databases and is named by its
  content digest; every output records the version of IDTrack, the graph's digest and the options that made it.

Documentation
-------------

https://idtrack.readthedocs.io/: the `Quickstart <https://idtrack.readthedocs.io/en/stable/usage.html>`_, `how IDTrack
answers <https://idtrack.readthedocs.io/en/stable/concepts.html>`_, its `limitations
<https://idtrack.readthedocs.io/en/stable/limitations.html>`_, the `comparison with other tools
<https://idtrack.readthedocs.io/en/stable/comparison.html>`_, the `command line
<https://idtrack.readthedocs.io/en/stable/cli.html>`_, the tutorials and the reference. Setting up, building and
checking graphs, testing and releasing: `SETUP.md`_.

.. _SETUP.md: https://github.com/theislab/idtrack/blob/main/SETUP.md

Related repositories
--------------------

IDTrack, its web app and its benchmarks carry one version number, and each release tags all three ``v<version>``.

* `idtrack-web <https://github.com/theislab/idtrack-web>`_: the web app (an HTTP api and a frontend) that converts
  identifiers with IDTrack from a browser, without installing the package or building graphs.
* `idtrack-reproducibility <https://github.com/theislab/idtrack-reproducibility>`_: the benchmarks that measure
  IDTrack's answers against Ensembl's own files and the naming authorities, their results, the known limitations
  with their measured sizes, and the comparison with other tools on the same lines.

Help and license
----------------

Questions and problems: the `issue tracker <https://github.com/theislab/idtrack/issues>`_; how to contribute:
`Contributing <https://idtrack.readthedocs.io/en/stable/contributing.html>`_. IDTrack is distributed under the BSD
3-Clause license (`LICENSE <https://github.com/theislab/idtrack/blob/main/LICENSE>`_).
