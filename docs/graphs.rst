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
never opens); ``not_readable``: the graph is of a format this version does not read; ``not_listed``: a graph file of
the repository that is no entry of the catalogue (one you built, or another graph under a released graph's name, which
is then also listed on a line of its own). ``--json`` gives the full digests and the paths.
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
