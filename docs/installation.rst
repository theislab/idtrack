.. highlight:: shell

============
Installation
============

IDTrack runs on Python 3.12 to 3.15, on Linux, macOS and Windows, and installs with pip.


Install with pip
----------------

In a fresh environment (a venv, or a conda environment):

.. code-block:: console

    $ python3.12 -m venv idtrack-env          # any Python 3.12 to 3.15
    $ source idtrack-env/bin/activate         # Windows: idtrack-env\Scripts\activate
    $ pip install idtrack

To harmonize ``.h5ad`` datasets (:doc:`harmonization`), add the ``harmonize`` extra, which brings anndata and scipy
(about 150 MB); to write the tables of a crosswalk or a join as Parquet files besides TSV, add the ``parquet`` extra
(pyarrow):

.. code-block:: console

    $ pip install "idtrack[harmonize]"
    $ pip install "idtrack[parquet]"

Conversions, graph building and the pure core of harmonization (:py:mod:`idtrack.harmonize`) do not need the extras;
without the first, using :py:class:`idtrack.harmonize.HarmonizeFeatures` raises an ImportError that names it, and
every table is written as TSV without the second.

The same release from GitHub, by its tag (without ``@v0.2.0`` pip installs the current ``main``, which may be ahead
of these pages):

.. code-block:: console

    $ pip install "git+https://github.com/theislab/idtrack.git@v0.2.0"
    $ pip install "idtrack[harmonize] @ git+https://github.com/theislab/idtrack.git@v0.2.0"

In a conda or mamba environment, install Python from conda-forge and IDTrack with pip (IDTrack is not on
conda-forge or bioconda):

.. code-block:: console

    $ mamba create -n idtrack-env -c conda-forge python=3.13
    $ conda activate idtrack-env
    $ pip install idtrack

For contributors, the development install (a clone, Poetry and nox, ``make install``), the tests and the release are
in `SETUP.md <https://github.com/theislab/idtrack/blob/main/SETUP.md>`_.

.. note::

    Versions before 0.1.0 (0.0.5 and earlier) have another API, and neither they nor this version read each other's
    graphs and table caches. A graph file is read only by a version that reads its graph format: this version reads
    format 7 and refuses the graphs of 0.1.x (format 6); fetch or build the graph again. :doc:`changes` says what a
    user of an earlier version must do.


.. _python-315:

Python 3.15 and HDF5
--------------------

IDTrack stores Ensembl's tables with h5py. Its wheels bundle HDF5 for Python 3.12 to 3.14 on Linux, macOS (Intel and
Apple Silicon) and Windows, so nothing else is needed there. h5py publishes no wheels for Python 3.15 yet (h5py
3.16.0, November 2026), so on 3.15 pip compiles h5py from source, which needs a C compiler and the HDF5 library with
its headers, installed before IDTrack:

.. code-block:: console

    # Debian or Ubuntu
    $ sudo apt-get install build-essential libhdf5-dev

    # Fedora, RHEL
    $ sudo dnf install gcc hdf5-devel

    # macOS
    $ brew install hdf5

    # or, in a conda environment
    $ conda install -c conda-forge hdf5

If pip does not find HDF5, set ``HDF5_DIR`` to the folder that holds its ``include/`` and ``lib/``. The install then
takes about 6 minutes (compiling h5py) instead of about 2.5 (measured for the plain install on a Linux server). The
same applies wherever pip finds no h5py wheel for a Python and machine.


Checking the install
--------------------

.. code-block:: python

    import idtrack
    import idtrack.organisms

    print(f"idtrack version: {idtrack.__version__}")
    print("Organisms:", ", ".join(idtrack.organisms.supported_organisms()))       # offline

    organism, release = idtrack.API.ensembl_organism("human")                     # asks Ensembl REST
    print(f"Resolved organism: {organism}")
    print(f"Latest Ensembl release: {release}")

It prints the installed version, the twelve supported organisms by their Ensembl names, ``homo_sapiens`` for
``"human"``, and the latest release Ensembl serves on the day you run it. ``idtrack.__version__`` reads the installed
package's metadata (``unknown`` when the code runs from a source folder that is not installed); ``idtrack --version``
prints the same.


.. _getting-a-graph:

Getting a graph
---------------

IDTrack answers from a graph of an organism's identifier history. Fetch the released one, checked by its content
digest, into the repository (``idtrack_cache`` in the working folder, unless ``-r`` or ``IDTRACK_REPOSITORY`` names
another):

.. code-block:: console

    $ idtrack fetch human
    $ idtrack graphs

or build one from Ensembl's tables (``idtrack build human 116``; hours for human, :doc:`performance`). Every command
and function then takes the graph by its name (``human``, ``human@116``, its digest or its file): :doc:`graphs`.

.. toctree::
   :maxdepth: 1

   graphs


.. _ensembl-access:

Network access: MySQL or HTTPS
------------------------------

Building a graph reads Ensembl's core databases in one of two ways: from the public MySQL service
(``ensembldb.ensembl.org``, ports 3306, 5306 and 3337) or from the MySQL dumps on ``https://ftp.ensembl.org/pub/``.
Many institutional networks and HPC clusters block the MySQL ports; HTTPS is enough. The tables are the same either
way: the dump reader decodes MySQL's escaping and takes the column types from the dumps' table definitions, so each
row holds what the MySQL server returns. The HTTPS path downloads whole compressed tables, so it is slower per table
(seconds to a minute per large table), but it needs no open port.

.. list-table::
    :header-rows: 1
    :widths: 15 85

    * - Mode
      - Behaviour
    * - ``auto`` (default)
      - Each MySQL port is probed once per Python process, with a short timeout. Releases on a port that answers are
        read over MySQL; everything else is read from the HTTPS dumps. A port whose connection fails is not tried
        again for ten minutes (then after twice as long, up to a day), with a warning; this costs only speed. A query
        or data error of the MySQL server is raised, not answered over HTTPS.
    * - ``https``
      - MySQL is never contacted; every table is read from the HTTPS dumps.

The mode is set with the environment variable ``IDTRACK_ENSEMBL_ACCESS`` or, from Python, with
:py:func:`idtrack.settings.configure_ensembl` (``access=``, which wins when set):

.. code-block:: console

    $ export IDTRACK_ENSEMBL_ACCESS=https

.. code-block:: python

    import idtrack.settings

    idtrack.settings.configure_ensembl(access="https")

**Timeouts and retries.** Every request to Ensembl REST (organism names and the latest release) waits
``connection_timeout`` seconds to connect (default 15) and ``reading_timeout`` seconds for the answer (default 60; it
also applies to the HTTPS dumps), and is tried ``rest_attempts`` times (default 3) when it times out, the connection
fails, or Ensembl answers 429 or 5xx (the fields of :py:class:`idtrack.settings.EnsemblSettings`). When every attempt
fails, :py:class:`idtrack.errors.EnsemblRestError` (an :py:class:`idtrack.errors.EnsemblAccessError`, also a
:py:class:`ConnectionError`) names the URL, the timeouts and what to change; a download of the dumps that keeps
failing raises :py:class:`idtrack.errors.EnsemblDownloadError`, and a release that cannot be listed is an error, never
read as "Ensembl has no such release". On a slow network, raise the timeouts before the first call:

.. code-block:: python

    idtrack.settings.configure_ensembl(reading_timeout=120, rest_attempts=5)

**What needs the network.** Only fetching a released graph (``idtrack fetch``, :py:meth:`idtrack.API.fetch`; from a
mirror folder, not even that), a build, and asking for the latest release (:py:meth:`idtrack.API.ensembl_organism`). A
build downloads the tables its repository lacks and lists the folder of Ensembl's assembly mappings of each release
it has not listed yet (both are kept in the repository); in every process it also reads over the network the schema of
each release before 65 of an organism that has such releases, which it does not keep, so a build of such an organism
needs the network even where its repository holds every table. The names of a supported organism (``"homo_sapiens"``, ``"Homo sapiens"``,
``"human"``, ``"GRCh38"``) resolve without it, and a graph on disk loads and converts without it, by its file or its name, as does a
harmonization whose graph is on disk. The local repository may be read-only: it then serves the tables and graphs it
holds, and a table that would have to be computed raises :py:class:`PermissionError` naming the folder.


.. _environment-variables:

Environment variables
---------------------

IDTrack reads two environment variables: ``IDTRACK_ENSEMBL_ACCESS`` (``auto`` or ``https``, above) and
``IDTRACK_REPOSITORY``, the folder of graph files where a command has no ``-r`` and :py:meth:`idtrack.API.fetch` or
:py:meth:`idtrack.API.open` no ``repository`` (default ``idtrack_cache``; :doc:`graphs`). The HTTP library it uses,
requests, honours ``HTTPS_PROXY`` (and ``REQUESTS_CA_BUNDLE`` for a certificate bundle) for the downloads. The
tutorials (:doc:`tutorials`) read ``IDTRACK_REPOSITORY`` as the package does, and ``IDTRACK_GRAPH_MIRROR``, a
folder of released graph files from which their fetch cells fetch (``idtrack fetch --from``); ``tools/run_notebooks.py``
sets it where it runs them.


Troubleshooting
---------------

**h5py fails to install or import.** On Python 3.15, or where pip finds no h5py wheel, install HDF5 first
(:ref:`python-315`). An h5py that imports but fails with an HDF5 version error was built against another HDF5 than
the one it finds: install h5py from conda-forge into a fresh environment, then IDTrack with pip:

.. code-block:: console

    $ mamba create -n idtrack-env -c conda-forge python=3.13 h5py
    $ conda activate idtrack-env
    $ pip install idtrack

**SSL certificate errors while downloading Ensembl's tables or asking Ensembl REST.** Update the certificates
(``pip install --upgrade certifi``; on macOS with the python.org installer, run its ``Install Certificates.command``),
or point ``REQUESTS_CA_BUNDLE`` at your institution's bundle.

**Permission errors during installation.** Install into a virtual environment (above) rather than the system Python.

**A fetch cannot reach GitHub** (a cluster without internet access): copy the graph files to a folder the cluster
sees, and fetch from it with ``--from <folder>``; the content digest decides as for a download (:doc:`graphs`).

**A build cannot reach Ensembl.** Set ``IDTRACK_ENSEMBL_ACCESS=https`` where the MySQL ports are blocked; behind a
proxy, set ``HTTPS_PROXY``.

If something is not covered here, see the `GitHub issues <https://github.com/theislab/idtrack/issues>`_ or open one
with your operating system, Python and IDTrack versions, the complete error message and the steps that reproduce it
(:doc:`contributing`). The :doc:`tutorials` start from a fetched graph.

Next: :doc:`usage`.
