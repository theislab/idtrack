.. _releases:

==================================
Ensembl's releases and their dates
==================================

Every graph of IDTrack counts in Ensembl's releases: a release is read at ``from_release``, converted to
``to_release``, and a graph ends at its snapshot release. A reader knows a year: "a table made in 2012" rather than
"release 67". IDTrack gives each release the month Ensembl published it, as Ensembl states it, from a small table
that ships with the package: no network, no graph, the same answer for every organism.


What a release is
-----------------

Ensembl publishes its genomes, gene sets and cross references in numbered releases, a few a year. Each release has
its own databases and had its own archive site (``may2012.archive.ensembl.org`` for release 67; Ensembl keeps the sites
of some releases online, below), and Ensembl's history of identifiers says, release by release, which id became
which. IDTrack reads releases from 48 on (:doc:`organisms`); the
table below dates every release Ensembl lists, from 3 on.


From Python
-----------

:py:func:`idtrack.releases.release_date` gives the date of one release as a :py:class:`idtrack.ReleaseDate`:

.. code-block:: python

    from idtrack import releases

    date = releases.release_date(67)
    print(date.text, date.iso, date.sources)
    print([d.release for d in releases.releases_in(2012)])
    print(releases.release_date(2))

.. code-block:: text

    May 2012 2012-05 ('ens_release', 'archive_list')
    [66, 67, 68, 69]
    None

``text`` is the month and the year in words, ``iso`` the month as ISO 8601 writes it; ``sources`` names the
statements of Ensembl that give this month (:py:data:`idtrack.releases.RELEASE_DATE_SOURCES`, below).
:py:func:`~idtrack.releases.releases_in` gives the releases of a calendar year, ascending, and ``()`` for a year
without one; :py:func:`~idtrack.releases.release_dates` every release of the table. A release or a year that is not an
integer (``True``, ``67.0``, ``"67"``) raises :py:class:`idtrack.errors.ArgumentTypeError`.

With a graph, :py:meth:`idtrack.API.release_dates` dates the releases the graph covers, in the order of
:py:meth:`idtrack.API.releases`:

.. code-block:: python

    from idtrack import API

    api = API.load(API.graph_path("homo_sapiens", 115, "./idtrack_cache"))
    dates = api.release_dates()
    first, last = api.releases()[0], api.releases()[-1]
    print(first, dates[first].text, "to", last, dates[last].text)

.. code-block:: text

    48 December 2007 to 115 September 2025

Which release a list of 2012 was made with is not Ensembl's statement, and IDTrack does not guess it from a date:
``releases_in(2012)`` gives the four releases published that year, :py:func:`~idtrack.releases.in_use` the releases a
list written then can be at (below), and :py:meth:`idtrack.API.date_list` says at which releases the identifiers
themselves are found, and which releases the list cannot tell apart (:doc:`dating`).


.. _releases-in-use:

The releases in use at a time
-----------------------------

A list is written with a reference some years old. :py:func:`idtrack.releases.in_use` gives the releases a list
written in a year or a month can be at: those Ensembl published on or before the end of the period and not more than
:py:data:`idtrack.releases.RELEASE_LAG_YEARS` (4) years before its start, as a :py:class:`idtrack.releases.ReleaseRange`
that ``from_release`` and :py:meth:`idtrack.API.date_list` (``written=``) take:

.. code-block:: python

    print(releases.in_use(2014), releases.in_use("2014-06"), releases.RELEASE_LAG_YEARS)

.. code-block:: text

    57-78 59-75 4

The lag of four years is the package's stated default, to be replaced by the releases in use per year that the survey
of public deposits measures (:ref:`dating-constants`).


.. _releases-archive-sites:

Archive sites
-------------

:py:func:`idtrack.releases.archive_site` gives the address of the archive site Ensembl keeps for a release, and
``None`` for a release whose site is retired:

.. code-block:: python

    print(releases.archive_site(80), releases.archive_site(67), releases.archive_site(115))

.. code-block:: text

    https://may2015.archive.ensembl.org None https://sep2025.archive.ensembl.org

A release has a site where the table of Ensembl's archive pages links one (16 releases: 54, 75, 77, 80 and 105 to
116); the address is written in lower case with ``https``.


From the command line
---------------------

``idtrack releases`` prints the table; with a graph file, the graph's releases and the assembly that serves each
(:doc:`cli`):

.. code-block:: console

    $ idtrack releases idtrack_cache/graph_macaca_fascicularis_assembly6_min91_max115.npz

.. code-block:: text

    release	published	assembly
    91	December 2017	5
    92	April 2018	5
    ...
    102	November 2020	5
    103	February 2021	6
    ...
    115	September 2025	6

``idtrack info`` names the dates of the graph's first and last release:
``releases: 91 (December 2017) to 115 (September 2025), snapshot 115``.


What a date is
--------------

**The month Ensembl published the release**, as Ensembl names it with the release's archive site
(``oct2024.archive.ensembl.org`` for release 113, published in October 2024).

**A month and a year, never a day.** Ensembl states no day in either source, so IDTrack states none: a date is not a
:py:class:`datetime.date`, and no day is made up.

**Not the date a dataset was made, nor when Ensembl froze its data.** A table made with release 67 may have been made
years later. Ensembl's metadata database dates each release's hand-over of data, weeks before it is published (release
115: 12 August 2025 there, September 2025 on Ensembl's site); the files of Ensembl's FTP site carry the dates they
were copied. Neither is a release's date, and IDTrack reads neither.

**None where Ensembl states none.** A release the table does not hold gives ``None``, never an estimate: Ensembl's
first two releases, 1.1 and 1.2, have no integer number, and no number above the table's last release has a date.
Every release from 48 on, every release a graph of IDTrack can hold, is dated.


Where the dates come from
-------------------------

Two statements of Ensembl, each read for its months:

.. list-table::
    :header-rows: 1
    :widths: 18 52 30

    * - Code
      - Source
      - States
    * - ``ens_release``
      - The table ``ens_release`` of Ensembl's archive database, read from its MySQL dump
        (``https://ftp.ensembl.org/pub/release-116/mysql/ensembl_archive_116/ens_release.txt.gz``): Ensembl's list
        of its releases, each with the month it was published, the name of its archive site and whether the site is
        online.
      - Releases 3 to 116.
    * - ``archive_list``
      - The table of assemblies of Ensembl's archive pages (``https://www.ensembl.org/info/website/archives/assembly.html``,
        which answers from the archive of release 116): each release over its month, linked to its archive site
        where the site exists.
      - Releases 54 to 116.

**The rule:** a release one source states is taken from it; where both state a release and differ, the archive
list is taken, and the difference is recorded. The same holds for a release's archive site: the archive list links
the sites that exist, and where the dump's flag of a site online says otherwise, the archive list is taken and the
difference recorded. A dump's newest rows are written before the release is published and
can state the month that was planned: the dump of release 105 states October 2021 for 105, that of 112 November 2023
for 111, that of 113 September 2024 for 113, while Ensembl published them in December 2021, January 2024 and October
2024 (the archive list, the later dumps and the archive sites say so). The table is made from the newest dump, of
116, and it agrees with the archive list on the months of all 63 releases both state; on the sites they differ at 103
and 104, which the dump marks online and the archive list does not link.

:py:func:`idtrack.releases.provenance` says where the shipped table comes from:

.. code-block:: python

    origin = releases.provenance()
    print(origin["retrieved"], origin["sources"]["ens_release"]["release"], [d["release"] for d in origin["disagreements"]])
    print(origin["disagreements"][0])

.. code-block:: text

    2026-11-28 116 [103, 104]
    {'release': 103, 'about': 'archive', 'ens_release': 'https://feb2021.archive.ensembl.org', 'archive_list': None, 'taken': 'archive_list'}

Each disagreement says what it is ``about`` (``month`` or ``archive``), what each source states, and the source taken.

``sources`` also holds each source's address and the sha256 of the file as Ensembl served it; the two files are kept
with the package's tests, so the table can be made again without the network (``tools/make_release_dates.py``,
described in ``tools/README.md``).


Which releases
--------------

The releases of Ensembl (``ensembl.org``), whose numbers every graph of IDTrack uses. Human's GRCh37 databases after
release 75 carry the number of the release they were published with (``homo_sapiens_core_87_37``), and are dated by
it. Ensembl Genomes (plants, fungi,
protists, metazoa, bacteria) numbers its releases apart (its release 63 came with Ensembl's 116); IDTrack reads none
of it, and these dates are not its.

The numbered series ends at 116. Ensembl's new site says that the versions released before July 2026 were numbered and
calls 116, of June 2026, the latest legacy Ensembl version.


Every release and its date
--------------------------

.. csv-table::
    :file: release_dates.csv
    :header-rows: 1
    :widths: 20 80
