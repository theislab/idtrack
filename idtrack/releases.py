"""The months in which Ensembl published its releases, as Ensembl states them.

A release of Ensembl (``67``) is what every graph of IDTrack counts in; a reader knows the year (``2012``). This module
gives each release the month and the year Ensembl published it, from a small table that ships with the package
(``idtrack/default_config/ensembl_release_dates.json``, written by ``tools/make_release_dates.py``): no network, no
graph, the same answer for every organism.

- :py:func:`release_date`: the date of one release (:py:class:`idtrack.results.ReleaseDate`), ``None`` where the table
  states none.
- :py:func:`release_dates`: every release the table states.
- :py:func:`releases_in`: the releases published in a calendar year.
- :py:func:`archive_site`: the address of a release's archive site, where Ensembl keeps one.
- :py:func:`in_use`: the releases a list written in a year or a month can be at (:py:data:`RELEASE_LAG_YEARS`).
- :py:func:`provenance`: where the table comes from: the day it was retrieved, the two sources with their addresses
  and sha256, and where they disagree.
- :py:class:`ReleaseRange`: an inclusive range of releases (``74-75``), what a release is read at wherever a list
  cannot tell its releases apart.

A date is a month and a year: Ensembl states no day. It is taken from two statements of Ensembl
(:py:data:`RELEASE_DATE_SOURCES`); where both state a release and differ, the table of Ensembl's archive pages is taken,
and the difference is recorded (:py:func:`provenance`). An archive site is the one the table of Ensembl's archive pages
links for the release (the sites that exist); where the archive database's own flag of a site online says otherwise,
the difference is recorded the same way. The releases are those of Ensembl (``ensembl.org``), whose
numbers every graph uses; Ensembl Genomes numbers its releases apart.

The table is read once, on the first call, and checked as it is read: a file that is not what the tool writes raises
:py:class:`idtrack.errors.IntegrityError`.
"""

from __future__ import annotations

import copy
import functools
import importlib.resources
import json
import numbers
import operator
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from idtrack import _arguments
from idtrack.errors import ArgumentTypeError, IntegrityError, InvalidArgumentError
from idtrack.results import ReleaseDate, _Result

#: The statements of Ensembl a release date is taken from (:py:attr:`idtrack.results.ReleaseDate.sources`): code to
#: meaning.
RELEASE_DATE_SOURCES: dict[str, str] = {
    "ens_release": (
        "The table ens_release of Ensembl's archive database (ensembl_archive_<release>, read from its MySQL dump): "
        "Ensembl's list of its releases, each with the month it was published and the name of its archive site."
    ),
    "archive_list": (
        "The table of assemblies of Ensembl's archive pages (info/website/archives/assembly.html): the month of each "
        "release it lists, linked to the release's archive site."
    ),
}

#: How many years before a period of writing a list can be at a release (:py:func:`in_use`): a list is written with a
#: reference some years old (the vendors' packaged references lag the current release). A stated default of the
#: package, not a measured lag.
RELEASE_LAG_YEARS = 4

_FILE = ("default_config", "ensembl_release_dates.json")
_KEYS = ("retrieved", "sources", "disagreements", "releases")
_ROW = ("release", "year", "month", "sources", "archive")
# An archive site as the table writes it: `https://<mon><yyyy>.archive.ensembl.org`.
_ARCHIVE = re.compile(r"^https://[a-z]{3}[0-9]{4}\.archive\.ensembl\.org$")


def _fail(problem: str) -> IntegrityError:
    return IntegrityError(f"The table of Ensembl's release dates shipped with IDTrack ({'/'.join(_FILE)}) {problem}.")


def _check(content: Any) -> tuple[dict[int, ReleaseDate], dict[int, str]]:
    """Return the releases of the file's content and their archive sites, checked; raise for anything else."""
    if not isinstance(content, dict) or tuple(content) != _KEYS:
        raise _fail(f"does not hold the keys {list(_KEYS)}")
    if not isinstance(content["sources"], dict) or set(content["sources"]) != set(RELEASE_DATE_SOURCES):
        raise _fail(f"does not describe the sources {sorted(RELEASE_DATE_SOURCES)}")
    if not isinstance(content["disagreements"], list) or not isinstance(content["releases"], list):
        raise _fail("holds no list of disagreements or of releases")
    dates: dict[int, ReleaseDate] = {}
    archives: dict[int, str] = {}
    for row in content["releases"]:
        if not isinstance(row, dict) or tuple(row) != _ROW:
            raise _fail(f"holds a row that is not {{release, year, month, sources, archive}}: {row!r}")
        archive = row["archive"]
        if archive is not None and (not isinstance(archive, str) or not _ARCHIVE.match(archive)):
            raise _fail(f"holds a row whose archive site is not an address of Ensembl's archives: {row!r}")
        numbers = (row["release"], row["year"], row["month"])
        if not all(type(n) is int for n in numbers) or not 1 <= row["month"] <= 12:
            raise _fail(f"holds a row whose release, year or month is not a number of its kind: {row!r}")
        sources = row["sources"]
        if not isinstance(sources, list) or not sources or not set(sources) <= set(RELEASE_DATE_SOURCES):
            raise _fail(f"holds a row without sources of {sorted(RELEASE_DATE_SOURCES)}: {row!r}")
        date = ReleaseDate(row["release"], row["year"], row["month"], tuple(sources))
        if dates:
            last = dates[next(reversed(dates))]
            if date.release <= last.release or (date.year, date.month) < (last.year, last.month):
                raise _fail(f"is not in the order of the releases and their months at release {date.release}")
        dates[date.release] = date
        if archive is not None:
            archives[date.release] = archive
    return dates, archives


@functools.cache
def _table() -> tuple[dict[int, ReleaseDate], dict[str, Any], dict[int, str]]:
    """Read the shipped file once: the dates by release, its provenance, and the archive sites by release."""
    resource = importlib.resources.files("idtrack").joinpath(*_FILE)
    try:
        content = json.loads(resource.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _fail(f"cannot be read: {error}") from error
    dates, archives = _check(content)
    return dates, {key: content[key] for key in ("retrieved", "sources", "disagreements")}, archives


def _year(value: Any) -> int:
    """Return a ``year`` argument as ``int`` (any integer type; never a boolean, a float or a string)."""
    if not isinstance(value, bool):
        try:
            return int(operator.index(value))
        except TypeError:
            pass
    raise ArgumentTypeError(f"`year` must be an integer year, got {value!r}.", argument="year", value=value)


def release_date(release: int) -> ReleaseDate | None:
    """Return the month Ensembl published a release.

    Args:
        release: The Ensembl release (``int`` or another integer type such as ``numpy.int64``).

    Returns:
        ReleaseDate | None: The date, or ``None`` when the table states no date for this release.

    Raises:
        ArgumentTypeError: If *release* is not an integer (``bool``, ``float`` and ``str`` are refused).
    """
    return _table()[0].get(_arguments.release(release, "release"))


def release_dates() -> dict[int, ReleaseDate]:
    """Return every release the table states, ascending.

    Returns:
        dict[int, ReleaseDate]: Release to its date; a new dict on each call.
    """
    return dict(_table()[0])


def releases_in(year: int) -> tuple[ReleaseDate, ...]:
    """Return the releases Ensembl published in a calendar year.

    Args:
        year: The year (``int`` or another integer type).

    Returns:
        tuple[ReleaseDate, ...]: The releases of the year, ascending; ``()`` for a year without one.

    Raises:
        ArgumentTypeError: If *year* is not an integer (``bool``, ``float`` and ``str`` are refused).
    """
    year = _year(year)
    return tuple(date for date in _table()[0].values() if date.year == year)


def archive_site(release: int) -> str | None:
    """Return the address of the archive site Ensembl keeps for a release (``https://may2015.archive.ensembl.org``).

    Ensembl keeps the sites of some releases online (the newest ones, and a few older ones such as 54, 75, 77 and 80);
    the others are retired, and their address leads nowhere.

    Args:
        release: The Ensembl release (``int`` or another integer type).

    Returns:
        str | None: The address, or ``None`` where the table of Ensembl's archive pages links no site of the release.

    Raises:
        ArgumentTypeError: If *release* is not an integer.
    """
    return _table()[2].get(_arguments.release(release, "release"))


_PERIOD = re.compile(r"^\s*([0-9]{4})(?:-([0-9]{1,2}))?\s*$")


def in_use(written: str | int) -> ReleaseRange:
    """Return the releases a list written in a year or a month can be at.

    A list written in a period is at a release Ensembl published on or before the period's end and not more than
    :py:data:`RELEASE_LAG_YEARS` years before its start: ``in_use(2014)`` is every release from March 2010 (57) to
    December 2014 (78).

    Args:
        written: A year (``2014``, ``"2014"``) or a month (``"2014-06"``).

    Returns:
        ReleaseRange: The releases, ascending.

    Raises:
        ArgumentTypeError: For a value that is neither an integer nor a string.
        InvalidArgumentError: For a string of another form, a month outside 1 to 12, or a period in which no release
            of the table was in use.
    """
    if isinstance(written, str):
        found = _PERIOD.match(written)
        if found is None:
            raise InvalidArgumentError(
                f"`written`={written!r} is no year or month (write 2014 or 2014-06).", argument="written", value=written
            )
        year, month = int(found.group(1)), (int(found.group(2)) if found.group(2) else None)
    elif isinstance(written, bool) or not isinstance(written, int):
        raise ArgumentTypeError(
            f'`written` must be a year or a month (2014, "2014" or "2014-06"), got {written!r}.',
            argument="written",
            value=written,
        )
    else:
        year, month = int(written), None
    if month is not None and not 1 <= month <= 12:
        raise InvalidArgumentError(f"`written`={written!r} has no month {month}.", argument="written", value=written)
    start = (year - RELEASE_LAG_YEARS, month or 1)
    end = (year, month or 12)
    releases = [date.release for date in _table()[0].values() if start <= (date.year, date.month) <= end]
    if not releases:
        raise InvalidArgumentError(
            f"No release of Ensembl was in use for a list written in {written}: the table dates releases from "
            f"{next(iter(_table()[0].values())).text} to {next(reversed(_table()[0].values())).text}.",
            argument="written",
            value=written,
        )
    return ReleaseRange(releases[0], releases[-1])


def provenance() -> dict[str, Any]:
    """Return where the table comes from, as JSON data.

    Returns:
        dict[str, Any]: ``retrieved`` (the day the sources were fetched, ``YYYY-MM-DD``); ``sources`` (for
        ``ens_release`` the address of the dump, its release and sha256; for ``archive_list`` the address the page
        answered from and its sha256); ``disagreements`` (each ``{release, about, ens_release, archive_list, taken}``:
        with ``about`` ``"month"``, a release both sources state with different months, the two months written
        ``YYYY-MM``; with ``about`` ``"archive"``, a release whose archive site the dump states otherwise than the
        archive list links, the two addresses, ``None`` where a source states none; ``taken`` is the source whose
        statement the table holds). A new copy on each call.
    """
    return copy.deepcopy(_table()[1])


# A range written as text: one release (``115``) or the first and last joined by a hyphen (``74-75``).
_RANGE_TEXT = re.compile(r"^\s*(\d+)\s*(?:-\s*(\d+)\s*)?$")


@dataclass(frozen=True)
class ReleaseRange(_Result):
    """An inclusive range of Ensembl releases: one release (``first == last``) or several that a list cannot tell apart.

    It is iterable (the releases, ascending), has a length and answers ``in``; ``str()`` writes it as ``115`` or
    ``74-75``, the form :py:meth:`parse` reads. It is a result of :py:mod:`idtrack.results` (``to_dict`` gives
    ``{"first": 74, "last": 75}``).

    Attributes:
        first (int): The first release.
        last (int): The last release (``first`` or later).

    Raises:
        idtrack.errors.ArgumentTypeError: If a release is not an integer (``bool``, ``float`` and ``str`` are
            refused).
        idtrack.errors.InvalidArgumentError: If ``last`` is before ``first``.
    """

    first: int
    last: int

    def __post_init__(self) -> None:
        """Check the two releases (integers of any integer type are kept as ``int``)."""
        first = _arguments.release(self.first, "first")
        last = _arguments.release(self.last, "last")
        if last < first:
            raise InvalidArgumentError(
                f"A range of releases ends before it begins: {first} to {last}.", argument="last", value=last
            )
        object.__setattr__(self, "first", first)
        object.__setattr__(self, "last", last)

    @classmethod
    def parse(cls, value: Any) -> ReleaseRange:
        """Return a range from a release, a range, or its text (``115``, ``"115"``, ``"74-75"``).

        Args:
            value: An integer release, a :py:class:`ReleaseRange` (returned as it is), or a string of one release or
                of two joined by a hyphen.

        Returns:
            ReleaseRange: The range.

        Raises:
            idtrack.errors.ArgumentTypeError: For another type.
            idtrack.errors.InvalidArgumentError: For a string of another form, or a range that ends before it begins.
        """
        if isinstance(value, ReleaseRange):
            return value
        if isinstance(value, str):
            found = _RANGE_TEXT.match(value)
            if found is None:
                raise InvalidArgumentError(
                    f"{value!r} is no release and no range of releases (write 115 or 74-75).",
                    argument="release",
                    value=value,
                )
            first = int(found.group(1))
            return cls(first, int(found.group(2)) if found.group(2) is not None else first)
        release = _arguments.release(value, "release")
        return cls(release, release)

    def __iter__(self) -> Iterator[int]:
        """Iterate over the releases of the range, ascending."""
        return iter(range(self.first, self.last + 1))

    def __len__(self) -> int:
        """Return the number of releases of the range."""
        return self.last - self.first + 1

    def __contains__(self, release: object) -> bool:
        """Tell whether a release, any integral number (a Python or NumPy integer; a boolean is none), is in the range."""
        if not isinstance(release, numbers.Integral) or isinstance(release, bool):
            return False
        return self.first <= int(release) <= self.last

    def __str__(self) -> str:
        """Write the range as ``115`` or ``74-75``."""
        return str(self.first) if self.first == self.last else f"{self.first}-{self.last}"

    @property
    def release(self) -> int | None:
        """The one release of a range of one release; ``None`` for a range of several."""
        return self.first if self.first == self.last else None

    @property
    def years(self) -> tuple[int | None, int | None]:
        """The years Ensembl published the first and the last release (``None`` where the table states no date)."""
        first, last = release_date(self.first), release_date(self.last)
        return (None if first is None else first.year, None if last is None else last.year)


__all__ = [
    "RELEASE_DATE_SOURCES",
    "RELEASE_LAG_YEARS",
    "ReleaseRange",
    "archive_site",
    "in_use",
    "provenance",
    "release_date",
    "release_dates",
    "releases_in",
]
