"""The months in which Ensembl published its releases, as Ensembl states them.

A release of Ensembl (``67``) is what every graph of IDTrack counts in; a reader knows the year (``2012``). This module
gives each release the month and the year Ensembl published it, from a small table that ships with the package
(``idtrack/default_config/ensembl_release_dates.json``, written by ``tools/make_release_dates.py``): no network, no
graph, the same answer for every organism.

- :py:func:`release_date`: the date of one release (:py:class:`idtrack.results.ReleaseDate`), ``None`` where the table
  states none.
- :py:func:`release_dates`: every release the table states.
- :py:func:`releases_in`: the releases published in a calendar year.
- :py:func:`provenance`: where the table comes from: the day it was retrieved, the two sources with their addresses
  and sha256, and where they disagree.

A date is a month and a year: Ensembl states no day. It is taken from two statements of Ensembl
(:py:data:`RELEASE_DATE_SOURCES`); where both state a release and differ, the table of Ensembl's archive pages is taken,
and the difference is recorded (:py:func:`provenance`). The releases are those of Ensembl (``ensembl.org``), whose
numbers every graph uses; Ensembl Genomes numbers its releases apart.

The table is read once, on the first call, and checked as it is read: a file that is not what the tool writes raises
:py:class:`idtrack.errors.IntegrityError`.
"""

from __future__ import annotations

import copy
import functools
import importlib.resources
import json
import operator
from typing import Any

from idtrack import _arguments
from idtrack.errors import ArgumentTypeError, IntegrityError
from idtrack.results import ReleaseDate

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

_FILE = ("default_config", "ensembl_release_dates.json")
_KEYS = ("retrieved", "sources", "disagreements", "releases")


def _fail(problem: str) -> IntegrityError:
    return IntegrityError(f"The table of Ensembl's release dates shipped with IDTrack ({'/'.join(_FILE)}) {problem}.")


def _check(content: Any) -> dict[int, ReleaseDate]:
    """Return the releases of the file's content, checked; raise :py:class:`IntegrityError` for anything else."""
    if not isinstance(content, dict) or tuple(content) != _KEYS:
        raise _fail(f"does not hold the keys {list(_KEYS)}")
    if not isinstance(content["sources"], dict) or set(content["sources"]) != set(RELEASE_DATE_SOURCES):
        raise _fail(f"does not describe the sources {sorted(RELEASE_DATE_SOURCES)}")
    if not isinstance(content["disagreements"], list) or not isinstance(content["releases"], list):
        raise _fail("holds no list of disagreements or of releases")
    dates: dict[int, ReleaseDate] = {}
    for row in content["releases"]:
        if not isinstance(row, dict) or tuple(row) != ("release", "year", "month", "sources"):
            raise _fail(f"holds a row that is not {{release, year, month, sources}}: {row!r}")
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
    return dates


@functools.cache
def _table() -> tuple[dict[int, ReleaseDate], dict[str, Any]]:
    """Read the shipped file once: the dates by release, and its provenance."""
    resource = importlib.resources.files("idtrack").joinpath(*_FILE)
    try:
        content = json.loads(resource.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise _fail(f"cannot be read: {error}") from error
    dates = _check(content)
    return dates, {key: content[key] for key in ("retrieved", "sources", "disagreements")}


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


def provenance() -> dict[str, Any]:
    """Return where the table comes from, as JSON data.

    Returns:
        dict[str, Any]: ``retrieved`` (the day the sources were fetched, ``YYYY-MM-DD``); ``sources`` (for
        ``ens_release`` the address of the dump, its release and sha256; for ``archive_list`` the address the page
        answered from and its sha256); ``disagreements`` (each release both sources state with different months: the
        two months, ``YYYY-MM``, and the source taken). A new copy on each call.
    """
    return copy.deepcopy(_table()[1])


__all__ = ["RELEASE_DATE_SOURCES", "provenance", "release_date", "release_dates", "releases_in"]
