"""The months Ensembl published its releases (:py:mod:`idtrack.releases`), read from the table the package ships.

The table is ``idtrack/default_config/ensembl_release_dates.json``, written by ``tools/make_release_dates.py`` from two
statements of Ensembl (``tests/unit/test_tools.py`` remakes it from the files it was made from). Here: what the table
states, the lookups and their arguments, the result's form, and the reading of the file from the installed package.
"""

from __future__ import annotations

import copy
import importlib.resources
import json
import re
from pathlib import Path

import numpy as np
import pytest

import idtrack
from idtrack import organisms, releases
from idtrack.errors import ArgumentTypeError, IntegrityError, InvalidArgumentError
from idtrack.releases import ReleaseRange
from idtrack.results import ReleaseDate
from tests._real_tables import ORGANISMS, tables_path

AVAILABLE = [organism for organism in ORGANISMS if tables_path(organism).is_file()]


def _shipped_text(name: str) -> str:
    """Return the text of a file of the installed package's ``default_config``."""
    return importlib.resources.files("idtrack").joinpath("default_config", name).read_text(encoding="utf-8")


def _last_release_of_the_externals() -> int:
    """Return the last release any shipped externals file lists (``tools/make_externals.py --last-release``)."""
    folder = importlib.resources.files("idtrack").joinpath("default_config")
    names = [entry.name for entry in folder.iterdir() if entry.name.endswith("_externals_template.yml")]
    assert names
    found = [
        int(release)
        for name in names
        for listed in re.findall(r"Ensembl release: ([0-9,]+)", _shipped_text(name))
        for release in listed.split(",")
    ]
    return max(found)


@pytest.fixture
def fresh_table():
    """Read the table again in the test, and again after it (the module reads it once per process)."""
    releases._table.cache_clear()
    yield
    releases._table.cache_clear()


def test_every_release_a_graph_can_cover_has_a_date():
    """Every release from the first an organism of the table has to the last the shipped externals list is dated.

    Fails if the table misses a release a graph can hold: run ``tools/make_release_dates.py`` again whenever
    ``tools/make_externals.py --last-release`` lists a newer release.
    """
    first = min(organisms.first_release(organism) for organism in organisms.supported_organisms())
    last = _last_release_of_the_externals()
    assert first < last
    missing = [release for release in range(first, last + 1) if releases.release_date(release) is None]
    assert missing == []


def test_the_months_rise_with_the_release_numbers():
    """Releases ascend, and no release is published before an earlier one; each row's sources are known codes."""
    dates = list(releases.release_dates().values())
    assert [d.release for d in dates] == sorted({d.release for d in dates})
    assert all((a.year, a.month) <= (b.year, b.month) for a, b in zip(dates, dates[1:]))
    assert all(d.sources and set(d.sources) <= set(releases.RELEASE_DATE_SOURCES) for d in dates)


def test_the_months_ensembl_corrected_are_those_of_its_site():
    """105, 111 and 113 carry the months Ensembl's site states, not the planned months of their own dumps.

    The dumps of 105, 112 and 113 state October 2021, November 2023 and September 2024; the archive sites and the
    later dumps December 2021, January 2024 and October 2024.
    """
    stated = {release: releases.release_date(release) for release in (105, 111, 113)}
    assert {release: date.iso for release, date in stated.items()} == {105: "2021-12", 111: "2024-01", 113: "2024-10"}
    assert all(set(date.sources) == set(releases.RELEASE_DATE_SOURCES) for date in stated.values())


def test_a_release_the_table_does_not_hold_has_no_date():
    """An integer that is no release of the table gives ``None``."""
    held = releases.release_dates()
    for release in (-1, 0, min(held) - 1, max(held) + 1, 10**6):
        assert release not in held and releases.release_date(release) is None
    assert releases.release_date(67) == held[67]


@pytest.mark.wrong_argument_type
def test_an_integer_of_another_type_is_read_as_the_integer():
    """A NumPy integer names the release or the year a Python integer of its value names."""
    assert releases.release_date(np.int64(67)) == releases.release_date(67)
    assert releases.releases_in(np.int64(2012)) == releases.releases_in(2012)


@pytest.mark.wrong_argument_type
@pytest.mark.parametrize("value", [True, np.True_, 67.0, "67", None])
def test_a_release_that_is_not_an_integer_is_refused(value):
    """``True``, ``67.0``, ``"67"`` are not releases: an ``ArgumentTypeError`` that names the argument."""
    with pytest.raises(ArgumentTypeError, match="`release` must be an integer") as caught:
        releases.release_date(value)
    assert caught.value.argument == "release" and isinstance(caught.value, TypeError)


def test_the_releases_of_a_year():
    """``releases_in(2012)`` is 66 to 69, ascending; a year without a release is ``()``."""
    assert [d.release for d in releases.releases_in(2012)] == [66, 67, 68, 69]
    assert all(d.year == 2012 for d in releases.releases_in(2012))
    assert releases.releases_in(1999) == () and releases.releases_in(3000) == ()


@pytest.mark.wrong_argument_type
@pytest.mark.parametrize("value", [True, 2012.0, "2012"])
def test_a_year_that_is_not_an_integer_is_refused(value):
    """``True``, ``2012.0``, ``"2012"`` are not years: an ``ArgumentTypeError`` that names the argument."""
    with pytest.raises(ArgumentTypeError, match="`year` must be an integer year") as caught:
        releases.releases_in(value)
    assert caught.value.argument == "year"


def test_a_release_date_is_a_month_and_a_year_in_words_and_in_iso_form():
    """``text`` is ``May 2012``, ``iso`` is ``2012-05``; ``to_dict()`` and ``from_dict()`` give it back unchanged."""
    date = ReleaseDate(67, 2012, 5, ("ens_release", "archive_list"))
    assert (date.text, date.iso) == ("May 2012", "2012-05")
    assert (ReleaseDate(3, 2002, 1, ("ens_release",)).text, ReleaseDate(3, 2002, 1, ("ens_release",)).iso) == (
        "January 2002",
        "2002-01",
    )
    data = date.to_dict()
    assert data == {"release": 67, "year": 2012, "month": 5, "sources": ["ens_release", "archive_list"]}
    assert ReleaseDate.from_dict(json.loads(json.dumps(data, allow_nan=False))) == date
    for shipped in releases.release_dates().values():
        assert ReleaseDate.from_dict(shipped.to_dict()) == shipped
    assert idtrack.ReleaseDate is ReleaseDate and "ReleaseDate" in idtrack.__all__


def test_the_table_is_read_from_the_installed_package():
    """The file lies in the package that is imported (the suite run against a wheel proves that it ships)."""
    resource = importlib.resources.files("idtrack").joinpath("default_config", "ensembl_release_dates.json")
    path = Path(str(resource))
    assert path.is_file() and Path(idtrack.__file__).resolve().parent in path.resolve().parents
    content = json.loads(resource.read_text(encoding="utf-8"))
    assert [row["release"] for row in content["releases"]] == list(releases.release_dates())


def test_each_call_returns_a_new_copy():
    """Changing what a call returned changes nothing of the table."""
    dates, origin = releases.release_dates(), releases.provenance()
    dates.clear()
    origin["sources"].clear()
    assert releases.release_dates() and releases.provenance()["sources"]
    assert set(releases.provenance()) == {"retrieved", "sources", "disagreements"}
    assert set(releases.provenance()["sources"]) == set(releases.RELEASE_DATE_SOURCES)


def _content() -> dict:
    return json.loads(_shipped_text("ensembl_release_dates.json"))


def _swapped(content: dict) -> dict:
    rows = content["releases"]
    rows[10], rows[11] = rows[11], rows[10]
    return content


def _set(index: int, key: str, value):
    def change(content: dict) -> dict:
        content["releases"][index][key] = value
        return content

    return change


@pytest.mark.parametrize(
    "damage",
    [
        _swapped,
        _set(5, "month", 13),
        _set(5, "release", True),
        _set(5, "year", "2002"),
        _set(5, "sources", ["a_source_of_no_one"]),
        _set(5, "sources", []),
        _set(-1, "year", 1990),
        lambda content: {key: value for key, value in content.items() if key != "disagreements"},
        lambda content: {**content, "sources": {"ens_release": {}}},
        lambda content: [content],
        _set(70, "archive", "http://may2015.archive.ensembl.org"),
        _set(70, "archive", "https://www.ensembl.org"),
        lambda content: (content["releases"][3].pop("archive"), content)[1],
    ],
)
def test_a_damaged_table_is_an_integrity_error(damage):
    """A file that is not what the tool writes is refused as it is read, never answered from."""
    assert releases._check(copy.deepcopy(_content()))  # the shipped file passes
    with pytest.raises(IntegrityError, match="table of Ensembl's release dates"):
        releases._check(damage(_content()))


def test_an_unreadable_table_is_an_integrity_error(fresh_table, monkeypatch):
    """A file that is missing or is not JSON is an ``IntegrityError`` of the package, not the caller's error."""
    monkeypatch.setattr(releases, "_FILE", ("default_config", "no_such_file.json"))
    with pytest.raises(IntegrityError, match="cannot be read"):
        releases.release_date(67)


@pytest.mark.parametrize("organism", AVAILABLE)
def test_the_dates_of_a_graph_are_those_of_its_releases(real_world, organism):
    """``API.release_dates()`` has exactly the keys of ``API.releases()``, in order, each the table's date."""
    api = real_world(organism).api
    dates = api.release_dates()
    assert list(dates) == api.releases()
    assert all(date == releases.release_date(release) and date is not None for release, date in dates.items())


def test_the_releases_in_use_for_a_year_or_a_month():
    """Releases published by the end of the period and at most RELEASE_LAG_YEARS before its start.

    Fails if the lag is counted from the end of the period, if a month is read as a year, or if a period without a
    release gives an empty range.
    """
    assert releases.RELEASE_LAG_YEARS == 4
    assert releases.in_use(2014) == ReleaseRange(57, 78) == releases.in_use("2014") == releases.in_use(" 2014 ")
    assert releases.in_use("2014-06") == ReleaseRange(59, 75) == releases.in_use("2014-6")
    span = releases.in_use(2014)
    first, last = span.first, span.last
    assert releases.release_date(first).iso >= "2010-01" and releases.release_date(first - 1).iso < "2010-01"
    assert releases.release_date(last).iso <= "2014-12" and releases.release_date(last + 1).iso > "2014-12"
    assert releases.in_use(2030) == ReleaseRange(116, 116)
    assert idtrack.in_use is releases.in_use and "in_use" in idtrack.__all__
    with pytest.raises(InvalidArgumentError, match="No release of Ensembl was in use"):
        releases.in_use(1990)
    for wrong in ("June 2014", "2014-13", "14"):
        with pytest.raises(InvalidArgumentError):
            releases.in_use(wrong)


@pytest.mark.wrong_argument_type
@pytest.mark.parametrize("wrong", [True, 2014.0, None])
def test_a_time_of_writing_of_another_type_is_refused(wrong):
    """Fails if a boolean, a float or nothing is read as a year."""
    with pytest.raises(ArgumentTypeError):
        releases.in_use(wrong)


def test_the_archive_sites_are_those_the_archive_pages_link():
    """Fails if a retired site is given an address, or the dump's flag overrides the archive list."""
    sites = {r: releases.archive_site(r) for r in releases.release_dates()}
    kept = sorted(r for r, address in sites.items() if address)
    assert kept == [54, 75, 77, 80, *range(105, 117)]
    assert releases.archive_site(80) == "https://may2015.archive.ensembl.org" and releases.archive_site(67) is None
    assert releases.archive_site(500) is None
    assert [(d["release"], d["about"], d["taken"]) for d in releases.provenance()["disagreements"]] == [
        (103, "archive", "archive_list"),
        (104, "archive", "archive_list"),
    ]


@pytest.mark.wrong_argument_type
def test_the_archive_site_of_a_release_written_as_text_is_refused():
    """Fails if ``"80"`` is read as release 80."""
    with pytest.raises(ArgumentTypeError):
        releases.archive_site("80")


def test_a_release_in_a_range_is_any_integral_number_and_never_a_boolean() -> None:
    """``np.int64(75) in ReleaseRange(74, 76)`` holds, as ``75`` does; a boolean, a float or a string is no release.

    Fails if a NumPy integer (a release read from an array or a frame) is refused, or if ``True`` counts as release 1.
    """
    span = ReleaseRange(74, 76)
    for release in (75, np.int64(75), np.int32(74), np.uint16(76)):
        assert release in span, repr(release)
    for value in (73, np.int64(77), True, np.bool_(True), 75.0, "75", None):
        assert value not in span, repr(value)
    assert True not in ReleaseRange(1, 2) and 1 in ReleaseRange(1, 2)
