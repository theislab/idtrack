#!/usr/bin/env python3
"""Write the table of the months Ensembl published its releases: ``idtrack/default_config/ensembl_release_dates.json``.

Usage (from the root of the repository, with the package importable)::

    IDTRACK_ENSEMBL_ACCESS=https python tools/make_release_dates.py --repository <local repository> --out <folder> \
        [--dump-release 116] [--check]
    python tools/make_release_dates.py --repository <local repository> --out <folder> --dump-release 116 \
        --ens-release ens_release_116.txt.gz --archive-list archive_list.html.xz \
        --archive-address <address> --retrieved 2026-11-28 [--check]

What Ensembl states, and where: two sources, each read for its statements of a release's month and year.

- ``ens_release``: the table ``ens_release`` of Ensembl's archive database, as the MySQL dump
  ``https://ftp.ensembl.org/pub/release-<N>/mysql/ensembl_archive_<N>/ens_release.txt.gz``, read with
  :py:func:`idtrack.build.mysql_dump.read_mysql_dump`. A statement is a row whose ``number`` is an integer and whose
  ``date`` is ``<Month> <YYYY>`` (``67  May 2012``); the other rows (``1.1``, ``1.2``, the row of the GRCh37 site,
  which has no date) state nothing and are counted. A row also names its release's archive site (``archive``,
  ``May2012``) and says whether it is online (``online``, ``Y`` or ``N``). Without ``--dump-release`` the dump is
  that of the newest release whose folder holds the file: from the release Ensembl REST names (``/info/software``)
  downwards, a file that is absent (HTTP 404 or 410) is told apart from one that is unknown (no answer), which stops
  the tool (:py:func:`idtrack.build.ensembl_access.https_get`).
- ``archive_list``: the table of assemblies of Ensembl's archive pages,
  ``https://www.ensembl.org/info/website/archives/assembly.html`` (the address it answers from is recorded). A
  statement is a head cell ``<Mon> <YYYY> v<N>`` (``May 2012`` over ``v67``); the cell links the release's archive
  site where the site exists (``http://May2015.archive.ensembl.org``).

The rule between them: a release only one source states is taken from it; where both state a release and differ, the
archive list is taken, and the difference is recorded in the file's ``disagreements``. The archive list names the
archive site that exists, while a dump's newest rows are written before the release is published and can state the
month that was planned (the dump of 113 states September 2024 for 113, which Ensembl published in October 2024).
A release's archive site is the one the archive list links, written ``https://<mon><yyyy>.archive.ensembl.org``
(``None`` where it links none); where the dump's site that is online differs, the difference is recorded likewise.

The tool stops, naming the release (exit status 2), when one source states two months for a release; when a row of
``ens_release`` names an archive site (``archive``, e.g. ``May2012``) that is not the first three letters of its
month followed by its year (a row without an archive site says nothing about it); or when the months of the table
fall as the release numbers rise.

Reads: what it fetches it keeps in ``<repository>/ensembl_release_dates/`` (``ens_release_<N>.txt.gz``;
``archive_list_<YYYY-MM-DD>.html`` with the address it answered from in ``archive_list_<YYYY-MM-DD>.address``) and
never overwrites: a file present is read instead of fetched, so the dump of a release is fetched once and the archive
list once a day. With ``--ens-release`` and ``--archive-list`` the given files are read (``.gz`` and ``.xz`` files are
decompressed) and nothing is fetched; ``--dump-release`` then names the dump's release, ``--archive-address`` the
address the list was fetched from and ``--retrieved`` the day. A second passes between two requests to Ensembl.

Writes, in ``--out``: ``ensembl_release_dates.json`` (``retrieved``; ``sources``: for ``ens_release`` its address,
release and sha256, for ``archive_list`` its address and the sha256 of the page as fetched; ``disagreements``, each
``{release, about, ens_release, archive_list, taken}`` with ``about`` ``month`` or ``archive``; ``releases``:
``{release, year, month, sources, archive}``, ascending) and ``release_dates.csv`` (``release,published``:
``67,May 2012``), which the documentation's page of the releases shows as its table. Copy them to
``idtrack/default_config/`` and ``docs/`` to ship them.

With ``--check``, the written ``releases`` are compared with those of the shipped file and the CSV with
``docs/release_dates.csv``; each release that differs is named, and the exit status is 1 when anything differs.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import html.parser
import io
import json
import lzma
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from idtrack.build.ensembl_access import https_get, rest_get_json  # noqa: E402
from idtrack.build.mysql_dump import read_mysql_dump  # noqa: E402
from idtrack.results import _MONTH_NAMES as MONTHS  # noqa: E402 - the months in English, as Ensembl writes them

SHIPPED = ROOT / "idtrack" / "default_config" / "ensembl_release_dates.json"
SHIPPED_CSV = ROOT / "docs" / "release_dates.csv"
TABLE_NAME = "ensembl_release_dates.json"
CSV_NAME = "release_dates.csv"
KEPT = "ensembl_release_dates"  # the folder of the fetched files in the local repository

ENS_RELEASE_URL = "https://ftp.ensembl.org/pub/release-{release}/mysql/ensembl_archive_{release}/ens_release.txt.gz"
ENS_RELEASE_COLUMNS = ["release_id", "number", "date", "archive", "online", "mart", "description"]
ARCHIVE_LIST_URL = "https://www.ensembl.org/info/website/archives/assembly.html"
PAUSE_SECONDS = 1.0  # between two requests to Ensembl

_FULL_DATE = re.compile(r"^(" + "|".join(MONTHS) + r") ([0-9]{4})$")
_HEAD_CELL = re.compile(r"^(" + "|".join(m[:3] for m in MONTHS) + r") ([0-9]{4}) v([0-9]+)$")
_SITE = re.compile(r"^(?:https?:)?//([A-Za-z]{3}[0-9]{4})\.archive\.ensembl\.org/?$")


class Contradiction(ValueError):
    """A source contradicts itself, or the table would: the tool stops and names the release."""

    def __init__(self, release: int, message: str) -> None:
        """Keep the release and the message."""
        super().__init__(release, message)
        self.release = release

    def __str__(self) -> str:
        """Return the message, after the release it names."""
        return f"release {self.args[0]}: {self.args[1]}"


@dataclass(frozen=True)
class Source:
    """One source as read: its bytes as fetched, where they come from, and its statements."""

    code: str
    data: bytes
    address: str
    release: int | None = None  # the release of the dump (ens_release only)


def sha256(data: bytes) -> str:
    """Return the sha256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def read_file(path: str | Path) -> bytes:
    """Return a file's bytes as fetched: a ``.xz`` file is decompressed (``.gz`` stays as Ensembl serves it)."""
    data = Path(path).read_bytes()
    return lzma.decompress(data) if str(path).endswith(".xz") else data


def _month(year: int, month: int) -> str:
    return f"{year:04d}-{month:02d}"


def _state(statements: dict[int, tuple[int, int]], release: int, date: tuple[int, int], code: str) -> None:
    """Add one statement; a second, other month for the release stops the tool."""
    before = statements.setdefault(release, date)
    if before != date:
        raise Contradiction(release, f"{code} states two months, {_month(*before)} and {_month(*date)}")


def site(name: str) -> str:
    """Return an archive site's address as the table writes it, from its name (``May2015``)."""
    return f"https://{name.lower()}.archive.ensembl.org"


def ens_release_statements(data: bytes) -> tuple[dict[int, tuple[int, int]], int, dict[int, str]]:
    """Return the statements of a dump of ``ens_release`` (``{release: (year, month)}``) and its rows that state nothing.

    Args:
        data: The dump as fetched (gzip-compressed).

    Returns:
        tuple: The statements, the number of rows that state no release's month, and the sites online
        (``{release: address}``).

    Raises:
        Contradiction: For a release with two months, or a row whose archive site is not its month and year.
    """
    text = gzip.decompress(data).decode("utf-8")
    frame = read_mysql_dump(io.StringIO(text), ENS_RELEASE_COLUMNS, text_columns=ENS_RELEASE_COLUMNS)
    statements: dict[int, tuple[int, int]] = {}
    online: dict[int, str] = {}
    other = 0
    for number, date, archive, up in frame[["number", "date", "archive", "online"]].itertuples(index=False):
        number, date, archive, up = ("" if pd.isna(v) else str(v) for v in (number, date, archive, up))
        found = _FULL_DATE.match(date)
        if not number.isdigit() or found is None:
            other += 1
            continue
        release, year, month = int(number), int(found.group(2)), MONTHS.index(found.group(1)) + 1
        if archive and archive != f"{MONTHS[month - 1][:3]}{year}":
            raise Contradiction(release, f"ens_release states {date} and names the archive site {archive!r}")
        _state(statements, release, (year, month), "ens_release")
        if archive and up == "Y":
            online[release] = site(archive)
    return statements, other, online


class _HeadCells(html.parser.HTMLParser):
    """Collect the text of every head cell (``<th>``) of a page, a line break read as a space, and the links in it."""

    def __init__(self) -> None:
        super().__init__()
        self.cells: list[str] = []
        self.links: list[list[str]] = []
        self._cell: list[str] | None = None
        self._links: list[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "th":
            self._cell = []
            self._links = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")
        elif tag == "a" and self._cell is not None:
            self._links.extend(value for name, value in attrs if name == "href" and value)

    def handle_startendtag(self, tag: str, attrs: Any) -> None:
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag: str) -> None:
        if tag == "th" and self._cell is not None:
            self.cells.append(" ".join("".join(self._cell).split()))
            self.links.append(self._links)
            self._cell = None

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell.append(data)


def archive_list_statements(data: bytes) -> tuple[dict[int, tuple[int, int]], dict[int, str]]:
    """Return the statements of the table of assemblies (``{release: (year, month)}``) and the sites it links.

    Args:
        data: The page as fetched.

    Returns:
        tuple: The statements, and the archive sites linked (``{release: address}``).

    Raises:
        Contradiction: For a release with two months, or with links to two sites.
    """
    parser = _HeadCells()
    parser.feed(data.decode("utf-8"))
    parser.close()
    statements: dict[int, tuple[int, int]] = {}
    sites: dict[int, str] = {}
    for cell, links in zip(parser.cells, parser.links):
        found = _HEAD_CELL.match(cell)
        if found is not None:
            release = int(found.group(3))
            month = [m[:3] for m in MONTHS].index(found.group(1)) + 1
            _state(statements, release, (int(found.group(2)), month), "archive_list")
            for link in links:
                named = _SITE.match(link)
                if named is None:
                    continue
                before = sites.setdefault(release, site(named.group(1)))
                if before != site(named.group(1)):
                    raise Contradiction(release, f"archive_list links two sites, {before} and {site(named.group(1))}")
    return statements, sites


def combine(
    ens_release: dict[int, tuple[int, int]],
    archive_list: dict[int, tuple[int, int]],
    online: dict[int, str] | None = None,
    sites: dict[int, str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return the table's releases and the disagreements of the two sources (the rule of the module's docstring).

    Args:
        ens_release: The months the dump states.
        archive_list: The months the archive list states.
        online: The archive sites the dump says are online.
        sites: The archive sites the archive list links.

    Raises:
        Contradiction: When the months fall as the release numbers rise.
    """
    online, sites = online or {}, sites or {}
    releases: list[dict[str, Any]] = []
    disagreements: list[dict[str, Any]] = []
    for release in sorted(set(ens_release) | set(archive_list)):
        one, two = ens_release.get(release), archive_list.get(release)
        if one is not None and two is not None and one != two:
            disagreements.append(
                {
                    "release": release,
                    "about": "month",
                    "ens_release": _month(*one),
                    "archive_list": _month(*two),
                    "taken": "archive_list",
                }
            )
        if online.get(release) != sites.get(release) and two is not None:
            disagreements.append(
                {
                    "release": release,
                    "about": "archive",
                    "ens_release": online.get(release),
                    "archive_list": sites.get(release),
                    "taken": "archive_list",
                }
            )
        taken = two if two is not None else ens_release[release]
        sources = [code for code, date in (("ens_release", one), ("archive_list", two)) if date == taken]
        if releases and (releases[-1]["year"], releases[-1]["month"]) > taken:
            before = releases[-1]
            raise Contradiction(
                release,
                f"published {_month(*taken)}, before release {before['release']} "
                f"({_month(before['year'], before['month'])})",
            )
        archive = sites.get(release) if two is not None else online.get(release)
        releases.append(
            {"release": release, "year": taken[0], "month": taken[1], "sources": sources, "archive": archive}
        )
    return releases, disagreements


def table(ens_release: Source, archive_list: Source, retrieved: str) -> tuple[dict[str, Any], dict[str, int]]:
    """Return the content of the shipped file and the counts of the report.

    Args:
        ens_release: The dump of ``ens_release``.
        archive_list: The table of assemblies.
        retrieved: The day the sources were fetched (``YYYY-MM-DD``).

    Returns:
        tuple: The content, and the counts (statements of each source, rows of the dump that state nothing).
    """
    one, other, online = ens_release_statements(ens_release.data)
    two, sites = archive_list_statements(archive_list.data)
    releases, disagreements = combine(one, two, online, sites)
    content = {
        "retrieved": retrieved,
        "sources": {
            "ens_release": {
                "address": ens_release.address,
                "release": ens_release.release,
                "sha256": sha256(ens_release.data),
            },
            "archive_list": {"address": archive_list.address, "sha256": sha256(archive_list.data)},
        },
        "disagreements": disagreements,
        "releases": releases,
    }
    counts = {
        "ens_release": len(one),
        "ens_release_other_rows": other,
        "archive_list": len(two),
        "sites": sum(row["archive"] is not None for row in releases),
    }
    return content, counts


def render(content: dict[str, Any]) -> str:
    """Return the shipped file's text, as the repository's formatter (prettier) writes JSON: a list of codes on a line."""
    text = json.dumps(content, indent=4, ensure_ascii=False)
    codes = re.compile(r"\[\s+(\"[a-z_]+\"(?:,\s+\"[a-z_]+\")*)\s+\]")
    return codes.sub(lambda found: "[" + re.sub(r",\s+", ", ", found.group(1)) + "]", text) + "\n"


def render_csv(content: dict[str, Any]) -> str:
    """Return the CSV of the documentation: ``release,published`` (``67,May 2012``)."""
    rows = [f"{row['release']},{MONTHS[row['month'] - 1]} {row['year']}" for row in content["releases"]]
    return "release,published\n" + "".join(f"{row}\n" for row in rows)


def _keep(path: Path, data: bytes) -> None:
    """Write a fetched file into the local repository; a file present is never overwritten."""
    with open(path, "xb") as handle:
        handle.write(data)


def fetch_ens_release(repository: Path, dump_release: int | None) -> Source:
    """Return the dump of ``ens_release``: of *dump_release*, or of the newest release whose folder holds it.

    Raises:
        SystemExit: When no release down from the newest (or *dump_release*) holds the file.
    """
    kept = repository / KEPT
    if dump_release is None:
        newest = int(rest_get_json("/info/software", what="the current Ensembl release")["release"])
        candidates = range(newest, 0, -1)
        time.sleep(PAUSE_SECONDS)
    else:
        candidates = range(dump_release, dump_release - 1, -1)
    for release in candidates:
        path = kept / f"ens_release_{release}.txt.gz"
        address = ENS_RELEASE_URL.format(release=release)
        if path.is_file():
            return Source("ens_release", path.read_bytes(), address, release)
        response = https_get(address, what=f"the table ens_release of release {release}")
        time.sleep(PAUSE_SECONDS)
        if response is not None:
            _keep(path, response.content)
            return Source("ens_release", response.content, address, release)
    raise SystemExit(f"make_release_dates: no dump of ens_release at release {candidates[0]} or below")


def fetch_archive_list(repository: Path, today: str) -> Source:
    """Return the table of assemblies of the day *today*: the kept file of that day, or fetched and kept.

    Raises:
        SystemExit: When the page does not exist.
    """
    kept = repository / KEPT
    path, address_path = kept / f"archive_list_{today}.html", kept / f"archive_list_{today}.address"
    if path.is_file() and address_path.is_file():
        return Source("archive_list", path.read_bytes(), address_path.read_text(encoding="utf-8").strip())
    response = https_get(ARCHIVE_LIST_URL, what="the table of assemblies of Ensembl's archives")
    time.sleep(PAUSE_SECONDS)
    if response is None:
        raise SystemExit(f"make_release_dates: {ARCHIVE_LIST_URL} does not exist")
    _keep(path, response.content)
    _keep(address_path, f"{response.url}\n".encode())
    return Source("archive_list", response.content, response.url)


def write(content: dict[str, Any], out: str | Path) -> dict[str, Path]:
    """Write the file and the CSV into *out* (made if missing); return their paths."""
    folder = Path(out)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"table": folder / TABLE_NAME, "csv": folder / CSV_NAME}
    paths["table"].write_text(render(content), encoding="utf-8")
    paths["csv"].write_text(render_csv(content), encoding="utf-8")
    return paths


def check(paths: dict[str, Path], shipped: Path = SHIPPED, shipped_csv: Path = SHIPPED_CSV) -> bool:
    """Print every release whose row differs from the shipped file or CSV; return whether both are equal."""

    def rows(items: list[Any]) -> dict[int, Any]:
        return {int(item["release"] if isinstance(item, dict) else item.split(",")[0]): item for item in items}

    written = json.loads(paths["table"].read_text(encoding="utf-8"))["releases"]
    expected = json.loads(shipped.read_text(encoding="utf-8"))["releases"]
    csv_written = paths["csv"].read_text(encoding="utf-8").splitlines()
    csv_expected = shipped_csv.read_text(encoding="utf-8").splitlines()
    equal = True
    for name, new, old in (("table", written, expected), ("csv", csv_written[1:], csv_expected[1:])):
        new_rows, old_rows = rows(new), rows(old)
        differing = sorted(r for r in set(new_rows) | set(old_rows) if new_rows.get(r) != old_rows.get(r))
        for release in differing:
            print(f"{name}: release {release}: written {new_rows.get(release)}, shipped {old_rows.get(release)}")
        print(f"{name}: {len(new_rows)} releases written, {'equal' if not differing else 'DIFFERENT'}")
        equal = equal and not differing
    if csv_written[:1] != csv_expected[:1]:
        print(f"csv: head {csv_written[:1]} written, {csv_expected[:1]} shipped")
        equal = False
    return equal


def main(argv: list[str] | None = None) -> int:
    """Run the command line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repository", required=True, help="the local repository the fetched files are kept in")
    parser.add_argument("--out", required=True, help="the folder the file and the CSV are written to")
    parser.add_argument("--dump-release", type=int, help="the release of the dump (default: the newest that has it)")
    parser.add_argument("--ens-release", help="the dump of ens_release, as fetched (needs --dump-release)")
    parser.add_argument("--archive-list", help="the table of assemblies, as fetched (or .xz)")
    parser.add_argument("--archive-address", default=ARCHIVE_LIST_URL, help="the address --archive-list came from")
    parser.add_argument("--retrieved", help="the day the given files were fetched, YYYY-MM-DD")
    parser.add_argument("--check", action="store_true", help="compare the written files with the shipped ones")
    arguments = parser.parse_args(argv)
    given = arguments.ens_release is not None or arguments.archive_list is not None
    if given and (arguments.ens_release is None or arguments.archive_list is None):
        parser.error("--ens-release and --archive-list are given together")
    if given and (arguments.dump_release is None or arguments.retrieved is None):
        parser.error("with given files, --dump-release and --retrieved say what they are")
    if arguments.retrieved is not None:
        datetime.date.fromisoformat(arguments.retrieved)
    repository = Path(arguments.repository)
    if not repository.is_dir():
        parser.error(f"the repository {arguments.repository!r} is not a folder")
    if given:
        address = ENS_RELEASE_URL.format(release=arguments.dump_release)
        ens = Source("ens_release", read_file(arguments.ens_release), address, arguments.dump_release)
        archive = Source("archive_list", read_file(arguments.archive_list), arguments.archive_address)
        retrieved = arguments.retrieved
    else:
        (repository / KEPT).mkdir(exist_ok=True)
        retrieved = datetime.date.today().isoformat()
        ens = fetch_ens_release(repository, arguments.dump_release)
        archive = fetch_archive_list(repository, retrieved)
    try:
        content, counts = table(ens, archive, retrieved)
    except Contradiction as stop:
        print(f"make_release_dates: {stop}", file=sys.stderr)
        return 2
    paths = write(content, arguments.out)
    releases = content["releases"]
    print(f"ens_release: {ens.address} (release {ens.release}, sha256 {sha256(ens.data)})")
    print(f"archive_list: {archive.address} (sha256 {sha256(archive.data)})")
    print(
        f"statements: ens_release {counts['ens_release']} (and {counts['ens_release_other_rows']} rows that state "
        f"nothing), archive_list {counts['archive_list']}; both {sum(len(r['sources']) == 2 for r in releases)}"
    )
    print(f"releases: {len(releases)}, {releases[0]['release']} to {releases[-1]['release']}")
    print(f"archive sites: {counts['sites']}")
    print(f"disagreements: {json.dumps(content['disagreements']) if content['disagreements'] else 'none'}")
    for path in paths.values():
        print(f"written: {path}")
    if arguments.check:
        return 0 if check(paths) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
