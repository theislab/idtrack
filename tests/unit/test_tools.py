#!/usr/bin/env python3
"""The maintainer's tools of ``tools/`` on the cut tables of the tests, against the files of the repository.

Each tool runs on the smallest real input the repository holds (the cut Ensembl tables of ``tests/data/real``, served
without network by :py:class:`tests._real_tables.RealTables`) and its result is compared with the file it writes:
the shipped externals YAML files, the cut tables themselves, the consumer-contract file; the table of release dates
is made from the files of ``tests/data/release_dates``, as Ensembl served them. ``tools/README.md`` says how
each is run on Ensembl's complete tables. ``tools/contract_answers.py`` runs only in a checkout of ``d4c2dda`` (the
API its answers were written for) and has no test here; its output passes through ``tools/consumer_contract.py``,
whose merge is tested below.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
import yaml

from idtrack.build.database_manager import DatabaseManager
from tests._real_tables import SNAPSHOT, RealTables, read_genes, tables_path
from tests._tools import TOOLS, load_tool

ORGANISM = "sus_scrofa"  # the smaller of the two organisms of the cut tables
# The test of an installed wheel copies the tests without the rest of the repository (.github/scripts/test_wheel.sh).
pytestmark = pytest.mark.skipif(not TOOLS.is_dir(), reason="tools/ is not beside the tests")


@pytest.fixture
def cut_repository(monkeypatch, tmp_path):
    """Return a local repository whose managers read the cut tables of pig, and no other source."""
    monkeypatch.setattr(DatabaseManager, "_core_db_index_cache", {})
    repository = tmp_path / "repository"
    repository.mkdir()
    RealTables.load(ORGANISM).install(monkeypatch, repository)
    return str(repository)


def _entries(
    path: str | Path, organism: str, enabled: bool, records: bool = False
) -> dict[tuple[str, str, str], list[int]]:
    """Return ``{(form, database, assembly): releases up to the snapshot}`` of an externals file (enabled only).

    The entries of one class: those of the class ``identifier`` (the graph's links), or with *records* those of the
    class ``records``.
    """
    with open(path, encoding="utf-8") as handle:
        forms = yaml.safe_load(handle)[organism]
    entries = {}
    for form, databases in (forms or {}).items():
        for database, entry in (databases or {}).items():
            if enabled and (entry.get("Class", "identifier") == "records") != records:
                continue
            for assembly, item in entry["Assembly"].items():
                if item["Include"] or not enabled:
                    releases = [int(r) for r in str(item["Ensembl release"]).split(",") if int(r) <= SNAPSHOT]
                    if releases:
                        entries[(form, database, str(assembly))] = releases
    return entries


def test_make_externals_enables_on_the_cut_tables_what_the_shipped_file_enables(cut_repository, tmp_path):
    """From the cut tables, the modified file enables the shipped entries at the same releases (up to the snapshot).

    The cut tables keep the cross references of every database the shipped selection enables as links, at every
    assembly and release (the test build stops otherwise), and few others: so the enabled entries of links are equal,
    those of records are the shipped ones that the cut tables hold, and the template is a part of the shipped template.
    """
    tool = load_tool("make_externals")
    paths = tool.make(ORGANISM, cut_repository, str(tmp_path / "out"), SNAPSHOT, SNAPSHOT)
    shipped = {kind: tool.SHIPPED / tool.file_name(ORGANISM, kind) for kind in tool.KINDS}
    made = _entries(paths["modified"], ORGANISM, enabled=True)
    assert made and made == _entries(shipped["modified"], ORGANISM, enabled=True)
    made_records = _entries(paths["modified"], ORGANISM, enabled=True, records=True)
    shipped_records = _entries(shipped["modified"], ORGANISM, enabled=True, records=True)
    assert made_records and all(shipped_records.get(key) == releases for key, releases in made_records.items())
    template, shipped_template = (
        _entries(p, ORGANISM, enabled=False) for p in (paths["template"], shipped["template"])
    )
    assert set(template) <= set(shipped_template)
    assert all(set(releases) <= set(shipped_template[key]) for key, releases in template.items())
    assert tool.check(ORGANISM, shipped)  # the shipped files equal themselves (the comparison's own check)


def test_cut_coverage_finds_no_gap_in_the_gene_list(cut_repository):
    """Every assembly and release at which the selection enables RFAM or miRBase on genes has a gene of the list."""
    tool = load_tool("cut_coverage")
    genes = tool.read_gene_list(ORGANISM)
    assert genes == set(read_genes(ORGANISM))
    assert tool.wanted(ORGANISM, SNAPSHOT)  # pig's selection has such databases: the check is not empty
    gaps, chosen, left = tool.coverage(ORGANISM, cut_repository, SNAPSHOT, genes)
    assert (gaps, chosen, left) == ([], [], set())


def test_cut_coverage_names_a_gene_that_closes_a_gap(cut_repository):
    """Without the genes that carry miRBase, the gaps are found and closed by genes of the tables."""
    tool = load_tool("cut_coverage")
    genes = tool.read_gene_list(ORGANISM)
    carriers = set()
    for assembly, release in tool.wanted(ORGANISM, SNAPSHOT):
        carriers |= tool.carriers_at(ORGANISM, cut_repository, assembly, release)["miRBase"]
    gaps, chosen, left = tool.coverage(ORGANISM, cut_repository, SNAPSHOT, genes - carriers)
    assert {name for _, _, name, _ in gaps} >= {"miRBase", "miRBase label"}
    assert chosen and {gene for gene, _ in chosen} <= carriers and left == set()


def test_cut_tables_replays_the_shipped_file_into_the_graph_of_the_contract(capsys):
    """``cut_tables.py --check-only`` builds the graph of the shipped file, the one the contract describes."""
    tool = load_tool("cut_tables")
    assert tool.main(["--organism", ORGANISM, "--check-only"]) == 0
    printed = capsys.readouterr().out
    contract = json.loads(load_tool("consumer_contract").CONTRACT.read_text(encoding="utf-8"))
    digest = contract["organisms"][ORGANISM]["describe"]["content_digest"]
    assert f"replayed from {tables_path(ORGANISM)}: " in printed and f"graph content {digest}" in printed


def test_consumer_contract_describes_the_cut_graphs_as_the_present_file(real_world):
    """The file written from the present answers and the descriptions of the cut graphs is the present file."""
    tool = load_tool("consumer_contract")
    present = json.loads(tool.CONTRACT.read_text(encoding="utf-8"))
    described = {organism: tool.describe_of(real_world(organism).api) for organism in present["organisms"]}
    assert tool.render(tool.merged(present, None, described)) == tool.CONTRACT.read_text(encoding="utf-8")


def test_consumer_contract_takes_the_answers_of_an_answers_file_and_describes_with_this_version():
    """An answers file gives every expectation but the descriptions, which are this version's."""
    tool = load_tool("consumer_contract")
    present = json.loads(tool.CONTRACT.read_text(encoding="utf-8"))
    answers = json.loads(json.dumps(present))
    for organism, expected in answers["organisms"].items():
        expected["describe"] = {"content_digest": "of d4c2dda's graph"}
        expected["answer"] = [{"changed": organism}]
    described = {organism: present["organisms"][organism]["describe"] for organism in present["organisms"]}
    contract = tool.merged(present, answers, described)
    for organism, expected in contract["organisms"].items():
        assert expected["answer"] == [{"changed": organism}]
        assert expected["describe"] == present["organisms"][organism]["describe"]
    assert {key: value for key, value in contract.items() if key != "organisms"} == {
        key: value for key, value in present.items() if key != "organisms"
    }


RELEASE_DATES = Path(__file__).resolve().parents[1] / "data" / "release_dates"


def _shipped_release_dates() -> dict:
    return json.loads(load_tool("make_release_dates").SHIPPED.read_text(encoding="utf-8"))


def _shipped_dump() -> str:
    """Return the name of the fixture of the dump the shipped table was made from."""
    return f"ens_release_{_shipped_release_dates()['sources']['ens_release']['release']}.txt.gz"


def _release_dates(tmp_path, *, dump: str | Path | None = None, archive_list: str | Path | None = None):
    """Return the arguments of ``make_release_dates.py`` on given files (by default the two fixtures)."""
    shipped = _shipped_release_dates()
    dump = dump or _shipped_dump()
    (tmp_path / "repository").mkdir(exist_ok=True)
    return [
        "--repository",
        str(tmp_path / "repository"),
        "--out",
        str(tmp_path / "out"),
        "--dump-release",
        Path(dump).name.removeprefix("ens_release_").removesuffix(".txt.gz"),
        "--ens-release",
        str(RELEASE_DATES / dump),
        "--archive-list",
        str(archive_list or RELEASE_DATES / "archive_list.html.xz"),
        "--archive-address",
        shipped["sources"]["archive_list"]["address"],
        "--retrieved",
        shipped["retrieved"],
    ]


def test_make_release_dates_writes_the_shipped_table_from_the_files_it_was_made_from(tmp_path, capsys):
    """The two fixtures, as Ensembl served them, give the shipped file and the documentation's CSV byte for byte."""
    tool = load_tool("make_release_dates")
    assert tool.main([*_release_dates(tmp_path), "--check"]) == 0
    assert (tmp_path / "out" / tool.TABLE_NAME).read_text(encoding="utf-8") == tool.SHIPPED.read_text(encoding="utf-8")
    assert (tmp_path / "out" / tool.CSV_NAME).read_text(encoding="utf-8") == tool.SHIPPED_CSV.read_text(
        encoding="utf-8"
    )
    sources = _shipped_release_dates()["sources"]
    assert sources["ens_release"]["sha256"] == tool.sha256((RELEASE_DATES / _shipped_dump()).read_bytes())
    assert sources["archive_list"]["sha256"] == tool.sha256(tool.read_file(RELEASE_DATES / "archive_list.html.xz"))
    printed = capsys.readouterr().out
    assert "archive sites: 16" in printed and '"release": 103, "about": "archive"' in printed


def test_make_release_dates_takes_the_archive_list_over_a_planned_month(tmp_path):
    """The dump of 113 states September 2024 for 113, the archive list October 2024: the list's month, recorded."""
    tool = load_tool("make_release_dates")
    assert tool.main(_release_dates(tmp_path, dump="ens_release_113.txt.gz")) == 0
    made = json.loads((tmp_path / "out" / tool.TABLE_NAME).read_text(encoding="utf-8"))
    months = [d for d in made["disagreements"] if d["about"] == "month"]
    assert months == [
        {"release": 113, "about": "month", "ens_release": "2024-09", "archive_list": "2024-10", "taken": "archive_list"}
    ]
    row = next(row for row in made["releases"] if row["release"] == 113)
    assert (row["year"], row["month"], row["sources"]) == (2024, 10, ["archive_list"])
    assert made["sources"]["ens_release"]["release"] == 113


def _damaged_dump(tmp_path, change) -> Path:
    """Write the dump of 116 with its lines changed by *change* (a function of the list of lines)."""
    lines = gzip.decompress((RELEASE_DATES / "ens_release_116.txt.gz").read_bytes()).decode("utf-8").splitlines()
    path = tmp_path / "ens_release_116.txt.gz"
    path.write_bytes(gzip.compress(("\n".join(change(lines)) + "\n").encode("utf-8")))
    return path


def _replace(old: str, new: str):
    def change(lines: list[str]) -> list[str]:
        assert old in lines
        return [new if line == old else line for line in lines]

    return change


@pytest.mark.parametrize(
    ("change", "release", "words"),
    [
        (lambda lines: [*lines, "200\t113\tNovember 2024\tNov2024\tY\tY\t\\N"], 113, "two months"),
        (_replace("67\t67\tMay 2012\tMay2012\tN\tY\t\\N", "67\t67\tMay 2012\tJun2012\tN\tY\t\\N"), 67, "archive site"),
        (_replace("21\t21\tMay 2004\t\tN\tN\t\\N", "21\t21\tMarch 2004\t\tN\tN\t\\N"), 21, "before release 20"),
    ],
)
def test_make_release_dates_stops_where_a_source_contradicts_itself(tmp_path, capsys, change, release, words):
    """Two months for a release, an archive site that is not the row's month, months that fall: it stops, naming it."""
    tool = load_tool("make_release_dates")
    dump = _damaged_dump(tmp_path, change)
    assert tool.main(_release_dates(tmp_path, dump=dump)) == 2
    stopped = capsys.readouterr().err
    assert f"make_release_dates: release {release}: " in stopped and words in stopped
    assert not (tmp_path / "out").exists()


def test_make_release_dates_stops_where_the_archive_list_states_two_months(tmp_path, capsys):
    """A head cell of the archive list that gives a release another month stops the tool."""
    tool = load_tool("make_release_dates")
    page = tool.read_file(RELEASE_DATES / "archive_list.html.xz").decode("utf-8")
    damaged = tmp_path / "archive_list.html"
    damaged.write_text(page.replace("</tr>", "<th>Nov 2012<br />v67</th></tr>", 1), encoding="utf-8")
    assert tool.main(_release_dates(tmp_path, archive_list=damaged)) == 2
    assert "release 67: archive_list states two months, 2012-11 and 2012-05" in capsys.readouterr().err


def test_make_release_dates_finds_the_newest_dump_and_keeps_what_it_fetched(tmp_path, monkeypatch):
    """Down from the release REST names, the first dump that exists is read; what is fetched is kept, never fetched again.

    A release whose folder has no dump (absent) is passed over; the kept files are read on the next run of the day.
    """
    tool = load_tool("make_release_dates")
    newest = _shipped_release_dates()["sources"]["ens_release"]["release"]
    dump = (RELEASE_DATES / _shipped_dump()).read_bytes()
    page = tool.read_file(RELEASE_DATES / "archive_list.html.xz")
    asked = []

    class Answer:
        def __init__(self, content: bytes, url: str) -> None:
            self.content, self.url = content, url

    def https_get(url, *, what):
        asked.append(url)
        if url == tool.ARCHIVE_LIST_URL:
            return Answer(page, "https://archive.example/assembly.html")
        return Answer(dump, url) if f"release-{newest}/" in url else None

    monkeypatch.setattr(tool, "https_get", https_get)
    monkeypatch.setattr(tool, "rest_get_json", lambda path, what: {"release": newest + 2})
    monkeypatch.setattr(tool, "PAUSE_SECONDS", 0.0)
    repository = tmp_path / "repository"
    repository.mkdir()
    arguments = ["--repository", str(repository), "--out", str(tmp_path / "out"), "--check"]
    assert tool.main(arguments) == 0
    assert asked == [tool.ENS_RELEASE_URL.format(release=r) for r in (newest + 2, newest + 1, newest)] + [
        tool.ARCHIVE_LIST_URL
    ]
    kept = sorted(path.name for path in (repository / tool.KEPT).iterdir())
    today = tool.datetime.date.today().isoformat()
    assert kept == [f"archive_list_{today}.address", f"archive_list_{today}.html", _shipped_dump()]
    made = json.loads((tmp_path / "out" / tool.TABLE_NAME).read_text(encoding="utf-8"))
    assert made["sources"]["archive_list"]["address"] == "https://archive.example/assembly.html"
    assert made["retrieved"] == today
    asked.clear()
    assert tool.main([*arguments[:-1], "--dump-release", str(newest)]) == 0
    assert asked == []  # read from what was kept


def test_make_release_dates_takes_the_archive_sites_the_archive_list_links(tmp_path):
    """A site is the archive list's link, in lower case with https.

    Where the dump's flag of a site online differs, the archive list is taken and the difference recorded. Fails if a
    retired site is kept, or a site linked is lost.
    """
    tool = load_tool("make_release_dates")
    page = tool.read_file(RELEASE_DATES / "archive_list.html.xz").decode("utf-8")
    assert '<a href="http://May2015.archive.ensembl.org">May 2015</a><br />v80' in page
    damaged = tmp_path / "archive_list.html"
    damaged.write_text(
        page.replace('<a href="http://May2015.archive.ensembl.org">May 2015</a><br />v80', "May 2015<br />v80"),
        encoding="utf-8",
    )
    assert tool.main(_release_dates(tmp_path, archive_list=damaged)) == 0
    made = json.loads((tmp_path / "out" / tool.TABLE_NAME).read_text(encoding="utf-8"))
    rows = {row["release"]: row for row in made["releases"]}
    assert rows[80]["archive"] is None and rows[105]["archive"] == "https://dec2021.archive.ensembl.org"
    assert {
        "release": 80,
        "about": "archive",
        "ens_release": "https://may2015.archive.ensembl.org",
        "archive_list": None,
        "taken": "archive_list",
    } in made["disagreements"]
