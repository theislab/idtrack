"""The command line (``idtrack``, ``python -m idtrack``): its help and its five commands on a real graph."""

import argparse
import json
import logging

import pytest

import idtrack
import idtrack.__main__ as idtrack_main
from idtrack.build.database_manager import DatabaseManager
from idtrack.releases import release_dates
from tests._real_tables import SNAPSHOT, tables_path

PIG = "sus_scrofa"
needs_pig_tables = pytest.mark.skipif(not tables_path(PIG).is_file(), reason="the cut pig tables are not available")


@pytest.fixture(autouse=True)
def _package_logger_restored():
    """Leave the package logger as each test found it (``idtrack build`` configures it, as a program does)."""
    package = logging.getLogger("idtrack")
    level, handlers = package.level, list(package.handlers)
    yield
    package.setLevel(level)
    package.handlers[:] = handlers


def test_package_exports_resolve() -> None:
    """Every exported name resolves, and the version comes from the installed metadata (or says it is unknown)."""
    import importlib.util

    extra = importlib.util.find_spec("anndata") is not None and importlib.util.find_spec("scipy") is not None
    for name in idtrack.__all__:
        assert getattr(idtrack, name) is not None, name
    assert "HarmonizeFeatures" not in idtrack.__all__  # it needs the extra: by name only
    if extra:
        assert idtrack.HarmonizeFeatures is not None
    else:
        with pytest.raises(ImportError, match="idtrack\\[harmonize\\]"):
            idtrack.HarmonizeFeatures
    assert idtrack.__version__ == "unknown" or idtrack.__version__[0].isdigit()


def test_without_a_command_the_help_says_what_the_program_does_and_how_to_start(capsys) -> None:
    """``idtrack`` alone prints the help: what it does, every command and the first commands to run."""
    assert idtrack_main.main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("usage: idtrack")
    words = " ".join(out.split())  # argparse wraps the help's lines
    assert "IDTrack converts gene identifiers" in words
    assert "(`idtrack fetch human`; or build one" in words and "(`idtrack <command> --help`)" in words
    for command in idtrack_main._COMMANDS:
        assert f"    {command} " in out
    assert "how to start:" in out and "idtrack fetch human" in out and "idtrack convert human " in out


def test_no_help_and_no_exit_status_says_a_command_is_not_offered(capsys) -> None:
    """Every command of the parser is a command of this version: no help, exit status or docstring says otherwise.

    Fails if a word of a command "not offered yet" survives in the module's text, an exit status or a command's help.
    """
    texts = [idtrack_main.__doc__ or "", *idtrack_main.EXIT_STATUSES.values()]
    for command in idtrack_main._COMMANDS:
        with pytest.raises(SystemExit):
            idtrack_main.main([command, "--help"])
        texts.append(capsys.readouterr().out)
    assert not [text for text in texts if "not offer" in " ".join(text.split())]
    assert not hasattr(idtrack_main, "_needs") and not hasattr(idtrack_main, "_NotOffered")


def test_the_help_of_each_report_lists_its_classes_and_the_values_of_its_release_options(capsys) -> None:
    """``join``, ``crosswalk`` and ``vocab`` list every class of their report; their release options list ``none``.

    Fails if a class of :py:data:`idtrack.results.REPORT_CLASSES` (``error`` among them) is left out of a report's help,
    or if a release option that accepts ``none`` does not say so.
    """
    from idtrack.results import REPORT_CLASSES

    for command in ("join", "crosswalk", "vocab"):
        with pytest.raises(SystemExit):
            idtrack_main.main([command, "--help"])
        words = " ".join(capsys.readouterr().out.split())
        assert f"({', '.join(REPORT_CLASSES[command])})" in words, command
        if command != "crosswalk":
            assert "infer (dated from its own identifiers; the default) or none (no release)" in words, command


def test_version_flag_prints_the_version(capsys) -> None:
    """``--version`` prints the version and exits with status 0."""
    with pytest.raises(SystemExit) as exc_info:
        idtrack_main.main(["--version"])
    assert exc_info.value.code == 0
    assert capsys.readouterr().out == f"idtrack {idtrack.__version__}\n"


def test_an_unknown_command_exits_with_status_2(capsys) -> None:
    """A command line that cannot be parsed is argparse's error (status 2)."""
    with pytest.raises(SystemExit) as exc_info:
        idtrack_main.main(["somearg"])
    assert exc_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_an_error_of_idtrack_is_printed_with_status_1(tmp_path, capsys) -> None:
    """A missing graph file is idtrack's error: one line on standard error, status 1, no traceback."""
    assert idtrack_main.main(["info", str(tmp_path / "graph.npz")]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("idtrack: error: No graph file") and "Traceback" not in captured.err


def test_build_resolves_the_organism_and_makes_the_repository(tmp_path, monkeypatch, capsys) -> None:
    """``idtrack build`` reads a short name offline, makes the folder and calls the API's build with the arguments."""
    calls = []

    class Built:
        def describe(self):
            return type("D", (), {"organism": PIG, "releases": (56, 115)})()

    def build(organism, snapshot_release, local_repository, *, first_release=None, rebuild=False):
        calls.append((organism, snapshot_release, local_repository, first_release, rebuild))
        path = idtrack.API.graph_path(organism, snapshot_release, local_repository, first_release=first_release)
        with open(path, "wb") as handle:
            handle.write(b"x" * 1000)
        return Built()

    monkeypatch.setattr(idtrack.API, "build", staticmethod(build))
    repository = tmp_path / "new" / "repository"
    assert idtrack_main.main(["build", "pig", "115", "-r", str(repository), "--first-release", "60", "-q"]) == 0
    assert calls == [(PIG, 115, str(repository), 60, False)]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == idtrack.API.graph_path(PIG, 115, str(repository), first_release=60)
    assert out[1].startswith("sus_scrofa, releases 56 to 115, 0.0 MB")


def test_build_refuses_an_organism_it_does_not_know(tmp_path, capsys) -> None:
    """An unknown organism is refused before anything is made or downloaded."""
    assert idtrack_main.main(["build", "zebra", "115", "-r", str(tmp_path / "r")]) == 1
    assert "names no organism" in capsys.readouterr().err
    assert not (tmp_path / "r").exists()


@pytest.fixture
def pig_graph(real_world) -> str:
    """The file of the graph of pig, built from its cut tables."""
    world = real_world(PIG)
    return idtrack.API.graph_path(PIG, SNAPSHOT, world.repository)


@needs_pig_tables
def test_info_shows_what_the_graph_holds(pig_graph, capsys) -> None:
    """``idtrack info`` prints the description; with ``--json`` it is the API's description as JSON.

    Its line of releases names the month Ensembl published the first and the last.
    """
    described = idtrack.API.load(pig_graph).describe()
    assert idtrack_main.main(["info", pig_graph]) == 0
    out = capsys.readouterr().out
    first, last = (release_dates()[described.releases[i]] for i in (0, -1))
    assert out.startswith(
        f"organism: {PIG}\nreleases: {first.release} ({first.text}) to {last.release} ({last.text}), "
        f"snapshot {described.snapshot_release}\n"
    )
    assert f"content digest: {described.content_digest}" in out
    assert idtrack_main.main(["info", pig_graph, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == described.to_dict()


@needs_pig_tables
def test_convert_writes_the_standard_columns_after_the_provenance(pig_graph, tmp_path, capsys) -> None:
    """``idtrack convert`` writes what ``convert_many`` gives, as the standard columns after the provenance.

    For identifiers of the arguments and of a file; the comment lines hold the command line; JSON holds every result.
    """
    from idtrack import output

    api = idtrack.API.load(pig_graph)
    gene = next(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)
    listing = tmp_path / "ids.txt"
    listing.write_text("  NOT_A_GENE  \n\n")
    argv = ["convert", pig_graph, gene, "-f", str(listing), "--all"]
    assert idtrack_main.main(argv) == 0
    lines = capsys.readouterr().out.splitlines()
    expected = api.convert_many([gene, "NOT_A_GENE"])
    symbols = output.authority_symbols(api, expected, "all")
    assert lines[0] == f"# IDTrack {idtrack.__version__}"
    assert lines[2] == "# command idtrack " + " ".join(argv)
    assert json.loads(lines[3][len("# options ") :])["strategy"] == "all"
    header = lines.index("\t".join(idtrack.results.STANDARD_COLUMNS))
    assert lines[header + 1 :] == [
        "\t".join(str(values[c]) for c in idtrack.results.STANDARD_COLUMNS)
        for values in output.rows(expected, symbols, "all")
    ]
    assert lines[-1].startswith("NOT_A_GENE\t\t\t\tnot_found\t")
    out = tmp_path / "out.json"
    assert idtrack_main.main(["convert", pig_graph, gene, "--format", "json", "-o", str(out)]) == 0
    assert output.read_json(str(out)) == api.convert_many([gene])
    assert idtrack_main.main(["convert", pig_graph, gene, "--format", "xlsx"]) == 1
    assert "give --out" in capsys.readouterr().err
    assert idtrack_main.main(["convert", pig_graph, gene, "--explain"]) == 1
    assert "--format json" in capsys.readouterr().err


@needs_pig_tables
def test_a_gene_without_an_id_in_the_database_asked_has_an_empty_target(pig_graph, capsys) -> None:
    """``no_target``: the column ``target`` is empty and ``gene`` holds the gene (never a gene id as the target)."""
    api = idtrack.API.load(pig_graph)
    genes = sorted(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)
    assert idtrack_main.main(["convert", pig_graph, *genes, "--to-database", "VGNC Symbol"]) == 0
    rows = [line.split("\t") for line in capsys.readouterr().out.splitlines() if not line.startswith("#")]
    columns = rows[0]
    no_target = [dict(zip(columns, row)) for row in rows[1:] if row[columns.index("status")] == "no_target"]
    assert no_target, "the test needs a gene without a VGNC symbol"
    assert all(row["target"] == "" and row["gene"].startswith("ENSSSCG") for row in no_target)


@needs_pig_tables
def test_a_10x_feature_file_is_read_by_its_columns(pig_graph, tmp_path, capsys) -> None:
    """The gene ids of a 10x feature file are converted: its lines are never one identifier each.

    Its symbols are beside them, and the rows of another feature type are set apart, not converted.
    """
    api = idtrack.API.load(pig_graph)
    genes = sorted(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)[:20]
    features = tmp_path / "features.tsv.gz"
    lines = [f"{gene}\tNAME{i}\tGene Expression" for i, gene in enumerate(genes)] + [
        "CD3\tCD3_TotalSeqB\tAntibody Capture"
    ]
    import gzip

    features.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode()))
    assert idtrack_main.main(["convert", pig_graph, "-f", str(features)]) == 0
    captured = capsys.readouterr()
    rows = [line.split("\t") for line in captured.out.splitlines() if not line.startswith("#")][1:]
    assert [row[0] for row in rows] == genes
    assert all(row[4] != "not_found" for row in rows) and any(row[4] == "converted" for row in rows)
    assert "1 rows set apart" in captured.err and "a 10x feature file" in captured.err
    assert "10x feature type 'Antibody Capture'" not in captured.out  # set apart rows are no rows of the table
    plain = tmp_path / "genes.tsv"  # 10x's first form: two columns, no feature type
    plain.write_text("".join(f"{gene}\tNAME{i}\n" for i, gene in enumerate(genes)))
    assert idtrack_main.main(["convert", pig_graph, "-f", str(plain), "--column", "1"]) == 0
    assert [line.split("\t")[0] for line in capsys.readouterr().out.splitlines() if not line.startswith("#")][
        1:
    ] == genes


@needs_pig_tables
def test_a_file_of_which_too_little_is_found_exits_with_status_3(pig_graph, tmp_path, capsys) -> None:
    """The input was read but almost nothing was found: exit status 3.

    The table is written, and the message says how the file was read.
    """
    names = tmp_path / "names.csv"
    names.write_text("symbol,logFC\nNOT_A_GENE_1,1.5\nNOT_A_GENE_2,-0.5\n")
    assert idtrack_main.main(["convert", pig_graph, "-f", str(names)]) == 3
    captured = capsys.readouterr()
    assert "0 of 2 distinct identifiers were found" in captured.err
    assert "names.csv; comma, 2 columns, a header; names in column 'symbol' (2 distinct)" in captured.err
    assert captured.out.splitlines()[-1].startswith("NOT_A_GENE_2\t")
    assert idtrack_main.main(["convert", pig_graph, "-f", str(names), "--min-found", "0"]) == 0
    capsys.readouterr()
    assert idtrack_main.main(["convert", pig_graph, "-f", str(names), "--column", "nope"]) == 1
    assert "`column`='nope' is not a column of the list" in capsys.readouterr().err


def test_a_pipelines_conditions_give_status_4(capsys) -> None:
    """``--fail-on-tie`` with a tie, ``--max-unresolved`` exceeded: status 4; too little found comes first (3)."""
    from types import SimpleNamespace

    def table(*statuses):
        return [SimpleNamespace(query_id=f"q{i}", status=s, error=None) for i, s in enumerate(statuses)]

    def args(**kwargs):
        return argparse.Namespace(**{"min_found": 0.5, "fail_on_tie": False, "max_unresolved": None, **kwargs})

    assert idtrack_main._convert_status(args(), table("converted", "tie", "unresolved"), None) == 0
    assert idtrack_main._convert_status(args(fail_on_tie=True), table("converted", "tie"), None) == 4
    assert "1 rows are ties" in capsys.readouterr().err
    assert idtrack_main._convert_status(args(max_unresolved=0), table("converted", "unresolved"), None) == 4
    assert idtrack_main._convert_status(args(max_unresolved=1), table("converted", "unresolved"), None) == 0
    assert idtrack_main._convert_status(args(fail_on_tie=True), table("not_found", "not_found", "tie"), None) == 3


def test_a_file_is_read_by_the_lists_module(tmp_path, monkeypatch) -> None:
    """``-f`` reads a file as :py:func:`idtrack.read_gene_list` reads it, and ``-`` reads standard input so.

    Fails if the command keeps a reader of its own, or reads standard input one line per identifier.
    """
    import io

    listing = tmp_path / "genes.tsv"
    listing.write_text("ENSG00000243485\tMIR1302-2HG\nENSG00000237613\tFAM138A\n")
    assert idtrack_main._gene_list(str(listing), None) == idtrack.read_gene_list(listing)
    monkeypatch.setattr("sys.stdin", io.TextIOWrapper(io.BytesIO(listing.read_bytes())))
    read = idtrack_main._gene_list("-", None)
    assert read.identifiers == ("ENSG00000243485", "ENSG00000237613") and read.symbols == ("MIR1302-2HG", "FAM138A")
    assert read.source.startswith("standard input; tab, 2 columns")


@needs_pig_tables
def test_date_prints_the_dating_of_a_list_after_its_provenance(pig_graph, tmp_path, capsys) -> None:
    """``idtrack date`` prints each field of the dating, or JSON; nothing found is status 3.

    Fails if the command is not wired to the dating, or a list found nowhere exits as if it were dated.
    """
    api = idtrack.API.load(pig_graph)
    genes = sorted(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)[:30]
    listing = tmp_path / "genes.txt"
    listing.write_text("".join(f"{gene}\n" for gene in genes))
    dated = api.date_list(idtrack.read_gene_list(listing))
    assert idtrack_main.main(["date", pig_graph, str(listing)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("# IDTrack ") and any(line.startswith("# command idtrack date ") for line in out)
    fields = dict(line.split("\t", 1) for line in out if not line.startswith("#"))
    assert fields.pop("field") == "value"
    assert fields == dict(idtrack.dating.date_rows(dated))
    assert idtrack_main.main(["date", pig_graph, str(listing), "--format", "json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dating"] == dated.to_dict() and printed["list"]["kind"] == "plain"
    nothing = tmp_path / "nothing.txt"
    nothing.write_text("NOT_A_GENE_1\nNOT_A_GENE_2\n")
    assert idtrack_main.main(["date", pig_graph, str(nothing)]) == 3
    assert "cannot tell when it was written" in capsys.readouterr().err


@needs_pig_tables
def test_convert_reads_at_a_range_at_the_list_s_date_or_at_a_year(pig_graph, tmp_path, capsys) -> None:
    """``--from-release 100-101``, ``--from-release infer`` and ``--from-year`` read the list where they say.

    Fails if the range is read as one release, the file is dated by its converted column alone, or the year is
    ignored.
    """
    api = idtrack.API.load(pig_graph)
    genes = sorted(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)[:10]
    listing = tmp_path / "genes.txt"
    listing.write_text("".join(f"{gene}\n" for gene in genes))

    def table(*options: str) -> tuple[list[list[str]], dict]:
        assert idtrack_main.main(["convert", pig_graph, "-f", str(listing), *options, "--min-found", "0"]) == 0
        lines = capsys.readouterr().out.splitlines()
        header = json.loads(next(line for line in lines if line.startswith("# options "))[len("# options ") :])
        return [line.split("\t") for line in lines if not line.startswith("#")][1:], header

    rows, options = table("--from-release", f"{SNAPSHOT - 1}-{SNAPSHOT}")
    assert options["from_release"] == f"{SNAPSHOT - 1}-{SNAPSHOT}"
    dated = api.date_list(idtrack.read_gene_list(listing))
    rows, options = table("--from-release", "infer")
    assert options["from_release"] == "infer" and options["read_at"] == str(dated.range)
    assert options["dating"] == dated.sentence
    snapshot = idtrack.releases.release_date(SNAPSHOT)
    assert snapshot is not None
    year = snapshot.year
    rows, options = table("--from-year", str(year))
    written = api.date_list(idtrack.read_gene_list(listing), written=str(year))
    assert options["written"] == str(year) and options["read_at"] == str(written.range)
    both = ["convert", pig_graph, "-f", str(listing), "--from-release", "100", "--from-year", "2014"]
    assert idtrack_main.main(both) == 1
    assert "--from-year is the reading time" in capsys.readouterr().err


def test_releases_in_use_for_a_year(capsys) -> None:
    """``idtrack releases --year`` prints the releases in use for a list written then, and JSON.

    Fails if the year is ignored or the lag is left unsaid.
    """
    span = idtrack.releases.in_use(2014)
    assert idtrack_main.main(["releases", "--year", "2014"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"# releases in use for a list written in 2014: {span}")
    assert lines[1] == "release\tpublished" and [int(line.split("\t")[0]) for line in lines[2:]] == list(span)
    assert idtrack_main.main(["releases", "--year", "2014", "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["in_use"] == str(span) and [row["release"] for row in printed["releases"]] == list(span)


@needs_pig_tables
def test_convert_refuses_bad_arguments_and_no_identifiers(pig_graph, capsys) -> None:
    """An unknown database is idtrack's error (status 1); so is a call without identifiers."""
    assert idtrack_main.main(["convert", pig_graph, "TP53", "--to-database", "no such database"]) == 1
    assert "is not a database of this graph" in capsys.readouterr().err
    assert idtrack_main.main(["convert", pig_graph]) == 1
    assert "no identifiers" in capsys.readouterr().err


@needs_pig_tables
def test_verify_recomputes_the_content_digest(pig_graph, monkeypatch, capsys) -> None:
    """The content of a graph file gives the digest it records; a file whose content differs is not verified."""
    assert idtrack_main.main(["verify", pig_graph]) == 0
    out = capsys.readouterr().out
    assert "content digest: ok" in out and out.endswith("verified\n")

    import idtrack.build.builder

    monkeypatch.setattr(idtrack.build.builder, "_content_digest", lambda store, schemes: "0" * 64)
    assert idtrack_main.main(["verify", pig_graph]) == 1
    out = capsys.readouterr().out
    assert "content digest: DIFFERS" in out and out.endswith("NOT verified\n")


@needs_pig_tables
def test_verify_finds_the_evidence_of_conversions_again(pig_graph, tmp_path, capsys) -> None:
    """With ``--results`` every row of evidence of a JSON file of conversions is found again in the graph.

    Every gene id of the graph read at the first release, converted to the snapshot; a row whose event's score was
    changed in the file is not found again, and the file is then not verified.
    """
    api = idtrack.API.load(pig_graph)
    first = api.graph.record.first_release
    genes = sorted(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)
    out = tmp_path / "results.json"
    argv = ["convert", pig_graph, *genes, "--from-release", str(first), "--format", "json", "-o", str(out)]
    assert idtrack_main.main(argv) == 0
    capsys.readouterr()
    assert idtrack_main.main(["verify", pig_graph, "--results", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"evidence: holds ({len(genes)} results" in printed and printed.endswith("verified\n")

    document = json.loads(out.read_text())
    changed = next(
        (r, row) for r in document["results"] for row in r["evidence"] if row["kind"] == "gene_record" and row["events"]
    )
    changed[1]["events"][0][4] = 0.123456
    out.write_text(json.dumps(document))
    assert idtrack_main.main(["verify", pig_graph, "--results", str(out)]) == 1
    printed = capsys.readouterr().out
    assert f"evidence of {changed[0]['query_id']}: gene_record" in printed and "DOES NOT HOLD" in printed
    assert printed.endswith("NOT verified\n")


@needs_pig_tables
def test_verify_with_the_tables_runs_the_self_tests(real_world, pig_graph, monkeypatch, capsys) -> None:
    """With ``--tables`` every self-test runs against the graph's tables, and they all hold on the pig graph."""
    world = real_world(PIG)
    world.tables.install(monkeypatch, world.repository)
    monkeypatch.setattr(DatabaseManager, "_core_db_index_cache", {})
    assert idtrack_main.main(["verify", pig_graph, "--tables", world.repository]) == 0
    out = capsys.readouterr().out
    for name in idtrack_main.SELF_CHECKS:
        assert f"{name}: holds" in out
    assert out.endswith("verified\n")
    assert idtrack_main.main(["verify", pig_graph, "--tables", world.repository + "_missing"]) == 1
    assert "is not a folder" in capsys.readouterr().err


def test_releases_lists_the_table_without_a_graph(capsys) -> None:
    """``idtrack releases`` prints every release of the table and its month; ``--json`` the dates as data."""
    dates = release_dates()
    assert idtrack_main.main(["releases"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "release\tpublished"
    assert lines[1:] == [f"{release}\t{date.text}" for release, date in dates.items()]
    assert "67\tMay 2012" in lines
    assert idtrack_main.main(["releases", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [date.to_dict() for date in dates.values()]


@needs_pig_tables
def test_releases_of_a_graph_name_the_assembly_that_serves_each(pig_graph, capsys) -> None:
    """With a graph file: its releases, each month and the assembly that serves it; ``--json`` the same as data."""
    api = idtrack.API.load(pig_graph)
    serving, dates = api.describe().serving_assembly, release_dates()
    assert idtrack_main.main(["releases", pig_graph]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "release\tpublished\tassembly"
    assert lines[1:] == [f"{r}\t{dates[r].text}\t{serving[str(r)]}" for r in api.releases()]
    assert idtrack_main.main(["releases", pig_graph, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {"release": r, "date": dates[r].to_dict(), "assembly": serving[str(r)]} for r in api.releases()
    ]


@needs_pig_tables
def test_a_release_without_a_date_is_written_alone(pig_graph, monkeypatch, capsys) -> None:
    """Where the table states no date, ``idtrack info`` writes the release alone and ``releases`` an empty month."""
    import idtrack.releases

    monkeypatch.setattr(idtrack.releases, "release_date", lambda release: None)
    monkeypatch.setattr(idtrack.api, "release_date", lambda release: None)
    described = idtrack.API.load(pig_graph).describe()
    assert idtrack_main.main(["info", pig_graph]) == 0
    assert f"\nreleases: {described.releases[0]} to {described.releases[-1]}, snapshot" in capsys.readouterr().out
    assert idtrack_main.main(["releases", pig_graph]) == 0
    assert capsys.readouterr().out.splitlines()[1].split("\t")[1] == ""
    assert idtrack_main.main(["releases", pig_graph, "--json"]) == 0
    assert all(row["date"] is None for row in json.loads(capsys.readouterr().out))


# ----------------------------------------------------------------------------------------------------------------------
# Graphs by name: fetch, graphs, and a name in every command

from tests.unit.test_catalogue import needs_tools, released  # noqa: E402, F401 - the fixture of a released graph


@needs_pig_tables
@needs_tools
def test_fetch_puts_a_released_graph_into_the_repository_and_graphs_lists_it(released, capsys) -> None:  # noqa: F811
    """``idtrack fetch pig --from <mirror>`` fetches, checks the digest and prints it.

    ``graphs`` shows the graph present, and every command takes its name.
    """
    entry = released.entry
    assert idtrack_main.main(["graphs"]) == 0
    assert capsys.readouterr().out.splitlines()[1].endswith("\tabsent")
    assert idtrack_main.main(["fetch", "pig", "--from", str(released.mirror)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(str(released.repository / entry.file) + "\t") and "(the published file)" in out[0]
    assert out[1] == f"content digest: ok ({entry.digest})"
    assert idtrack_main.main(["fetch", "--digest", entry.digest[:12]]) == 0
    assert "already in the repository" in capsys.readouterr().out
    assert idtrack_main.main(["graphs"]) == 0
    assert capsys.readouterr().out.splitlines()[1] == (
        f"{entry.name}\t{entry.first_release}-{entry.snapshot_release}\t{entry.graph_format}\t{entry.digest[:12]}\t"
        f"{entry.size / 1e6:.1f} MB\tpresent"
    )
    assert idtrack_main.main(["graphs", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["digest"] == entry.digest
    assert idtrack_main.main(["info", "pig"]) == 0
    assert f"content digest: {entry.digest}" in capsys.readouterr().out
    assert idtrack_main.main(["verify", "pig"]) == 0
    assert f"released graph: {entry.name} of this version's catalogue" in capsys.readouterr().out
    assert idtrack_main.main(["convert", entry.digest[:12], "NOT_A_GENE", "--min-found", "0"]) == 0
    assert f"digest {entry.digest}" in capsys.readouterr().out


@needs_pig_tables
@needs_tools
def test_fetch_takes_one_graph_and_says_what_is_missing(released, capsys) -> None:  # noqa: F811
    """One of a name, a digest or ``--all``; a graph not in the repository names the command that fetches it."""
    assert idtrack_main.main(["fetch"]) == 1
    assert "name one graph" in capsys.readouterr().err
    assert idtrack_main.main(["fetch", "pig@114"]) == 1
    assert "lists no released graph of sus_scrofa at 114" in capsys.readouterr().err
    assert idtrack_main.main(["info", "pig"]) == 1
    assert f"fetch it with `idtrack fetch sus_scrofa@{SNAPSHOT}`" in capsys.readouterr().err
    assert idtrack_main.main(["fetch", "--all", "--from", str(released.mirror)]) == 0
    assert "content digest: ok" in capsys.readouterr().out


@needs_pig_tables
def test_harmonize_merges_datasets_into_one_file(pig_graph, tmp_path, capsys) -> None:
    """``idtrack harmonize`` converts each dataset's features and writes the merged ``.h5ad``."""
    ad = pytest.importorskip("anndata")
    import numpy as np
    import pandas as pd

    api = idtrack.API.load(pig_graph)
    genes = sorted(node for node in api.graph.nodes if api.graph.node_type(node) == idtrack.ids.BASE_GENE)[:6]
    paths = []
    for name, features in (("first", genes[:4]), ("second", genes[2:])):
        path = tmp_path / f"{name}.h5ad"
        ad.AnnData(X=np.ones((2, len(features)), dtype=np.float32), var=pd.DataFrame(index=features)).write_h5ad(path)
        paths.append(str(path))
    out = tmp_path / "merged.h5ad"
    argv = [
        "harmonize",
        pig_graph,
        *paths,
        "--out",
        str(out),
        "--cache",
        str(tmp_path / "cache"),
        "--to-database",
        "base_ensembl_gene",
    ]
    assert idtrack_main.main(argv) == 0
    assert capsys.readouterr().out == f"{out}\t4 cells\t6 features\t2 datasets\n"
    merged = ad.read_h5ad(out)
    assert merged.n_obs == 4 and set(merged.var["idtrack_status_first"].dropna()) == {"converted"}
    assert merged.varm["idtrack_measured"].sum(axis=0).tolist() == [4, 4]
    readings = {name: merged.uns["idtrack"]["datasets"][name]["from_release"] for name in ("first", "second")}
    assert readings == {"first": "infer", "second": "infer"}  # each dataset dated from its own features
    report = tmp_path / "report.tsv"
    given = [*argv, "--from-release", "first=100", "--from-year", "second=2020", "--take-transcript-holder"]
    assert idtrack_main.main([*given, "--report", str(report), "--counts", "X"]) == 0
    capsys.readouterr()
    merged = ad.read_h5ad(out)
    datasets = merged.uns["idtrack"]["datasets"]
    assert (datasets["first"]["from_release"], datasets["second"]["from_release"]) == ("100", "2020")
    assert merged.uns["idtrack"]["options"]["take_transcript_holder"] is True
    lines = report.read_text().splitlines()
    assert lines[0].startswith("# IDTrack ") and any(line.startswith("# command idtrack harmonize") for line in lines)
    table = pd.read_csv(report, sep="\t", comment="#")
    assert list(table.columns) == ["dataset", "section", "value", "features", "counts"]
    every = table[table["dataset"].isna()].set_index(["section", "value"])
    assert every.loc[("status", "converted"), "features"] == 8 and every.loc[("status", "converted"), "counts"] == 16
    assert idtrack_main.main([*argv, "--from-release", "third=100"]) == 1
    assert "is not NAME=RELEASE of a dataset" in capsys.readouterr().err
    assert idtrack_main.main([*argv, "--from-release", "first=soon"]) == 1
    assert "no release and no range" in capsys.readouterr().err
