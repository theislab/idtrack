"""The records of the databases whose identifiers IDTrack reads: their files, the cuts, the table of a graph, its look-up.

The graphs of pig and human are built from the cut tables of ``tests/data/real`` with the cut files of
``tests/data/real/authority`` (made by ``tools/make_authority_sources.py --genes``: the rows of the sources that name
the genes of the cut tables, and the first five rows of every file). Every row of their table is checked against the
cut files by a second reading here, written apart from the build's readers; the answers of the graphs with and without
the table are compared; and a second build gives the same digest.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import idtrack
from idtrack import ids
from idtrack.build import authority
from idtrack.build.builder import GraphMaker, _content_digest
from idtrack.errors import (
    BuildError,
    GraphFileError,
    GraphMismatchError,
    IntegrityError,
    InvalidArgumentError,
    UnknownIdentifierError,
)
from idtrack.graph import AuthorityLink, TheGraph
from idtrack.graph.graph import _EVIDENCE_MEMBERS
from idtrack.results import AUTHORITY_RELATIONS
from tests._real_tables import SNAPSHOT, RealWorld, read_truth

DATA = Path(__file__).resolve().parents[1] / "data" / "real" / "authority"
MANIFEST = str(DATA / "authority_sources.json")
ORGANISMS = ("sus_scrofa", "homo_sapiens")


@pytest.fixture(scope="session")
def authority_world(tmp_path_factory):
    """Return ``get(organism)``: the graph of the cut tables built with the cut files of the authorities, once."""
    worlds: dict[str, RealWorld] = {}

    def get(organism: str) -> RealWorld:
        if organism not in worlds:
            worlds[organism] = RealWorld(organism, tmp_path_factory.mktemp(f"authority_{organism}"), MANIFEST)
        return worlds[organism]

    return get


# ---------------------------------------------------------------------------------------------- a second reading


def _frame(path: Path, header: bool = True) -> pd.DataFrame:
    return pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, header=0 if header else None, compression="gzip",
        quoting=3,
    )  # fmt: skip


def _list(cell: str, separator: str = "|") -> list[str]:
    cell = cell.strip().strip('"')
    return [x.strip() for x in cell.split(separator) if x.strip() and x.strip() != "-"]


def _yyyymmdd(text: str) -> int | None:
    text = text.strip()
    return int(text.replace("-", "")) if len(text.replace("-", "")) == 8 and text.replace("-", "").isdigit() else None


def _accession_rows(path: Path) -> list[list[str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        lines = handle.read().splitlines()
    start = next(i for i, line in enumerate(lines) if line.strip().startswith("____")) + 1
    return [line.split() for line in lines[start:] if line.strip() and not line.startswith("---")]


def second_reading(entry: dict) -> list[tuple[str, str | None, str, int]]:
    """Return ``(node, named, relation, date)`` of one cut file, read with pandas and the rules as the docs state them."""
    path = DATA / entry["file"]
    day = int(entry["date"].replace("-", ""))
    kind = entry["kind"]
    found: list[tuple[str, str | None, str, int]] = []
    if kind == "committee_set":
        for row in _frame(path).to_dict("records"):
            record = row[next(iter(row))]
            changed = _yyyymmdd(row["date_symbol_changed"])
            found.append((row["symbol"], record, "approved_symbol",
                          changed or _yyyymmdd(row["date_approved_reserved"]) or day))  # fmt: skip
            found += [(s, record, "previous_symbol", changed or day) for s in _list(row["prev_symbol"])]
            found += [(s, record, "alias", day) for s in _list(row["alias_symbol"])]
            found += [(record, g, "pairs_with_ensembl", day) for g in _list(row["ensembl_gene_id"])]
    elif kind == "committee_withdrawn":
        frame = _frame(path)
        id_column = next(c for c in frame.columns if c.endswith("_ID") and c != "TAXON_ID")
        merged = next(c for c in frame.columns if c.startswith("MERGED_INTO_REPORT"))
        for row in frame.to_dict("records"):
            record = row[id_column]
            found.append((row["WITHDRAWN_SYMBOL"], record, "approved_symbol", day))
            if row["STATUS"] == "Entry Withdrawn":
                found.append((record, None, "withdrawn", day))
            else:
                into = [r.split("|")[0] for r in _list(row[merged], ",")]
                found += [(record, r, "merged_into" if len(into) == 1 else "split_into", day) for r in into]
    elif kind == "ncbi_gene_info":
        for row in _frame(path).to_dict("records"):
            found.append((row["Symbol"], row["GeneID"], "approved_symbol", day))
            found += [(s, row["GeneID"], "alias", day) for s in _list(row["Synonyms"])]
    elif kind == "ncbi_gene_history":
        for row in _frame(path).to_dict("records"):
            date = _yyyymmdd(row["Discontinue_Date"]) or day
            if row["GeneID"] == "-":
                found.append((row["Discontinued_GeneID"], None, "discontinued", date))
            else:
                found.append((row["Discontinued_GeneID"], row["GeneID"], "replaced_by", date))
    elif kind == "ncbi_gene2ensembl":
        pairs = {
            (row["GeneID"], row["Ensembl_gene_identifier"].split(".")[0]) for row in _frame(path).to_dict("records")
        }
        found += [(gene, ensembl, "pairs_with_ensembl", day) for gene, ensembl in sorted(pairs)]  # one pair per gene
    elif kind == "uniprot_secondary":
        found += [(a, b, "secondary_of", day) for a, b in _accession_rows(path)]
    elif kind == "uniprot_deleted":
        found += [(a, None, "deleted", day) for (a,) in _accession_rows(path)]
    else:
        raise AssertionError(f"no second reading of {kind}")
    return found


def expected_table(graph: TheGraph, organism: str) -> set[tuple[str, str | None, str, str, int]]:
    """Return the table the graph must hold, by node names: the second reading, by the rules of one node per string."""
    store = graph._frozen()
    base = ids.BASE_GENE
    lower: dict[str, str] = {}
    ensembl: set[str] = set()
    for name, code in zip(store.names, store.ntype.tolist()):
        if store.node_types[code] == ids.EXTERNAL:
            lower[name.lower()] = name
        else:
            ensembl.add(name.lower())
    best: dict[tuple, int] = {}
    with open(MANIFEST, encoding="utf-8") as handle:
        files = [f for f in json.load(handle)["files"] if f["organism"] == organism]
    for entry in files:
        for node, named, relation, date in second_reading(entry):
            if node.lower() in ensembl:
                continue
            src = lower[node.lower()]
            if relation == "pairs_with_ensembl":
                if named not in store.index or store.node_types[store.ntype[store.index[named]]] != base:
                    continue
                dst = named
            elif named is None:
                dst = None
            elif named.lower() in ensembl:
                continue
            else:
                dst = lower[named.lower()]
            key = (src, dst, entry["source"], relation)
            best[key] = min(date, best.get(key, date))
    return {(*key, date) for key, date in best.items()}


def table_of(graph: TheGraph) -> set[tuple[str, str | None, str, str, int]]:
    """Return the graph's table by node names."""
    store = graph._frozen()
    table = store.authority
    relations = list(AUTHORITY_RELATIONS)
    return {
        (
            store.names[int(table.src[j])],
            None if int(table.dst[j]) < 0 else store.names[int(table.dst[j])],
            table.sources[int(table.source[j])],
            relations[int(table.relation[j])],
            int(table.date[j]),
        )
        for j in range(len(table))
    }


# ---------------------------------------------------------------------------------------------- the built graphs


@pytest.mark.parametrize("organism", ORGANISMS)
def test_every_row_of_the_table_is_a_statement_of_the_files(organism, authority_world):
    """The table is the second reading of the cut files, row for row; each relation of the organism's files occurs.

    Fails if a reader drops or invents a statement, gets a direction, a date or a source wrong, keeps a statement about
    an Ensembl id, or ends a pair anywhere but on the base gene node of its stable id.
    """
    graph = authority_world(organism).api.graph
    held = table_of(graph)
    assert held == expected_table(graph, organism)
    relations = {relation for _s, _d, _source, relation, _date in held}
    assert {"approved_symbol", "alias", "pairs_with_ensembl", "secondary_of"} <= relations
    store = graph._frozen()
    for _src, dst, _source, relation, _date in held:
        if relation == "pairs_with_ensembl":
            assert store.node_types[store.ntype[store.index[dst]]] == ids.BASE_GENE
        assert (dst is None) == (relation in ("withdrawn", "discontinued", "deleted"))


def test_human_holds_each_relation_of_the_committee_and_of_ncbi(authority_world):
    """Human's cut files hold every relation of HGNC's records and of NCBI's history (merged, split, withdrawn, ...)."""
    held = {
        (source, relation) for _s, _d, source, relation, _date in table_of(authority_world("homo_sapiens").api.graph)
    }
    for relation in ("approved_symbol", "previous_symbol", "alias", "withdrawn", "merged_into", "pairs_with_ensembl"):
        assert ("HGNC", relation) in held, relation
    for relation in ("approved_symbol", "alias", "replaced_by", "discontinued", "pairs_with_ensembl"):
        assert ("NCBI Gene", relation) in held, relation


@pytest.mark.parametrize("organism", ORGANISMS)
def test_the_record_names_each_file_and_the_counts_add_up(organism, authority_world):
    """The record lists the manifest's files as its sources; every statement is in the table or counted as left out."""
    world = authority_world(organism)
    record = world.api.graph.record
    with open(MANIFEST, encoding="utf-8") as handle:
        files = [authority.SourceFile(**f) for f in json.load(handle)["files"] if f["organism"] == organism]
    assert record.sources == tuple(f.entry() for f in files)
    stated = sum(len(second_reading(dataclasses.asdict(f))) for f in files)
    counts = record.counts
    left_out = sum(
        counts[k]
        for k in ("authority_pairs_without_gene", "authority_strings_of_ensembl", "authority_repeated_statements")
    )
    assert counts["authority_links"] == len(world.api.graph._frozen().authority) == stated - left_out
    assert counts["authority_rows_outside_graph"] == 0
    assert counts["authority_rows_left_out_by_type"] == sum(f.left_out_by_type for f in files)


@pytest.mark.parametrize("organism", ORGANISMS)
def test_the_nodes_the_table_adds_carry_no_link_and_read_as_nothing(organism, authority_world, real_world):
    """A string only the authorities name is a node that carries no link; a conversion of it finds nothing, as before."""
    graph = authority_world(organism).api.graph
    before = set(real_world(organism).api.graph._frozen().names)
    store = graph._frozen()
    added = [i for i, name in enumerate(store.names) if name not in before]
    assert added and set(store.names) >= before
    assert not any(store.is_identifier(i) for i in added)
    sample = [store.names[i] for i in added[:: max(1, len(added) // 25)]]
    plain = real_world(organism).api
    for name in sample:
        assert authority_world(organism).api.convert(name).to_dict() == plain.convert(name).to_dict()


@pytest.mark.parametrize("organism", ORGANISMS)
def test_answers_are_the_same_with_and_without_the_table(organism, authority_world, real_world):
    """The table changes no answer: the queries of the truth set and the identifiers the table names answer alike.

    Every query of the truth set and every string the table names that is an identifier of the graph answers alike on
    the two graphs (results compared whole, without the provenance).
    """
    with_table = authority_world(organism).api
    without = real_world(organism).api
    store = with_table.graph._frozen()
    named = sorted({store.names[int(n)] for n in np.concatenate([store.authority.src, store.authority.dst]) if n >= 0})
    readable = [name for name in named if store.is_identifier(store.index[name])]
    queries = sorted({row["id"] for row in read_truth(organism)} | set(readable))
    assert len(readable) > 50
    one = with_table.convert_many(queries)
    other = without.convert_many(queries)
    assert [r.to_dict() for r in one.results] == [r.to_dict() for r in other.results]


@pytest.mark.parametrize("organism", ORGANISMS)
def test_the_nodes_a_cut_reads_are_those_of_the_graph_without_the_table(organism, authority_world, real_world):
    """The cut by nodes reads the same nodes from a graph with the table as from one without it.

    The tool cuts UniProtKB's lists by the nodes of a graph of the release (:py:func:`authority.nodes_of_graph`), and
    the build by the nodes it has before it adds the table's; a graph that holds the table gives the nodes of the graph
    without it, so the files a release ships do not depend on which of the two the tool read.
    """
    plain = real_world(organism).api.graph
    assert authority.nodes_of_graph(authority_world(organism).api.graph) == authority.nodes_of_graph(plain)
    assert authority.nodes_of_graph(plain) == {name.lower() for name in plain._frozen().names}


def test_a_second_build_gives_the_same_digest(authority_world, tmp_path):
    """Two builds from the same tables and files give one content digest (pig)."""
    first = authority_world("sus_scrofa").api.graph.record.content_digest
    again = RealWorld("sus_scrofa", tmp_path, MANIFEST)
    assert again.api.graph.record.content_digest == first


def test_the_digest_covers_each_originals_sha256(authority_world):
    """Another original of one source, with the same table, is another graph."""
    graph = authority_world("sus_scrofa").api.graph
    record = graph.record
    store = graph._frozen()
    assert _content_digest(store, record.identifier_schemes, record.sources) == record.content_digest
    changed = [dict(entry) for entry in record.sources]
    changed[0]["sha256"] = "0" * 64
    assert _content_digest(store, record.identifier_schemes, changed) != record.content_digest


def test_a_graph_of_other_files_is_another_graph(authority_world):
    """Loading a graph by its organism checks that its record names the files of the manifest in force."""
    world = authority_world("sus_scrofa")
    with pytest.raises(GraphMismatchError, match="sources"):
        GraphMaker.load_graph(world.repository, "sus_scrofa", SNAPSHOT, sources=[])
    record = world.api.graph.record
    loaded = GraphMaker.load_graph(world.repository, "sus_scrofa", SNAPSHOT, sources=[dict(e) for e in record.sources])
    assert loaded.record.content_digest == record.content_digest


def test_the_look_up_names_source_relation_node_and_date(authority_world):
    """``authority_links`` reads a node's statements, forwards and backwards, by relation; an unknown node is refused."""
    graph = authority_world("homo_sapiens").api.graph
    src, dst, source, relation, date = sorted(
        row for row in table_of(graph) if row[3] == "approved_symbol" and row[2] == "HGNC"
    )[0]
    assert AuthorityLink(source, relation, dst, date) in graph.authority_links(src)
    assert AuthorityLink(source, relation, src, date) in graph.authority_links(dst, reverse=True)
    assert all(link.relation == "alias" for link in graph.authority_links(src, relation="alias"))
    with pytest.raises(UnknownIdentifierError):
        graph.authority_links("NOT_A_NODE_OF_THE_GRAPH")
    with pytest.raises(InvalidArgumentError):
        graph.authority_links(src, relation="approved")


def test_a_file_whose_table_is_out_of_order_or_of_another_dtype_is_refused(authority_world, tmp_path):
    """The table's dtypes and its order are checked when a file is loaded."""
    graph_file = next(Path(authority_world("sus_scrofa").repository).glob("graph_*.npz"))
    with np.load(graph_file, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    assert len(arrays["au_src"]) > 2 and {name for name in _EVIDENCE_MEMBERS if name.startswith("au_")} == {
        "au_src",
        "au_dst",
        "au_source",
        "au_relation",
        "au_date",
    }
    wrong_type = dict(arrays, au_relation=arrays["au_relation"].astype(np.int16))
    reordered = dict(arrays, au_src=arrays["au_src"][::-1].copy())
    for name, broken in (("dtype", wrong_type), ("order", reordered)):
        target = tmp_path / f"graph_{name}.npz"
        with open(target, "wb") as handle:
            np.savez(handle, **broken)
        with pytest.raises((GraphFileError, IntegrityError)):
            TheGraph.load(str(target))


def test_info_and_the_provenance_name_the_sources(authority_world, capsys):
    """``idtrack info`` lists each source with its date and its files; every output's header carries ``# sources``."""
    from idtrack import __main__ as idtrack_main
    from idtrack import output

    world = authority_world("homo_sapiens")
    record = world.api.graph.record
    graph_file = str(next(Path(world.repository).glob("graph_*.npz")))
    assert idtrack_main.main(["info", graph_file]) == 0
    printed = capsys.readouterr().out.splitlines()
    text = record.sources_text()
    assert text.startswith(f"Ensembl {record.first_release}-{record.snapshot_release}; HGNC ")
    assert f"sources: {text}" in printed
    assert sum(line.startswith("source file: ") for line in printed) == len(record.sources)
    table = world.api.convert_many(["TP53"])
    assert f"# sources {text}" in output.header_lines(table.provenance)
    assert world.api.describe().source_files == tuple(dict(e) for e in record.sources)


def test_a_join_and_a_crosswalk_name_the_sources_as_a_conversion_does(authority_world):
    """The tables of a join and of a whole-release crosswalk start with the line ``# sources`` of a conversion's table."""
    import io

    api = authority_world("homo_sapiens").api
    line = f"# sources {api.graph.record.sources_text()}"
    conversion = io.StringIO()
    api.convert_many(["TP53"]).to_tsv(conversion)
    assert line in conversion.getvalue().splitlines()
    joined = io.StringIO()
    api.join(["TP53", "BRCA1"], ["TP53"], from_release_a=None, from_release_b=None).to_tsv(joined)
    assert line in joined.getvalue().splitlines()
    first, last = min(api.graph.releases), max(api.graph.releases)
    table = io.StringIO()
    api.crosswalk(first, last).to_tsv(table)
    assert line in table.getvalue().splitlines()


# ---------------------------------------------------------------------------------------------- the manifest


def _file(**changes: Any) -> authority.SourceFile:
    values: dict[str, Any] = {
        "organism": "sus_scrofa", "source": "NCBI Gene", "licence": "no restrictions stated by NCBI",
        "terms": "https://www.ncbi.nlm.nih.gov/home/about/policies/", "kind": "ncbi_gene_history",
        "address": "https://example.org/gene_history.gz", "date": "2026-12-01", "retrieved": "2026-12-02T00:00:00Z",
        "bytes": 10, "sha256": "a" * 64, "cut": {"taxon": 9823}, "file": "sus_scrofa__gene_history.gz",
        "filtered_bytes": 5, "filtered_sha256": "b" * 64, "rows": 1, "left_out_by_type": 0,
    }  # fmt: skip
    values.update(changes)
    return authority.SourceFile(**values)


def test_a_manifest_reads_back_and_refuses_what_is_not_one(tmp_path):
    """A manifest is read back as written; another layout, a file listed twice or out of order is refused."""
    path = str(tmp_path / "m.json")
    files = [_file(), _file(organism="homo_sapiens", cut={"taxon": 9606}, file="homo_sapiens__gene_history.gz")]
    authority.write_manifest(path, ["https://example.org/assets"], files)
    read = authority.read_manifest(path)
    assert read.addresses == ("https://example.org/assets",)
    assert [f.organism for f in read.files] == ["homo_sapiens", "sus_scrofa"]
    assert read.of("sus_scrofa") == (files[0],) and read.of("danio_rerio") == ()
    document = json.loads(Path(path).read_text())
    for broken in (
        {**document, "manifest_format": 0},
        {**document, "files": document["files"][::-1]},
        {**document, "files": [document["files"][0], document["files"][0]]},
    ):
        Path(path).write_text(json.dumps(broken))
        with pytest.raises(IntegrityError):
            authority.read_manifest(path)
    for wrong in ({"source": "Ensembl"}, {"kind": "gtf"}, {"cut": {"taxon": 1, "nodes": True}}, {"date": "Dec 2026"},
                  {"file": "../x.gz"}, {"licence": ""}, {"terms": "the web"},
                  {"cut": {"types_left_out": ["biological-region"]}}):  # fmt: skip
        with pytest.raises(IntegrityError):
            _file(**wrong)


def test_every_cut_file_goes_with_its_notice():
    """The cut files of the tests carry the notice the tool writes for their manifest.

    Each source's licence and terms, and for each file its original, date and the rows it keeps.
    """
    manifest = authority.read_manifest(MANIFEST)
    text = (DATA / "NOTICE").read_text(encoding="utf-8")
    assert text == authority.notice(manifest.files)
    for f in manifest.files:
        assert f"{f.file}: cut from {f.address} ({f.date}) to {authority.kept_rows(f)}." in text
        assert f"{f.source}: {f.licence}; terms: {f.terms}" in text
    assert "without the types biological-region" in text


def test_the_shipped_manifest_is_one_this_version_reads():
    """The manifest in the package reads, and each of its files is of a source and kind of its organism's build."""
    shipped = os.path.join(os.path.dirname(idtrack.__file__), "default_config", "authority_sources.json")
    manifest = authority.read_manifest(shipped)
    for f in manifest.files:
        assert idtrack.organisms.check_organism(f.organism) == f.organism
        assert f.file.startswith(f"{f.organism}__") and len(f.sha256) == 64 == len(f.filtered_sha256)
    assert {f.source for f in manifest.files} <= {"HGNC", "MGI", "VGNC", "NCBI Gene", "UniProtKB"}
    for f in manifest.files:
        if f.kind == "ncbi_gene_info":
            assert f.cut["types_left_out"] == list(authority.NCBI_TYPES_LEFT_OUT)


def test_resolve_fetches_from_a_mirror_checks_each_sha256_and_never_replaces(tmp_path):
    """A cut file is fetched into the repository from a mirror only with the manifest's sha256; a wrong file stays."""
    mirror, repository = tmp_path / "mirror", tmp_path / "repository"
    mirror.mkdir()
    repository.mkdir()
    (mirror / "sus_scrofa__gene_history.gz").write_bytes(b"cut file")
    good = _file(filtered_sha256=hashlib.sha256(b"cut file").hexdigest())
    manifest = authority.Manifest((), (good,))
    resolved = authority.resolve("sus_scrofa", str(repository), source=str(mirror), manifest=manifest)
    held = repository / "authority_sources" / "sus_scrofa__gene_history.gz"
    assert resolved.paths == {good.file: str(held)} and held.read_bytes() == b"cut file"
    assert resolved.entries() == (good.entry(),) and resolved.sources == ["NCBI Gene"]
    assert authority.resolve("homo_sapiens", str(repository), manifest=manifest).files == ()
    bad = _file(filtered_sha256="c" * 64)
    with pytest.raises(BuildError, match="not replaced"):
        authority.resolve("sus_scrofa", str(repository), manifest=authority.Manifest((), (bad,)))
    held.unlink()
    with pytest.raises(BuildError, match="lists no address.*--authority-source <folder>"):
        authority.resolve("sus_scrofa", str(repository), manifest=authority.Manifest((), (good,)))
    with pytest.raises(BuildError, match="--authority-source"):
        authority.resolve("sus_scrofa", str(repository), source=str(mirror), manifest=authority.Manifest((), (bad,)))
    assert not held.exists() and not list((repository / "authority_sources").glob("*.tmp-*"))
    tried = []

    def fetcher(address, target):
        tried.append(address)
        if "first" in address:
            raise OSError("no answer")
        shutil.copyfile(mirror / "sus_scrofa__gene_history.gz", target)
        return {"last_modified": None}

    manifest = authority.Manifest(("https://first.example.org/a", "https://second.example.org/b/"), (good,))
    authority.resolve("sus_scrofa", str(repository), manifest=manifest, fetcher=fetcher)
    assert tried == ["https://first.example.org/a/sus_scrofa__gene_history.gz",
                     "https://second.example.org/b/sus_scrofa__gene_history.gz"]  # fmt: skip


def test_todays_files_are_fetched_once_and_cut_in_the_build(tmp_path):
    """``current``: the originals are fetched into ``current/<date>``, dated by Last-Modified, and cut by prepare."""
    original = tmp_path / "gene_history"
    original.write_text("#tax_id\tGeneID\tDiscontinued_GeneID\tDiscontinued_Symbol\tDiscontinue_Date\n"
                        "9823\t-\t11\tA\t20200101\n9606\t-\t12\tB\t20200101\n")  # fmt: skip
    calls = []

    def fetcher(address, target):
        calls.append(address)
        shutil.copyfile(original, target)
        return {"last_modified": "2026-12-01"}

    manifest = authority.Manifest((), (_file(),))
    resolved = authority.resolve("sus_scrofa", str(tmp_path / "r"), current=True, manifest=manifest, fetcher=fetcher)
    again = authority.resolve("sus_scrofa", str(tmp_path / "r"), current=True, manifest=manifest, fetcher=fetcher)
    assert calls == ["https://example.org/gene_history.gz"] and again.files == resolved.files
    entry = resolved.files[0]
    assert (entry.date, entry.sha256) == ("2026-12-01", authority.sha256_of(str(original)))
    prepared = resolved.prepare(set())
    made = prepared.files[0]
    assert made.rows == 1 and made.filtered_sha256 == authority.sha256_of(prepared.paths[made.file])
    assert list(authority.statements("ncbi_gene_history", prepared.paths[made.file], 20261201)) == [
        authority.Statement("11", None, "discontinued", 20200101)
    ]


# ---------------------------------------------------------------------------------------------- readers and cuts


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_each_reader_states_what_its_file_says(tmp_path):
    """The readers of every kind, on small files written as the sources write them."""
    read = lambda kind, text: list(authority.statements(kind, _write(tmp_path / kind, text), 20261119))  # noqa: E731
    committee = (
        "hgnc_id\tsymbol\tname\tstatus\talias_symbol\tprev_symbol\tdate_approved_reserved\tdate_symbol_changed\t"
        'ensembl_gene_id\nHGNC:1\tNEW\tn\tApproved\t"A1|A2"\tOLD\t2001-01-01\t2014-01-21\tENSG00000000001\n'
        "HGNC:2\tTWO\tn\tApproved\t\t\t2002-02-02\t\t\n"
    )
    assert read("committee_set", committee) == [
        ("NEW", "HGNC:1", "approved_symbol", 20140121), ("OLD", "HGNC:1", "previous_symbol", 20140121),
        ("A1", "HGNC:1", "alias", 20261119), ("A2", "HGNC:1", "alias", 20261119),
        ("HGNC:1", "ENSG00000000001", "pairs_with_ensembl", 20261119), ("TWO", "HGNC:2", "approved_symbol", 20020202),
    ]  # fmt: skip
    withdrawn = (
        "HGNC_ID\tSTATUS\tWITHDRAWN_SYMBOL\tMERGED_INTO_REPORT(S) (i.e HGNC_ID|SYMBOL|STATUS)\n"
        "HGNC:3\tEntry Withdrawn\tW1\t\nHGNC:4\tMerged/Split\tW2\tHGNC:1|NEW|Approved\n"
        "HGNC:5\tMerged/Split\tW3\tHGNC:1|NEW|Approved, HGNC:2|TWO|Approved\n"
    )
    assert read("committee_withdrawn", withdrawn) == [
        ("W1", "HGNC:3", "approved_symbol", 20261119), ("HGNC:3", None, "withdrawn", 20261119),
        ("W2", "HGNC:4", "approved_symbol", 20261119), ("HGNC:4", "HGNC:1", "merged_into", 20261119),
        ("W3", "HGNC:5", "approved_symbol", 20261119), ("HGNC:5", "HGNC:1", "split_into", 20261119),
        ("HGNC:5", "HGNC:2", "split_into", 20261119),
    ]  # fmt: skip
    markers = (
        "MGI Accession ID\tChr\tcM Position\tgenome coordinate start\tgenome coordinate end\tstrand\tMarker Symbol\t"
        "Status\tMarker Name\tMarker Type\tFeature Type\tMarker Synonyms (pipe-separated)\t"
        "Current MGI Accession ID (if withdrawn)\tCurrent Marker Symbol (if withdrawn)\n"
        "MGI:1\t1\t\t\t\t\tTrp53\tO\tn\tGene\tf\tp53|Tp53\t\t\n"
        "NULL\t1\t\t\t\t\tOld1\tW\twithdrawn, = Trp53\tGene\t\t\tMGI:1\tTrp53\n"
        "NULL\t1\t\t\t\t\tGone1\tW\twithdrawn\tGene\t\t\t\t\n"
    )
    path = _write(tmp_path / "markers", markers)
    assert list(authority.statements("mgi_markers", path, 20261119)) == [
        ("Trp53", "MGI:1", "approved_symbol", 20261119), ("p53", "MGI:1", "alias", 20261119),
        ("Tp53", "MGI:1", "alias", 20261119), ("Old1", "MGI:1", "previous_symbol", 20261119),
    ]  # fmt: skip
    assert authority.unexpressed("mgi_markers", path) == {"mgi_withdrawn_symbols_without_successor": 1}
    assert read("mgi_ensembl", "MGI:1\tTrp53\tn\t1\t11\tENSMUSG00000059552\tENSMUST1\n") == [
        ("MGI:1", "ENSMUSG00000059552", "pairs_with_ensembl", 20261119)
    ]
    info = "#tax_id\tGeneID\tSymbol\tLocusTag\tSynonyms\n9606\t7157\tTP53\t-\tP53|LFS1\n9606\t8\tLOC8\t-\t-\n"
    assert read("ncbi_gene_info", info) == [
        ("TP53", "7157", "approved_symbol", 20261119), ("P53", "7157", "alias", 20261119),
        ("LFS1", "7157", "alias", 20261119), ("LOC8", "8", "approved_symbol", 20261119),
    ]  # fmt: skip
    history = (
        "#tax_id\tGeneID\tDiscontinued_GeneID\tDiscontinued_Symbol\tDiscontinue_Date\n"
        "9606\t5\t3\tX\t20250519\n9606\t-\t4\tY\t-\n"
    )
    assert read("ncbi_gene_history", history) == [
        ("3", "5", "replaced_by", 20250519), ("4", None, "discontinued", 20261119),
    ]  # fmt: skip
    pairs = (
        "#tax_id\tGeneID\tEnsembl_gene_identifier\tRNA\tERNA\tP\tEP\n9606\t1\tENSG00000121410\ta\tb\tc\td\n"
        "9606\t1\tENSG00000121410\te\tf\tg\th\n9606\t2\tENSG00000175899.5\ta\tb\tc\td\n"
    )
    assert read("ncbi_gene2ensembl", pairs) == [
        ("1", "ENSG00000121410", "pairs_with_ensembl", 20261119), ("2", "ENSG00000175899", "pairs_with_ensembl", 20261119),
    ]  # fmt: skip
    preamble = (
        "\nDescription: x\nRelease:     2026_04 of 04-Nov-2026\n\n"
        "Secondary AC                  Primary AC\n____________                  __________\n"
    )
    secondary = _write(tmp_path / "sec", preamble + "Q15086                        P04637\n\n-----\n")
    assert list(authority.statements("uniprot_secondary", secondary, 20261104)) == [
        ("Q15086", "P04637", "secondary_of", 20261104)
    ]
    assert authority.file_date("uniprot_secondary", secondary) == "2026-11-04"
    deleted = "Accession number\n________________\nA0A087WTH5\nA0AV18\n"
    assert read("uniprot_deleted", deleted) == [
        ("A0A087WTH5", None, "deleted", 20261119), ("A0AV18", None, "deleted", 20261119),
    ]  # fmt: skip
    with pytest.raises(BuildError, match="status"):
        read("committee_withdrawn", "HGNC_ID\tSTATUS\tWITHDRAWN_SYMBOL\tMERGED_INTO_REPORT(S)\nHGNC:9\tOther\tZ\t\n")
    with pytest.raises(BuildError, match="lacks the columns"):
        read("ncbi_gene_info", "#tax_id\tGeneID\n9606\t1\n")


def test_a_cut_keeps_the_header_and_its_rows_and_has_one_sha256(tmp_path):
    """Cuts by taxon, by MGI's gene types and by nodes keep the header or preamble; two cuts give one file."""
    history = _write(tmp_path / "h", "#tax_id\tGeneID\tDiscontinued_GeneID\tDiscontinued_Symbol\tDiscontinue_Date\n"
                     "9606\t5\t3\tX\t1\n9823\t-\t4\tY\t1\n")  # fmt: skip
    target = str(tmp_path / "h.gz")
    assert authority.cut("ncbi_gene_history", {"taxon": 9823}, history, target) == (1, 0)
    with gzip.open(target, "rt") as handle:
        assert handle.read().splitlines() == ["#tax_id\tGeneID\tDiscontinued_GeneID\tDiscontinued_Symbol\tDiscontinue_Date",
                                              "9823\t-\t4\tY\t1"]  # fmt: skip
    first = authority.sha256_of(target)
    assert authority.cut("ncbi_gene_history", {"taxon": 9823}, target, str(tmp_path / "again.gz")) == (1, 0)
    assert authority.sha256_of(str(tmp_path / "again.gz")) == first
    with open(target, "rb") as handle:
        header = handle.read(10)
    assert header[3] == 0 and header[4:8] == b"\x00\x00\x00\x00"  # no name, no time
    secondary = _write(tmp_path / "s", "x\n____  ____\nQ1  P1\nQ2  P2\nQ3  P9\n")
    assert authority.cut("uniprot_secondary", {"nodes": True}, secondary, str(tmp_path / "s.gz"), {"p1", "q2"}) == (
        2,
        0,
    )
    with pytest.raises(BuildError, match="needs the graph's nodes"):
        authority.cut("uniprot_secondary", {"nodes": True}, secondary, str(tmp_path / "s.gz"))
    markers = _write(tmp_path / "m", "Marker Symbol\tStatus\tMarker Type\tMGI Accession ID\tMarker Synonyms (pipe-separated)\t"
                     "Current MGI Accession ID (if withdrawn)\nA\tO\tGene\tMGI:1\t\t\nB\tO\tQTL\tMGI:2\t\t\n")  # fmt: skip
    assert authority.cut("mgi_markers", {"marker_types": list(authority.MGI_GENE_TYPES)}, markers,
                         str(tmp_path / "m.gz")) == (1, 1)  # fmt: skip
    info = _write(tmp_path / "i", "#tax_id\tGeneID\tSymbol\tSynonyms\ttype_of_gene\n9606\t1\tA\t-\tprotein-coding\n"
                  "9606\t2\tLOC2\t-\tbiological-region\n9823\t3\tC\t-\tbiological-region\n")  # fmt: skip
    spec = {"taxon": 9606, "types_left_out": list(authority.NCBI_TYPES_LEFT_OUT)}
    assert authority.cut("ncbi_gene_info", spec, info, str(tmp_path / "i.gz")) == (1, 1)
    with pytest.raises(BuildError, match="no type of gene"):
        authority.cut("ncbi_gene_history", spec, history, str(tmp_path / "x.gz"))
    with pytest.raises(BuildError):
        authority.cut("committee_withdrawn", {"taxon": 9606}, history, str(tmp_path / "w.gz"))
