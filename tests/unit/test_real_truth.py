#!/usr/bin/env python3
"""Conversions on graphs of real organisms, each compared with an answer taken from Ensembl's own files.

The graphs of pig and human are built by the production code from real Ensembl tables cut down to a few hundred
genes (``tests/_real_tables.py``, ``tests/data/real/``). The queries and their expected answers are in
``tests/data/real/<organism>.truth.jsonl``: one line per query with its kind (what is asked: a current id, an id
that was split, merged or retired, an id of an earlier assembly, a name, a synonym, an id of an external database,
a spelling variant, an id that never existed ...), the arguments of the call and the expected targets. The expected
targets were derived from Ensembl's files and never from idtrack: the gene ids of a release from its GTF file, the
fate of a retired id from the events of the ``stable_id_event`` table of release 115 read by code of its own (a
session that maps an id onto itself continues that id alone; otherwise all its successors), names and external ids
from the BioMart archive of the release. ``source`` identifies a line in the larger sets of such queries it was drawn
from (they are kept outside the repository; every line here is complete in itself).

Every query is asked through ``API.convert``; the ids returned and the flags of the result are asserted.
"""

from __future__ import annotations

import json

import pytest

from idtrack import ids
from idtrack.engine.decide import named
from idtrack.results import ConversionResult
from tests._real_tables import (
    ORGANISMS,
    SNAPSHOT,
    answer_of,
    read_truth,
    truth_path,
    verdict,
    with_y_copies_apart,
    without_version,
)
from tests._results import release_given, release_inferred, release_read

TRUTH = [
    (organism, query) for organism in ORGANISMS if truth_path(organism).is_file() for query in read_truth(organism)
]


def queries(*kinds):
    """Return the parameters of the queries of the given kinds (of every kind when none is named)."""
    return [
        pytest.param(organism, query, id=f"{organism}:{query['source']}")
        for organism, query in TRUTH
        if not kinds or query["kind"] in kinds
    ]


NOT_AN_ID = ("nonexistent", "version_unknown")
GENE_ID_KINDS = (
    "gene_versioned_to_self", "gene_unversioned_to_self", "gene_versioned_to_self_altloci",
    "gene_unversioned_to_self_altloci", "retired_split", "retired_merged", "retired_renamed", "retired_none",
    "retired_none_branch", "unchanged_old_to_current", "reverse_present", "reverse_absent", "cross_assembly",
    "gene_to_db", "old_gene_to_db",
)  # fmt: skip


def ask(world, query, **more):
    """Ask a query of the truth file through the public API."""
    return world.api.convert(
        query["id"],
        from_release=query["from_release"],
        to_release=query["to_release"],
        to_database=query["final_database"],
        from_database=query.get("from_database"),
        **more,
    )


@pytest.mark.parametrize("organism, query", queries())
def test_conversion_returns_the_ids_that_ensembl_gives(real_world, organism, query):
    """The targets are the expected ones, and the flags of the result say what happened."""
    world = real_world(organism)
    result = ask(world, query)

    assert verdict(with_y_copies_apart(world, query), result) is None
    assert ConversionResult.from_dict(json.loads(json.dumps(result.to_dict(), allow_nan=False))) == result
    assert result.error is None
    # a result says contested exactly where a note says which kind names which gene
    assert (result.agreement == "contested") == ("contested" in result.note_codes())
    assert (result.query_id, result.to_release) == (query["id"], query["to_release"])
    assert release_given(result) == query["from_release"]
    targets = list(result.targets(query["strategy"]))
    assert (len(result.targets(query["strategy"])) > 1) is (len(targets) > 1)
    assert [pair[1] for pair in [[c.gene, c.target] for c in result.view(query["strategy"])]] == targets or len(
        [[c.gene, c.target] for c in result.view(query["strategy"])]
    ) > len(targets)
    # every gene of the answer is a gene of the target release in Ensembl's table, with that version
    there = world.genes_at(query["to_release"])
    assert all(
        there.get(without_version(gene)) == int(gene.rpartition(".")[2])
        for gene, _ in [[c.gene, c.target] for c in result.view(query["strategy"])]
    )

    if query["expect"]:
        # an answer in the database asked for: none of the three "nothing" flags
        assert not (
            (result.status in ("not_found", "unknown_version")) or (result.status == "unresolved") or result.no_target
        )
        assert result.final_database == (query["final_database"] or "ensembl_gene")
        assert result.graph_id is not None and result.match is not None
        assert release_inferred(result) is (query["from_release"] is None or result.read_at_fallback)
        if not result.read_at_fallback and query["from_release"] is not None:
            assert release_read(result) == query["from_release"]
        if query["strategy"] == "best" and len([[c.gene, c.target] for c in result.view(query["strategy"])]) > 1:
            # several targets as the best answer are a tie; read and answered at one release, nothing but the ids
            # tells them apart, and they come in ascending order of gene and target
            assert result.tie is True
            if release_read(result) == query["to_release"]:
                assert [[c.gene, c.target] for c in result.view(query["strategy"])] == sorted(
                    [[c.gene, c.target] for c in result.view(query["strategy"])]
                )
    elif query["kind"] in NOT_AN_ID:
        assert (
            (result.status in ("not_found", "unknown_version")) is True
            and result.graph_id is None
            and result.match is None
        )
        assert ((result.status == "unresolved"), result.no_target, targets) == (False, False, [])
        assert result.final_database is None
    else:
        # the identifier is known, and Ensembl gives it no counterpart (in the database asked for)
        assert (result.status in ("not_found", "unknown_version")) is False and result.graph_id is not None
        if result.record_answer == () and result.decided_by in ("content", "place"):
            # Ensembl's gene record names nothing, as the truth says; the content or the identical place answers: the
            # answer is genes of the target release (above), every row is found again in the graph, and the kind that
            # decided names the answer's genes from the rows of the genes read
            assert result.status in ("converted", "tie", "no_target") and result.genes
            assert world.api.verify_evidence(result) == ()
            read = {c.entry_gene for c in result.best}
            rows = [row for row in result.evidence if row.entry_gene in read]
            assert set(result.genes) <= set(named(rows, result.assembly_relation).get(result.decided_by, ()))
            return
        assert (result.status == "unresolved") is not result.no_target
        if result.status == "unresolved":
            assert (targets, [[c.gene, c.target] for c in result.view(query["strategy"])], result.final_database) == (
                [],
                [],
                None,
            )
        else:
            # genes were reached, none with an id in the database: the genes are named instead, flagged
            assert query["final_database"] and result.final_database == "ensembl_gene" and targets


@pytest.mark.parametrize("organism, query", queries(*GENE_ID_KINDS))
def test_gene_id_is_read_at_the_release_the_rule_says(real_world, organism, query):
    """Without ``from_release`` a gene id is read at the target release if it exists there, else at its last one.

    Where the id exists is read from Ensembl's gene tables; an id written with a version means that version.
    """
    world = real_world(organism)
    result = ask(world, query)
    releases = world.releases_of_gene(query["id"])
    assert releases, "the cut tables must hold the queried gene"

    if not answer_of(result, None, query["strategy"]) and (result.status == "unresolved"):
        assert release_read(result) is None or release_read(result) in releases
        return
    if query["from_release"] is None:
        expected = query["to_release"] if query["to_release"] in releases else releases[-1]
        assert (release_read(result), release_inferred(result)) == (expected, True)
    else:
        assert query["from_release"] in releases
        assert (release_read(result), release_inferred(result), result.read_at_fallback) == (
            query["from_release"],
            False,
            False,
        )
    # a gene id is a node of the graph as it is written, with its version or without
    assert (result.graph_id, result.match) == (query["id"], "exact")


EXTERNAL_ID_KINDS = (
    "name_unique_to_gene", "name_ambiguous_to_set", "name_old_to_current", "name_changed_gene", "synonym_to_gene",
    "ncbi_to_gene", "refseq_to_gene", "uniprot_to_gene", "separator_variant",
)  # fmt: skip


@pytest.mark.parametrize("organism, query", queries(*EXTERNAL_ID_KINDS))
def test_external_id_is_matched_and_read_as_ensembls_tables_say(real_world, organism, query):
    """How a name was matched, in which databases it was read, and the fall-back of the release, are reported.

    What the string means at the release asked about is worked out from Ensembl's tables: an identifier that
    exists at the release (``from_release``, without one the target release) is taken before one that does not,
    exact before letter case before separators, names before synonyms. When no meaning of the string exists at
    a ``from_release`` that was given, the identifier is read where the graph holds it and the result says so.
    """
    world = real_world(organism)
    result = ask(world, query)
    asked = query["to_release"] if query["from_release"] is None else query["from_release"]
    match, here, databases = world.ensembl.meaning(query["id"], asked)

    assert result.read_at_fallback is (query["from_release"] is not None and not here)
    if result.read_at_fallback:
        assert release_read(result) != query["from_release"] and release_inferred(result) is True
        match, here, _ = world.ensembl.meaning(query["id"], SNAPSHOT)
        databases = world.ensembl.meaning(query["id"], release_read(result))[2]
    elif query["from_release"] is None and not here:
        # not an identifier of the target release: read at the latest release that has it
        databases = world.ensembl.meaning(query["id"], release_read(result))[2]
    if match is not None:
        assert result.match == match
    if result.status == "unresolved":
        assert list(result.from_databases) == []  # read, but it leads to no gene at the target: nothing to report
    elif databases is not None:
        # a synonym's database by its own name
        assert sorted(result.from_databases) == sorted({ids.public_name(d) for d in databases})

    # The node read and the release it is read at, for a string matched as it is written or up to letter case.
    kind = "synonym" if str(result.match).startswith("synonym:") else "id"
    if match is None or result.match.rpartition(":")[2] not in ("exact", "case"):
        return
    spellings = world.ensembl.spellings_on(world.backbone, query["id"], kind)
    if not spellings:
        return  # an identifier that only an assembly beside the serving one has
    latest = spellings[max(spellings)]
    if len(latest) == 1:
        # one node per identifier, named as Ensembl writes it at the last release that has it
        assert result.graph_id == next(iter(latest))  # a synonym as it is, without the graph's prefix
    if query["from_release"] is None:
        # read at the target release if it exists there, else at the last release that has it
        expected = query["to_release"] if query["to_release"] in spellings else max(spellings)
        assert (release_read(result), release_inferred(result)) == (expected, True)
    elif not result.read_at_fallback:
        assert query["from_release"] in spellings and release_read(result) == query["from_release"]


@pytest.mark.parametrize("organism", [o for o in ORGANISMS if o == "homo_sapiens" and truth_path(o).is_file()])
def test_string_that_only_the_frozen_assembly_lists_as_a_name_is_read_on_the_serving_one(real_world, organism):
    """What a string means at a release is what the assembly that serves the release says.

    Human GRCh37 lists its names of release 75 at every release up to the last. The lines of the truth file whose
    string is, at the release asked about, a name on that frozen assembly only and a synonym on the serving one:
    read as today's synonym, at the release asked about, without fall-back.
    """
    world = real_world(organism)
    wrong = []
    for _organism, query in TRUTH:
        if _organism != organism or query["kind"] not in EXTERNAL_ID_KINDS:
            continue
        asked = query["to_release"] if query["from_release"] is None else query["from_release"]
        if not world.ensembl.only_beside(query["id"], asked):
            continue
        match, here, _databases = world.ensembl.meaning(query["id"], asked)
        result = ask(world, query)
        if here and (result.match, release_read(result), result.read_at_fallback) != (match, asked, False):
            wrong.append((query["source"], result.match, release_read(result), result.read_at_fallback))
    assert not wrong, wrong


@pytest.mark.parametrize("organism", [o for o in ORGANISMS if o == "homo_sapiens" and truth_path(o).is_file()])
def test_truth_holds_strings_that_only_the_frozen_assembly_lists_as_names(real_world, organism):
    """The case of the test before exists in the truth file (it would otherwise pass for want of a case)."""
    world = real_world(organism)
    cases = [
        query["source"]
        for _organism, query in TRUTH
        if _organism == organism
        and query["kind"] in EXTERNAL_ID_KINDS
        and world.ensembl.only_beside(
            query["id"], query["to_release"] if query["from_release"] is None else query["from_release"]
        )
    ]
    assert len(cases) >= 2, cases


@pytest.mark.parametrize("organism, query", queries("version_unknown"))
def test_unknown_version_names_the_versions_that_ensembl_had(real_world, organism, query):
    """A version that no release had is answered with nothing, and the versions that exist are named."""
    world = real_world(organism)
    result = ask(world, query)
    base = without_version(query["id"])
    held = sorted({world.genes_at(r)[base] for r in world.backbone if base in world.genes_at(r)})

    assert list(result.known_versions) == [f"{base}.{version}" for version in held]
    assert int(query["id"].rpartition(".")[2]) not in held
    assert (list(result.targets(query["strategy"])), (result.status in ("not_found", "unknown_version"))) == ([], True)


@pytest.mark.parametrize("organism, query", queries("version_newer_than_graph"))
def test_version_newer_than_the_graph_is_flagged(real_world, organism, query):
    """A version above every version Ensembl had may belong to a later release: the gene, with the flag."""
    world = real_world(organism)
    result = ask(world, query)
    base = without_version(query["id"])
    newest, at_target = world.genes_at(SNAPSHOT)[base], world.genes_at(query["to_release"])[base]

    assert int(query["id"].rpartition(".")[2]) > max(world.genes_at(r).get(base, 0) for r in world.backbone)
    assert (result.match, result.graph_id, list(result.targets(query["strategy"]))) == (
        "version_newer_than_graph",
        f"{base}.{newest}",  # read as the newest version the graph holds
        [f"{base}.{at_target}"],  # answered with the version of the target release
    )
    assert list(result.known_versions) == []


@pytest.mark.parametrize("organism", [o for o in ORGANISMS if truth_path(o).is_file()])
def test_truth_file_covers_every_kind_of_query(organism):
    """The truth file must keep the kinds of queries it was made for (a regenerated file that lost one fails here)."""
    kinds = {query["kind"] for query in read_truth(organism)}
    needed = {
        "gene_versioned_to_self", "gene_unversioned_to_self", "transcript_to_gene", "translation_to_gene",
        "gene_to_db", "old_gene_to_db", "name_unique_to_gene", "name_ambiguous_to_set", "name_old_to_current",
        "name_changed_gene", "synonym_to_gene", "ncbi_to_gene", "refseq_to_gene", "uniprot_to_gene", "case_variant",
        "separator_variant", "nonexistent", "version_newer_than_graph", "version_unknown", "retired_split",
        "retired_merged", "retired_renamed", "retired_none", "unchanged_old_to_current", "reverse_present",
        "reverse_absent", "cross_assembly",
    }  # fmt: skip
    if organism == "homo_sapiens":
        needed |= {"gene_versioned_to_self_altloci", "gene_unversioned_to_self_altloci"}
    assert needed <= kinds, sorted(needed - kinds)
