"""The guarantees of the engine, each as a test.

On the graphs of real organisms built from the cut tables of ``tests/data/real``: a gene asked at its own release is
itself and the record's answer is the walk of Ensembl's history, both over every gene; the rows of evidence, batches
and splits read backward over every gene of a seeded spread of releases. On graphs generated from a seed: the order of
the kinds of statement. The truth of the first two is read from Ensembl's tables by the test's own reading
(:py:class:`tests._real_tables.Ensembl`), which shares no code with the engine.
"""

from __future__ import annotations

import random

import pytest

from idtrack import API, ids
from idtrack.engine import defaults, evidence
from idtrack.results import EVIDENCE_KINDS
from tests._real_tables import ORGANISMS, SNAPSHOT, tables_path
from tests.unit.test_track import GraphBuilder

AVAILABLE = [organism for organism in ORGANISMS if tables_path(organism).is_file()]
RECORD_KINDS = {kind for kind, k in EVIDENCE_KINDS.items() if k.statement in ("record", "content")}
#: The notes that say on what an answer that departs from the record rests.
DEPARTURES = {
    "transcript_record",
    "same_coordinates",
    "record_contradicted",
    "mitochondrial_genome",
    "id_kept_content_moved",
    "shared_identifier",
}


def spread(world, n: int = 3) -> list[int]:
    """A seeded spread of the releases of a graph."""
    releases = sorted(world.backbone)
    return sorted(random.Random(115).sample(releases, min(n, len(releases))))  # noqa: S311


@pytest.mark.parametrize("organism", AVAILABLE)
def test_every_gene_of_a_release_asked_at_its_release_is_itself(real_world, organism):
    """Every gene id of a release's table, asked from that release to that release, returns that gene alone.

    Exhaustive over the cut tables' genes and releases (the LRG records answer the gene they describe, by design).
    """
    world = real_world(organism)
    wrong = []
    for release in sorted(world.backbone):
        for gene, version in world.genes_at(release).items():
            if gene.startswith("LRG_"):
                continue
            result = world.api.convert(f"{gene}.{version}", from_release=release, to_release=release)
            if result.genes != (f"{gene}.{version}",) or result.decided_by != "same_release":
                wrong.append((release, gene, result.genes, result.decided_by))
    assert not wrong, wrong[:5]


def record_walk(world, gene: str, release: int) -> set[str]:
    """The gene ids the gene-level events of Ensembl's tables reach at the snapshot from a gene read at a release."""
    from tests.unit.test_consumer_contract import record_reach

    return record_reach(world, {gene}, release, SNAPSHOT)


@pytest.mark.parametrize("organism", AVAILABLE)
def test_the_record_s_answer_is_the_walk_of_ensembl_s_gene_history(real_world, organism):
    """``record_answer`` names exactly the gene ids an independent walk of the history table reaches.

    Exhaustive over the gene ids the snapshot no longer lists, read at their last release, with no exception: a step
    between the mitochondrial genome and a nuclear sequence counts for nothing in the decision, never in the record.
    """
    world = real_world(organism)
    living = set(world.genes_at(SNAPSHOT))
    last: dict[str, tuple[int, int]] = {}
    for release in sorted(world.backbone):
        for gene, version in world.genes_at(release).items():
            last[gene] = (release, version)
    wrong = []
    for gene, (release, version) in sorted(last.items()):
        if gene in living or gene.startswith("LRG_"):
            continue
        result = world.api.convert(f"{gene}.{version}", from_release=release, to_release=SNAPSHOT)
        got = {ids.split(g)[0] for g in result.record_answer or ()}
        expected = record_walk(world, gene, release)
        if got != expected:
            wrong.append((gene, release, sorted(got), sorted(expected)))
    assert not wrong, wrong[:5]


@pytest.mark.parametrize("organism", AVAILABLE)
def test_rows_are_found_again_and_say_what_an_answer_rests_on(real_world, organism):
    """Over every gene of a spread of releases, converted to the snapshot and back to the first release.

    With ``inference=False`` every row is a row of Ensembl's tables (the record or the content). Every row is found
    again in the stored tables and the answer is decided again from the rows (:py:func:`idtrack.engine.evidence.verify`).
    An answer that departs from the record's answer (a gene outside it, or none of its genes where it names some) says
    on what it rests in a note.
    """
    world = real_world(organism)
    api = world.api
    wrong = []
    for release in spread(world):
        for gene, version in sorted(world.genes_at(release).items()):
            for target in (SNAPSHOT, sorted(world.backbone)[0]):
                for inference in (True, False):
                    result = api.convert(
                        f"{gene}.{version}", from_release=release, to_release=target, inference=inference
                    )
                    problems = list(evidence.verify(api.graph, result))
                    if not inference and any(row.kind not in RECORD_KINDS for row in result.evidence):
                        problems.append("a row of inference without inference")
                    record = set(result.record_answer or ())
                    departs = set(result.genes) - record or (record and not set(result.genes) & record)
                    if departs and not DEPARTURES & set(result.note_codes()):
                        problems.append(f"departs from the record without a note: {sorted(result.genes)}")
                    if problems:
                        wrong.append((gene, release, target, inference, problems[:2]))
    assert not wrong, wrong[:5]


@pytest.mark.parametrize("organism", AVAILABLE)
def test_an_answer_is_the_same_alone_and_in_any_batch(real_world, organism):
    """A batch, shuffled and cut, answers each identifier as it is answered alone."""
    world = real_world(organism)
    api = world.api
    release = spread(world)[0]
    queries = sorted(world.genes_at(release))[:120]
    alone = {q: api.convert(q, from_release=release) for q in queries}
    rng = random.Random(4)  # noqa: S311 - a seeded draw of test cases, not a secret
    for _ in range(3):
        batch = rng.sample(queries, len(queries) // 2)
        for query, result in zip(batch, api.convert_many(batch, from_release=release)):
            assert (result.genes, result.decided_by, result.evidence) == (
                alone[query].genes,
                alone[query].decided_by,
                alone[query].evidence,
            ), query


@pytest.mark.parametrize("organism", AVAILABLE)
def test_a_split_read_backward_is_the_merge(real_world, organism):
    """Every gene the record reaches forward from a gene read reaches that gene back, read backward."""
    world = real_world(organism)
    api = world.api
    release = sorted(world.backbone)[0]
    wrong = []
    for gene, version in sorted(world.genes_at(release).items())[:300]:
        read = f"{gene}.{version}"
        forward = api.convert(read, from_release=release, to_release=SNAPSHOT)
        for reached in forward.record_answer or ():
            back = api.convert(reached, from_release=SNAPSHOT, to_release=release)
            if read not in (back.record_answer or ()):
                wrong.append((read, reached, back.record_answer))
    assert not wrong, wrong[:5]


def generated(seed: int) -> tuple[GraphBuilder, list[str]]:
    """A small graph from a seed: retired genes with events, transcripts that move, places, the genes read."""
    rng = random.Random(seed)  # noqa: S311 - a seeded draw of test cases, not a secret
    builder = GraphBuilder(range(1, 10))
    early = [f"E{i}" for i in range(4)]
    late = [f"L{i}" for i in range(5)]
    for name in early:
        builder.gene(name, [(1, 1, 4)])
    for name in late:
        builder.gene(name, [(1, 5, 9)])
    for name in early:
        for other in rng.sample(late, rng.randint(0, 2)):
            builder.event(f"{name}.1", f"{other}.1", 4, rng.choice([0.2, 0.5, 0.9, float("nan")]))
        for t in range(rng.randint(0, 3)):
            transcript = f"T{name}{t}.1"
            builder.transcript(transcript, f"{name}.1", range(1, 5))
            if rng.random() < 0.7:
                builder.transcript(transcript, f"{rng.choice(late)}.1", range(5, 10))
        start = rng.randint(1, 5) * 1000
        builder.place(f"{name}.1", "1", start, start + 500, 1, range(1, 5))
    for i, name in enumerate(late):
        start = rng.randint(1, 5) * 1000 if rng.random() < 0.6 else 90_000 + i * 1000
        builder.place(f"{name}.1", "1", start, start + 500, 1, range(5, 10))
    return builder, early


@pytest.mark.parametrize("seed", range(40))
def test_a_lower_kind_never_changes_an_answer_decided_above_it(seed, monkeypatch):
    """A lower kind never changes an answer decided above it, but where the content reads the places of its holders.

    Removing every place (a kind below the record and the content) changes no answer the record or the content decided,
    with one exception that holds exactly: the content withholds the vote of a holder of another id that lies apart
    from the gene read, and without places nothing lies apart, so removing the places gives the answer in which every
    holder votes. That answer is the answer itself wherever no vote was withheld. Adding a transcript the answer's gene
    holds changes no answer the content decided.
    """
    builder, early = generated(seed)
    track = builder.track()
    before = {name: track.convert(f"{name}.1", from_release=2, to_release=9) for name in early}
    monkeypatch.setattr(defaults, "CONTENT_HOLDER_APART_VOTES", True)
    voting = {name: track.convert(f"{name}.1", from_release=2, to_release=9) for name in early}
    monkeypatch.undo()
    unplaced, _ = generated(seed)
    unplaced.places.clear()
    track_unplaced = unplaced.track()
    content_kinds = {kind for kind, k in EVIDENCE_KINDS.items() if k.statement == "content"}
    for name, result in before.items():
        if result.decided_by not in ("record", "content"):
            continue
        withheld = any(row.kind in content_kinds and not row.votes for row in result.evidence)
        expected = voting[name] if withheld else result
        if not withheld:
            assert ([c.gene for c in voting[name].candidates if c.best], voting[name].decided_by) == (
                [c.gene for c in result.candidates if c.best],
                result.decided_by,
            ), (seed, name)
        again = track_unplaced.convert(f"{name}.1", from_release=2, to_release=9)
        assert ([c.gene for c in again.candidates if c.best], again.decided_by) == (
            [c.gene for c in expected.candidates if c.best],
            expected.decided_by,
        ), (seed, name, withheld)
    for name, result in before.items():
        best = [c.gene for c in result.candidates if c.best]
        if result.decided_by != "content" or len(best) != 1:
            continue
        more, _ = generated(seed)
        more.transcript(f"X{name}.1", f"{name}.1", range(1, 5)).transcript(f"X{name}.1", best[0], range(5, 10))
        again = more.track().convert(f"{name}.1", from_release=2, to_release=9)
        assert [c.gene for c in again.candidates if c.best] == best, (seed, name)


def test_the_class_is_a_function_of_the_rows():
    """On a graph written by hand: the class of an answer is computed again from its rows alone."""
    builder = GraphBuilder(range(1, 10))
    builder.gene("A", [(1, 1, 4)]).gene("B", [(1, 5, 9)]).gene("C", [(1, 5, 9)])
    builder.event("A.1", "B.1", 4, 0.5).event("A.1", "C.1", 4, 0.5)
    builder.transcript("T1.1", "A.1", range(1, 5)).transcript("T1.1", "C.1", range(5, 10))
    builder.track()
    api = API(builder.graph)
    result = api.convert("A.1", from_release=2)
    assert result.answer_class == "tie/single/same/fork"  # the content names C and does not separate (rule B)
    assert evidence.verify(api.graph, result) == ()
