"""A gene id's life over the releases (:py:meth:`idtrack.API.gene_page`), on graphs that every test run holds.

Two kinds of graph: one written by hand (releases 1 to 9; assembly 37 serves 1 to 4, 38 serves 5 to 9, the writer of
:py:mod:`tests.unit.test_explained_path`), in which each case stands at a known place, and the graphs of pig and human
built from the cut real tables of ``tests/data/real``, where every life is compared with what Ensembl's own tables say
(the gene rows per release, the places, the regions outside the reference sequence, the stable id events) and with
the graph's other look-ups. Each test names the plausible wrong version it fails under.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import math
import re
import textwrap
from pathlib import Path

import pytest

from idtrack import API, ids
from idtrack.errors import (
    ArgumentTypeError,
    InvalidArgumentError,
    UnknownIdentifierError,
    UnknownReleaseError,
    UnknownVersionError,
)
from idtrack.graph.store import _Places
from idtrack.graph.types import ReleaseSet
from idtrack.results import GeneLife, GenePlace, GeneVersion, NameMatch, PathStep
from tests._real_tables import ORGANISMS
from tests.unit.test_explained_path import ASSEMBLY_OF, _Writer

ALL = range(1, 10)


def mask(releases) -> int:
    """The bit mask of releases."""
    return sum(1 << r for r in releases)


def step(source, target, old, weight, splits=0, merges=0, reason="replaced", kind="history", key=0) -> PathStep:
    """An event of the hand-made graph from release *old* to the next, with the assemblies that serve both."""
    return PathStep(
        kind=kind,
        source=source,
        target=target,
        key=key,
        old_release=old,
        new_release=old + 1,
        weight=weight,
        splits=splits,
        merges=merges,
        assembly=ASSEMBLY_OF[old + 1],
        old_assembly=ASSEMBLY_OF[old],
        reason=reason,
        places=None if kind == "self_loop" else "no_place",
    )


@pytest.fixture(scope="module")
def api() -> API:
    """The hand-made graph of this module.

    - ``M`` enters by a merge and leaves by a split: ``P.1`` (score 0.8) and ``Q.1`` (0.6) pass into ``M.1`` at 3 to 4;
      ``M.1`` becomes ``M.2`` at 4 to 5 (score 0.9; the step crosses from assembly 37 to 38); ``M.2`` splits into
      ``S.1`` (0.7) and ``T.1`` (0.3) at 7 to 8, and ``M`` is listed no longer from 8 on.
    - ``V`` has three versions: ``V.1`` at 1 to 2, ``V.2`` at 3 to 4 on a patch (outside the reference sequence), no
      version at 5, ``V.3`` at 6 to 9 with a scored re-mapping to itself at 7 to 8 (0.95); its symbol ``SYMV`` is
      attached to every version, the synonym ``OLDV`` to ``V.3``.
    - ``L`` has one version at every release and the symbol ``SYML``.
    - ``Y.1`` passes to ``Z.1`` at 4 to 5 (0.4) while it is re-mapped to itself (0.6): a split whose other id is ``Y``
      itself. ``W.1`` passes to ``X.1`` at 4 to 5 (0.5) while it becomes ``W.2`` (no score): a split whose other id is
      ``W``'s next version.
    """
    w = _Writer()
    w.gene("P", [(1, 1, 3)]).gene("Q", [(1, 1, 3)]).gene("M", [(1, 4, 4), (2, 5, 7)], scores={1: 0.9})
    w.event("P.1", "M.1", 3, 0.8).event("Q.1", "M.1", 3, 0.6)
    w.gene("S", [(1, 8, 9)]).gene("T", [(1, 8, 9)]).event("M.2", "S.1", 7, 0.7).event("M.2", "T.1", 7, 0.3)
    w.gene("V", [(1, 1, 2), (2, 3, 4)], scores={1: 0.7})
    graph = w.graph  # V is listed no longer at 5 and comes back as V.3 at 6
    graph.add_node("V.3", node_type="ensembl_gene", ID="V", Version="3", is_latest=False)
    w._xref("V", "V.3", "base_ensembl_gene", range(6, 10))
    graph.add_edge("V.Retired", "V.3", weight=math.nan, old_release=5, new_release=6)
    graph.add_edge("V.3", "V.3", weight=1.0, old_release=6, new_release=math.inf)
    w.event("V.3", "V.3", 7, 0.95)
    w.xref("SYMV", "V.1", "HGNC Symbol", range(1, 3)).xref("SYMV", "V.2", "HGNC Symbol", range(3, 5))
    w.xref("SYMV", "V.3", "HGNC Symbol", range(6, 10)).xref(
        "synonym_id::OLDV", "V.3", "synonym_id::HGNC Symbol", range(6, 10)
    )
    w.gene("L", [(1, 1, 9)]).xref("SYML", "L.1", "HGNC Symbol", ALL)
    w.gene("Y", [(1, 1, 9)]).gene("Z", [(1, 5, 9)]).event("Y.1", "Y.1", 4, 0.6).event("Y.1", "Z.1", 4, 0.4)
    w.gene("W", [(1, 1, 4), (2, 5, 9)]).gene("X", [(1, 5, 9)]).event("W.1", "X.1", 4, 0.5)
    w.transcript("ENST1.1", "L.1", ALL)
    store = graph._frozen()
    index = store.index
    store.places = _Places.of(
        {
            (index["V.1"], 37, "1", 1_000, 2_000, 1): mask(range(1, 3)),
            (index["V.2"], 37, "HSCHR1_CTG1", 500, 1_600, 1): mask(range(3, 5)),
            (index["V.3"], 38, "1", 1_100, 2_400, -1): mask(range(6, 10)),
        }
    )
    store.non_reference[index["V.2"]] = ReleaseSet.from_mask(mask(range(3, 5)))
    return API(graph)


# ---------------------------------------------------------------------------------------------- the hand-made graph


def test_an_id_that_enters_by_a_merge_and_leaves_by_a_split(api):
    """``M``: two predecessors (a merge), a new version across the assembly change, two successors (a split), retired.

    Fails if a merge or split is counted from the wrong group (the merge's other id counted on a split, or the id's
    own version change counted as a link), if a link between the id's own versions is put among its links to other ids,
    if the version change's assemblies are both read at one release, or if the retirement is the last release that
    lists the id instead of the first that no longer does.
    """
    life = api.gene_page("M")
    assert life == GeneLife(
        gene="M",
        organism="homo_sapiens",
        active=((4, 7),),
        retired=8,
        versions=(GeneVersion("M.1", ((4, 4),), (), ()), GeneVersion("M.2", ((5, 7),), (), ())),
        names=(),
        within=(step("M.1", "M.2", 4, 0.9, reason="new_version"),),
        before=(
            step("P.1", "M.1", 3, 0.8, merges=1, reason="merge"),
            step("Q.1", "M.1", 3, 0.6, merges=1, reason="merge"),
        ),
        after=(
            step("M.2", "S.1", 7, 0.7, splits=1, reason="split"),
            step("M.2", "T.1", 7, 0.3, splits=1, reason="split"),
        ),
    )
    assert life.within[0].old_assembly == 37 and life.within[0].assembly == 38


def test_the_predecessor_sees_the_same_events_from_the_other_side(api):
    """``P``'s successor link is ``M``'s predecessor link, the same step; ``S``'s predecessor is ``M``'s successor.

    Fails if a link is written from the side of the gene asked (source and target swapped walking backward) instead of
    from the event's earlier version to its later one.
    """
    assert api.gene_page("P").after == (api.gene_page("M").before[0],)
    assert api.gene_page("S").before == (api.gene_page("M").after[0],)
    assert api.gene_page("P").retired == 4 and api.gene_page("S").retired is None


def test_versions_a_gap_a_patch_and_a_scored_self_loop(api):
    """``V``: three versions, a release that lists none, a version outside the reference sequence, a self loop.

    Fails if the id's releases are taken from its first to its last version (the gap at 5 lost), if a gap is read as a
    retirement, if a version on a patch is shown on the reference sequence, if its places are read on another
    assembly than the one that serves each release, if the names of the version outside the reference are counted
    (they are not names of the gene there, as :py:meth:`idtrack.API.names_of` says), or if a scored re-mapping of a
    version to itself is lost (it is no link to another id) or counted as a new version. The new version on the patch
    lies ``outside_reference`` of the one before it: no base of the two is compared.
    """
    life = api.gene_page("V")
    assert life.active == ((1, 4), (6, 9)) and life.retired is None
    assert life.versions == (
        GeneVersion("V.1", ((1, 2),), (), (GenePlace(37, "1", 1_000, 2_000, 1, ((1, 2),), True),)),
        GeneVersion("V.2", ((3, 4),), ((3, 4),), (GenePlace(37, "HSCHR1_CTG1", 500, 1_600, 1, ((3, 4),), False),)),
        GeneVersion("V.3", ((6, 9),), (), (GenePlace(38, "1", 1_100, 2_400, -1, ((6, 9),), True),)),
    )
    assert life.names == (
        NameMatch("SYMV", "V.1", "HGNC Symbol", False, (1, 2)),
        NameMatch("SYMV", "V.3", "HGNC Symbol", False, (6, 7, 8, 9)),
        NameMatch("OLDV", "V.3", "HGNC Symbol", True, (6, 7, 8, 9)),
    )
    within = (
        dataclasses.replace(step("V.1", "V.2", 2, 0.7, reason="new_version"), places="outside_reference"),
        PathStep(
            kind="self_loop", source="V.3", target="V.3", key=1, old_release=7, new_release=8, weight=0.95,
            assembly=38, old_assembly=38, reason="self_loop",
        ),
    )  # fmt: skip
    assert life.within == within and life.before == life.after == ()


def test_one_version_without_links(api):
    """``L``: one version at every release, one name, no event; its transcript is not a gene id.

    Fails if the life of an id that never changed is not its one version over every release, or if a transcript's
    stable id is answered as a gene id.
    """
    assert api.gene_page("L") == GeneLife(
        gene="L",
        organism="homo_sapiens",
        active=((1, 9),),
        retired=None,
        versions=(GeneVersion("L.1", ((1, 9),), (), ()),),
        names=(NameMatch("SYML", "L.1", "HGNC Symbol", False, tuple(ALL)),),
        within=(),
        before=(),
        after=(),
    )
    with pytest.raises(UnknownIdentifierError, match="genes_named"):
        api.gene_page("ENST1")


def test_a_split_whose_other_id_is_the_id_itself(api):
    """``Y.1`` passes to ``Z.1`` while Ensembl re-maps it to itself; ``W.1`` passes to ``X.1`` while it becomes ``W.2``.

    Both are splits: the event's fork group names two stable ids. Fails if the other ids of a split are counted among
    the other versions' edges with the id's own continuation left out (the scored self loop of ``Y``), or if the step
    of ``W`` to its next version is not counted as a split of ``W`` too.
    """
    y = api.gene_page("Y")
    assert y.after == (step("Y.1", "Z.1", 4, 0.4, splits=1, reason="split"),)
    assert y.within == (step("Y.1", "Y.1", 4, 0.6, kind="self_loop", reason="self_loop", key=1),)
    w = api.gene_page("W")
    assert w.after == (step("W.1", "X.1", 4, 0.5, splits=1, reason="split"),)
    assert w.within == (step("W.1", "W.2", 4, None, splits=1, reason="split"),)


def test_with_and_without_version_the_answer_is_the_id_as_a_whole(api):
    """``V``, ``V.1`` and ``V.3`` give one life; a version the graph does not hold is refused with the ones it holds.

    Fails if a version given narrows the answer to that version, or if an unknown version is answered with another
    version's life.
    """
    assert api.gene_page("V.1") == api.gene_page("V.3") == api.gene_page("V")
    with pytest.raises(UnknownVersionError) as raised:
        api.gene_page("V.7")
    assert raised.value.versions == ("V.1", "V.2", "V.3")


@pytest.mark.parametrize(
    ("value", "error", "words"),
    [
        ("NOPE", UnknownIdentifierError, "not an Ensembl gene id"),
        ("SYML", UnknownIdentifierError, "genes_named"),
        ("V.Void", InvalidArgumentError, "Void"),
        ("V.Retired", InvalidArgumentError, "Retired"),
        ("", UnknownIdentifierError, "not an Ensembl gene id"),
    ],
)
def test_what_is_no_gene_id_is_refused_as_the_other_look_ups_refuse_it(api, value, error, words):
    """A name, an unknown string and the graph's marks of birth and retirement are refused, never answered.

    Fails if a name is looked up as a gene (a page per name is :py:meth:`idtrack.API.genes_named`'s), or if a mark of
    the history is answered as a version.
    """
    with pytest.raises(error, match=words):
        api.gene_page(value)


@pytest.mark.wrong_argument_type
def test_a_number_is_a_type_error_naming_gene(api):
    """Fails if a number is looked up (or refused as an unknown id) instead of refused as a wrong type."""
    with pytest.raises(ArgumentTypeError) as raised:
        api.gene_page(5)  # type: ignore[arg-type]
    assert raised.value.argument == "gene"


def test_a_life_is_strict_json_and_reads_back_equal(api):
    """Fails if a field of a life is not plain JSON (a release set, an infinite release, NaN) or does not read back."""
    for gene in ("M", "V", "L", "Y", "W"):
        life = api.gene_page(gene)
        assert GeneLife.from_dict(json.loads(json.dumps(life.to_dict(), allow_nan=False))) == life


def test_names_of_an_id_without_version_names_every_version_and_at_a_release_the_one_listed(api):
    """``names_of("V")``: the names of every version; at a release, those of the version listed there, or none.

    Fails if an id without version is refused (it names its versions), if a release narrows the answer to another
    version than the one listed there, if a release that lists no version answers with a neighbour's names, or if an
    id with a version answers otherwise than its version's look-up.
    """
    every = api.names_of("V")
    assert every == sorted(api.names_of("V.1") + api.names_of("V.3"), key=lambda m: (m.database, m.synonym, m.name))
    assert {m.gene for m in every} == {"V.1", "V.3"}  # V.2 lies on a patch: no name counts there
    assert api.names_of("V", 6) == api.names_of("V.3", 6) == api.graph.names_of("V.3", 6) != []
    assert api.names_of("V", 1) == api.names_of("V.1", 1) != [] and api.names_of("V", 5) == []
    assert api.names_of("V.1") == api.graph.names_of("V.1")
    with pytest.raises(UnknownVersionError):
        api.names_of("V.7")
    with pytest.raises(UnknownIdentifierError):
        api.names_of("SYML")
    with pytest.raises(UnknownReleaseError):
        api.names_of("V", 99)


# ------------------------------------------------------------------------------- the graphs of the cut real tables


@pytest.fixture(scope="module", params=ORGANISMS)
def world(request, real_world):
    """The graph of pig and of human built from the cut tables, with what Ensembl's tables say."""
    return real_world(request.param)


def _listed(world) -> dict[str, dict[int, int]]:
    """``{gene id: {release: version}}`` of every gene id the gene rows of the graph's releases list (Ensembl's tables).

    Each release is read on the assembly that serves it.
    """
    found: dict[str, dict[int, int]] = {}
    for release in world.api.releases():
        for gene, version in world.genes_at(release).items():
            found.setdefault(gene, {})[release] = version
    return found


def _releases(ranges) -> list[int]:
    """The releases of inclusive ranges."""
    return [r for first, last in ranges for r in range(first, last + 1)]


def test_versions_releases_and_retirement_are_ensembls_gene_rows(world):
    """Every gene id of the cut: its versions, the releases of each and of the id, and the release that drops it.

    Read against the gene rows of every release, on the assembly that serves it. Fails if a version's releases are
    taken from its first to its last listing over a gap, if a release on another assembly is counted, if a version is
    missing or invented, or if the retirement is not the first release of the graph after the id's last listing.
    """
    api = world.api
    releases = api.releases()
    for gene, listed in _listed(world).items():
        life = api.gene_page(gene)
        expected: dict[str, list[int]] = {}
        for release, version in sorted(listed.items()):
            expected.setdefault(f"{gene}.{version}", []).append(release)
        assert {v.gene: _releases(v.active) for v in life.versions} == expected, gene
        assert _releases(life.active) == sorted(listed), gene
        last = max(listed)
        assert life.retired == (None if last == releases[-1] else releases[releases.index(last) + 1]), gene


def test_places_and_regions_outside_the_reference_are_ensembls(world):
    """Every version's place at each of its releases, and whether it lies outside the reference sequence there.

    Read against the gene rows (region, start, end, strand) and the regions Ensembl marks ``non_ref``, per release on
    the assembly that serves it. Fails if a place of another assembly is shown, if a place is dated by the version's
    releases instead of its own, or if a gene on a patch, a haplotype or an LRG record is shown on the reference.
    """
    api = world.api
    for gene in _listed(world):
        for version in api.gene_page(gene).versions:
            held = {
                r: (p.assembly, p.region, p.start, p.end, p.strand, p.reference)
                for p in version.places
                for r in _releases(p.releases)
            }
            outside = set(_releases(version.non_reference))
            expected, beside = {}, set()
            for release in _releases(version.active):
                assembly = world.backbone[release]
                region, start, end, strand = world.ensembl.places(assembly, release)[gene]
                out = gene in world.ensembl.non_reference_genes(assembly, release)
                expected[release] = (assembly, region, start, end, strand, not out)
                if out:
                    beside.add(release)
            assert held == expected, version.gene
            assert outside == beside, version.gene


def _event_rows(world) -> list[tuple[str, int, str, int, float, int]]:
    """Ensembl's gene events between versions its gene rows list: ``(old id, version, new id, version, score, session)``.

    Read from the stable id events of the graph's last release on the assembly that serves it (each core database holds
    the whole history); a birth or a deletion (one side empty) is no event between two versions.
    """
    listed = _listed(world)
    last = world.api.releases()[-1]
    rows = world.ensembl.events(world.backbone[last], last)
    columns = ("old_stable_id", "old_version", "new_stable_id", "new_version", "score", "mapping_session_id")
    return [
        (str(o), int(ov), str(n), int(nv), float(s), int(session))
        for o, ov, n, nv, s, session in zip(*(rows[c] for c in columns), strict=True)
        if isinstance(o, str) and isinstance(n, str) and o in listed and n in listed
    ]


def _group(rows, session: int, side: str, stable_id: str, version: int, listed: dict, other_release: int) -> set[str]:
    """The stable ids an event's fork (``side="old"``) or merge group (``"new"``) names, from Ensembl's tables.

    The other ends of the session's events from (into) the version, and the id itself where its gene rows list another
    version of it at the other release of the step (a new version is an event of the id with itself).
    """
    if side == "old":
        found = {n for o, ov, n, _, _, s in rows if s == session and (o, ov) == (stable_id, version)}
    else:
        found = {o for o, _, n, nv, _, s in rows if s == session and (n, nv) == (stable_id, version)}
    if listed[stable_id].get(other_release, version) != version:
        found.add(stable_id)
    return found


def test_links_are_ensembls_stable_id_events_at_the_release_step_their_versions_fit(world):
    """Every link that enters or leaves a gene id is one of Ensembl's events between two ids, and every such event is one.

    Each link is placed at the release step at which its earlier version is listed and its later version is listed at
    the next release of the graph; its score is the event's (Ensembl's score 0 is no score); its splits and merges are
    the other ids that Ensembl's events of its mapping session name beside it (a new version of an id counts as an
    event of the id with itself). Fails if a link is invented or lost, put on the wrong side, placed at another release
    step, given another event's score, or if its splits and merges count rows of other sessions, or leave out the id's
    own continuation.
    """
    api = world.api
    releases = api.releases()
    listed = _listed(world)
    rows = _event_rows(world)
    sessions: dict[tuple, set[int]] = {}
    for o, ov, n, nv, _, session in rows:
        sessions.setdefault((o, ov, n, nv), set()).add(session)
    expected_links = {(o, n) for o, _, n, _, _, _ in rows if o != n}
    seen: set[tuple[str, str]] = set()
    checked_groups = 0
    for gene in listed:
        life = api.gene_page(gene)
        for side, steps in (("before", life.before), ("after", life.after)):
            for found in steps:
                (old, old_version), (new, new_version) = (ids.split(n) for n in (found.source, found.target))
                assert (old if side == "after" else new) == gene and old != new, (gene, found)
                assert releases.index(found.new_release) == releases.index(found.old_release) + 1, found
                assert listed[old][found.old_release] == int(old_version), found
                assert listed[new][found.new_release] == int(new_version), found
                exact = (old, int(old_version), new, int(new_version))
                scores = {score for *row, score, _ in rows if tuple(row) == exact}
                assert len(scores) == 1, found
                assert found.weight == (None if scores == {0.0} else pytest.approx(scores.pop())), found
                if len(sessions[exact]) == 1:
                    (session,) = sessions[exact]
                    fork = _group(rows, session, "old", old, int(old_version), listed, found.new_release)
                    merge = _group(rows, session, "new", new, int(new_version), listed, found.old_release)
                    assert (found.splits, found.merges) == (len(fork) - 1, len(merge) - 1), (found, fork, merge)
                    checked_groups += 1
                seen.add((old, new))
    assert seen == expected_links
    assert checked_groups


def test_the_ids_own_events_are_its_version_changes_and_ensembls_re_mappings(world):
    """The events between an id's own versions: every new version its gene rows show, and Ensembl's scored re-mappings.

    A new version is every release step at which the gene rows list the id at both releases with two versions; its
    score is Ensembl's event of the two versions, where there is one. A ``self_loop`` is an event of Ensembl that maps a
    version to itself; Ensembl re-maps one version to itself in several sessions with their own scores, so a step's
    score is that of the session recorded at the step's releases where Ensembl records one there. Fails if a version
    change is lost or placed at another step, if it takes another event's or another session's score, or if a
    re-mapping of a version to itself is invented.
    """
    api = world.api
    releases = api.releases()
    listed = _listed(world)
    rows = _event_rows(world)
    last = releases[-1]
    recorded = world.ensembl.events(world.backbone[last], last)
    at_step: dict[tuple, set[float]] = {}  # (id, version, id, version, old release, new release) -> scores
    columns = ("old_stable_id", "old_version", "new_stable_id", "new_version", "old_release", "new_release", "score")
    for o, ov, n, nv, old, new, score in zip(*(recorded[c] for c in columns), strict=True):
        if isinstance(o, str) and o == n:
            at_step.setdefault((o, int(ov), n, int(nv), int(old), int(new)), set()).add(float(score))
    for gene, versions in listed.items():
        life = api.gene_page(gene)
        changes = {
            (f"{gene}.{versions[a]}", f"{gene}.{versions[b]}", a, b)
            for a, b in zip(releases, releases[1:])
            if a in versions and b in versions and versions[a] != versions[b]
        }
        assert {
            (s.source, s.target, s.old_release, s.new_release) for s in life.within if s.kind == "history"
        } == changes
        for found in life.within:
            _, version = ids.split(found.source)
            target_version = int(ids.split(found.target)[1])
            pair = (gene, int(version), gene, target_version)
            scores = {score for o, ov, n, nv, score, _ in rows if (o, ov, n, nv) == pair}
            if found.kind == "self_loop":
                assert found.source == found.target and scores, found
            if found.weight is not None:
                here = at_step.get((*pair, found.old_release, found.new_release))
                assert here == {found.weight} if here else found.weight in scores, (found, here, scores)


def test_a_life_is_what_the_graphs_other_look_ups_say(world):
    """Every gene id of the cut: the life is the graph's versions, ranges, names and events of each version, each once.

    Fails if a version's names are not :py:meth:`idtrack.API.names_of`'s, if an event of a version is lost or held
    twice, or if a version of the id that the graph holds is left out.
    """
    api = world.api
    graph = api.graph
    for gene in _listed(world):
        life = api.gene_page(gene)
        names = tuple(v.gene for v in life.versions)
        assert names == tuple(n for n in graph.versions_of(gene) if graph.node_type(n) == ids.GENE)
        assert sorted(life.names, key=repr) == sorted((m for n in names for m in api.names_of(n)), key=repr)
        events = {(e.old, e.new, e.old_release) for n in names for e in graph.gene_events(n)}
        events |= {(e.old, e.new, e.old_release) for n in names for e in graph.gene_events(n, reverse=True)}
        steps = life.within + life.before + life.after
        assert len(set(steps)) == len(steps)
        assert {(s.source, s.target, s.old_release) for s in steps} == events
        for version in life.versions:
            assert version.non_reference == graph.non_reference_releases(version.gene).ranges()
            assert GeneLife.from_dict(json.loads(json.dumps(life.to_dict(), allow_nan=False))) == life


def test_names_of_an_id_without_version_on_the_cut_tables(world):
    """Every gene id of the cut: without a release, its versions' names; at each release, the listed version's.

    The version listed at a release is read from Ensembl's gene rows. Fails if an id without version answers other
    names than its versions' look-ups, or, at a release, another version's.
    """
    api, graph = world.api, world.api.graph
    for gene, listed in _listed(world).items():
        versions = [v.gene for v in api.gene_page(gene).versions]
        assert sorted(api.names_of(gene), key=repr) == sorted(
            (m for v in versions for m in graph.names_of(v)), key=repr
        )
        for release in (min(listed), max(listed)):
            assert api.names_of(gene, release) == api.names_of(f"{gene}.{listed[release]}", release), (gene, release)


# ------------------------------------------------------------------------------------------ the documentation's page

PAGE = Path(__file__).resolve().parents[2] / "docs" / "genes.rst"
needs_page = pytest.mark.skipif(not PAGE.is_file(), reason="docs/ is not beside the tests")


def _blocks(kind: str) -> list[str]:
    """The code blocks of a kind (``python``, ``text``) of the page, in order, without their indentation."""
    found = re.findall(rf"\.\. code-block:: {kind}\n\n((?:(?:    .*)?\n)+)", PAGE.read_text(encoding="utf-8"))
    return [textwrap.dedent(block).strip("\n") + "\n" for block in found]


@needs_page
def test_the_pages_example_prints_what_the_page_shows(real_world):
    """The example of ``docs/genes.rst`` runs as written on the human graph of the cut tables and prints its output.

    The graph is the one the page opens by name; every line after it runs as written. Fails if the
    page shows another life of its gene than the call returns, or if its code does not run.
    """
    world = real_world("homo_sapiens")
    (code,), output = _blocks("python"), _blocks("text")
    load = "api = API."
    assert sum(line.startswith(load) for line in code.splitlines()) == 1
    code = "\n".join(line for line in code.splitlines() if not line.startswith(load))
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(code, {"api": world.api})  # noqa: S102 - the page's own example
    assert printed.getvalue() == output[0]


def test_a_conversion_that_walks_an_event_holds_the_pages_step(real_world):
    """The page's claim: every history step of the example's conversion from 75 is the page's step of that event.

    Fails if the page's links are written otherwise than a conversion's history steps (another direction, another
    count of splits or merges, another reason, key or score).
    """
    api = real_world("homo_sapiens").api
    life = api.gene_page("ENSG00000255800")
    walked = [
        s for s in api.convert("ENSG00000255800", from_release=75, explain=True).path.steps if s.kind == "history"
    ]
    assert sorted(walked, key=repr) == sorted((s for s in life.after if s.old_release == 75), key=repr)
