#!/usr/bin/env python3
"""The rules of a conversion, each tested on the graphs of real organisms against Ensembl's own tables.

A conversion that starts and ends at one release has nothing to do with the id history: what it must return is
written in Ensembl's tables of that release. So the first part of this module asks such conversions for a spread
of releases (the first and the last, both sides of every change of assembly, every seventh in between) and
compares each answer with the cut tables themselves, read by ``tests._real_tables.Ensembl``:

* a gene converted into a database gives the identifiers that the database has for the gene at that release, as
  the database wrote them at that release, and a gene without one is named itself, flagged;
* an identifier read as an id of a named database stands for the genes that this database attaches it to; the
  best answer is the gene that most databases attach the identifier to, and genes equal in that are a tie;
* an identifier read without a database stands for the genes of every database, by the same rule.

The second part holds the rules that need a particular case (the hyper-connectivity threshold, the strict engine
and the flagged fall-back of the API, the miRBase name of a miRNA gene, the suffix of an accession, a dataset whose
database is named, and, for human, the copies of a gene outside the reference sequence); each case is taken from the
tables or from the truth file (``tests/data/real/<organism>.truth.jsonl``), never from what idtrack answered.
"""

from __future__ import annotations

import collections
from functools import lru_cache

import numpy as np
import pandas as pd
import pytest

from idtrack import ids, organisms, settings
from idtrack.errors import InactiveAtReleaseError, UnknownVersionError
from idtrack.results import SHARED_IDENTIFIER_RULES_TAKEN
from idtrack.settings import GraphSettings, SearchSettings
from tests._real_tables import ORGANISMS, SNAPSHOT, RealTables, fold, read_truth, tables_path, truth_path, verdict
from tests._results import first_note, release_given, release_inferred, release_read, shared_identifier_links

SYNONYM = ids.SYNONYM_PREFIX
AVAILABLE = [organism for organism in ORGANISMS if tables_path(organism).is_file()]


@lru_cache(maxsize=None)
def spread_of_releases(organism: str) -> tuple[int, ...]:
    """Return the releases at which the same-release conversions are asked."""
    indices = RealTables.load(organism).indices
    releases_of = {int(a): set(payload["releases"]) for a, payload in indices.items()}
    serving = {}
    for release in sorted(set().union(*releases_of.values())):
        if release <= SNAPSHOT:
            serving[release] = next(
                a for a in organisms.assemblies_by_priority(organism) if release in releases_of.get(a, ())
            )
    releases = sorted(serving)
    edges = {
        r
        for r in releases
        if serving.get(r + 1, serving[r]) != serving[r] or serving.get(r - 1, serving[r]) != serving[r]
    }
    return tuple(sorted({releases[0], releases[-1], *releases[::7]} | edges))


SPREAD = [
    pytest.param(organism, release, id=f"{organism}:{release}")
    for organism in AVAILABLE
    for release in spread_of_releases(organism)
]


class Release:
    """What Ensembl's tables say at one release of the graph, on the assembly that serves it."""

    def __init__(self, world, release: int):
        """Read the genes and the selected cross references of the release."""
        self.release = release
        self.assembly = world.backbone[release]
        self.genes = world.genes_at(release)
        self.outside = world.ensembl.non_reference_genes(self.assembly, release)
        # decision 95: the Y copies of pseudoautosomal genes, apart beside the genes they copy on X
        self.twins = world.ensembl.y_twins(self.assembly, release)
        self.ids_of_gene: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
        self.genes_of_id: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
        self.databases_of: dict[str, dict[str, set[str]]] = collections.defaultdict(
            lambda: collections.defaultdict(set)
        )
        self.attached: dict[str, set[tuple[str, str, str]]] = collections.defaultdict(set)
        for gene, name, value, kind, form in world.ensembl.links(self.assembly, release):
            if kind == "id" and world.ensembl.selected(form, name, self.assembly, release):
                self.ids_of_gene[(gene, name)].add(value)
                self.genes_of_id[(value, name)].add(gene)
                self.databases_of[value.lower()][gene].add(name)
                self.attached[value.lower()].add((gene, form, name))
        self.databases = sorted({name for _gene, name in self.ids_of_gene})
        # I144: the genes whose display name (gene.display_xref_id) an identifier is at the release, letter case
        # ignored (the graph keeps one node per identifier), where the graph keeps the identifier on the gene
        self.displayed: dict[str, set[str]] = collections.defaultdict(set)
        for gene, _database, value in world.ensembl.display_names(self.assembly, release):
            if value.lower() in self.databases_of and gene in self.databases_of[value.lower()]:
                self.displayed[value.lower()].add(gene)

    def nearest_form_has_every_database(self, value: str) -> bool:
        """Tell whether, for each gene, the databases that attach an identifier to it do so on one form.

        An identifier can be attached to a gene itself and, by another database, to one of its transcripts or
        translations (old releases list a protein accession on the gene and on its translation). ``False`` when
        some gene has a database only on a form further from the gene than another database's.
        """
        order = {"gene": 0, "transcript": 1, "translation": 2}
        for gene in {owner for owner, _form, _database in self.attached[value.lower()]}:
            mine = [(order[form], database) for owner, form, database in self.attached[value.lower()] if owner == gene]
            nearest = min(depth for depth, _database in mine)
            if {database for depth, database in mine if depth == nearest} != {database for _depth, database in mine}:
                return False
        return True

    def node(self, gene: str) -> str:
        """Return a gene id with its version of the release."""
        return f"{gene}.{self.genes[gene]}"

    def answer(self, owners: set[str], value: str) -> tuple[set[str], set[str], set[str]]:
        """Return the genes an identifier stands for, the best of them, and the copies reported apart.

        Copies outside the reference sequence leave an answer that holds a gene of the reference sequence, and so do
        the Y copies of pseudoautosomal genes beside a gene on X (decision 95); among the genes left, those whose
        display name the identifier is at the release come first (I144), and of those the best are those that most
        databases attach the identifier to.
        """
        reference = owners - self.outside
        reference -= {gene for gene in reference if self.twins.get(gene, set()) & reference}
        kept = reference or owners
        displayed = kept & self.displayed[value.lower()]
        support = {gene: len(self.databases_of[value.lower()][gene]) for gene in displayed or kept}
        best = {self.node(gene) for gene, count in support.items() if count == max(support.values())}
        apart = {self.node(gene) for gene in owners - reference} if reference else set()
        return {self.node(gene) for gene in kept}, best, apart


def at(world, release: int) -> Release:
    """Return the view of a release, kept with the world of the session."""
    views = world.__dict__.setdefault("release_views", {})
    if release not in views:
        views[release] = Release(world, release)
    return views[release]


def sample(items: list, count: int) -> list:
    """Return ``count`` items spread evenly over a sorted list."""
    return items[:: max(1, len(items) // count)][:count]


# --------------------------------------------------------------------------- one release, read from the tables


@pytest.mark.parametrize("organism, release", SPREAD)
def test_gene_gets_the_ids_a_database_has_for_it_at_the_target_release(real_world, organism, release):
    """The final conversion returns Ensembl's cross references of that release, spelt as written there.

    Also at releases of an earlier assembly, whose databases are those of that assembly. A database that writes
    one identifier of a gene in two letter cases at one release is answered with one of the two spellings.
    """
    world = real_world(organism)
    view = at(world, release)
    api = world.api
    own = ("ensembl_gene", "base_ensembl_gene")
    finals = [d for d in api.final_databases(release) if not d.startswith(SYNONYM) and d not in own]
    # every database of the assembly may be asked for; one that has nothing at this release answers for no gene
    assert set(view.databases) <= set(finals)
    elsewhere = sorted(set(finals) - set(view.databases))[:1]

    wrong = []
    asked = 0
    for database in view.databases + elsewhere:
        having = sorted(gene for gene, name in view.ids_of_gene if name == database)
        lacking = sorted(set(view.genes) - set(having))
        for gene in sample(having, 6) + lacking[:1]:
            expected = view.ids_of_gene.get((gene, database), set())
            node = view.node(gene)
            result = api.convert(node, from_release=release, to_release=release, to_database=database)
            asked += 1
            got = list(result.targets("all"))
            if expected:
                right = (
                    set(got) <= expected
                    and {i.lower() for i in got} == {i.lower() for i in expected}
                    and len({i.lower() for i in got}) == len(got)
                    and (result.final_database, result.no_target) == (database, False)
                    and all(
                        gene_node == node for gene_node, _target in [[c.gene, c.target] for c in result.view("all")]
                    )
                )
            else:
                right = (got, result.final_database, result.no_target) == ([node], "ensembl_gene", True)
            if not right:
                wrong.append((database, node, sorted(expected), got, result.final_database, result.no_target))
    assert not wrong, wrong[:10]
    assert asked >= 20


@pytest.mark.parametrize("organism, release", SPREAD)
def test_id_of_a_named_database_stands_for_the_genes_of_that_database(real_world, organism, release):
    """A named database says which genes an identifier means; every database's support decides between them.

    ``strategy="all"`` returns the genes that the named database attaches the identifier to at the release;
    ``strategy="best"`` the one that most databases attach it to, and several only when nothing tells them apart
    (a tie). Copies outside the reference sequence are reported apart.
    """
    world = real_world(organism)
    view = at(world, release)
    api = world.api
    wrong = []
    asked = ties = 0
    for database in [d for d in api.external_databases() if not d.startswith(SYNONYM)]:
        ids = sorted(value for value, name in view.genes_of_id if name == database)
        shared = [value for value in ids if len(view.genes_of_id[(value, database)]) > 1]
        for value in sample(ids, 5) + shared[:4]:
            everyone, best, apart = view.answer(view.genes_of_id[(value, database)], value)
            arguments = dict(from_release=release, to_release=release, from_database=database)
            all_of_them = api.convert(value, **arguments)
            the_best = api.convert(value, **arguments)
            asked += 1
            ties += len(best) > 1
            right = (
                set(list(all_of_them.targets("all"))) == everyone
                and set(list(all_of_them.alternative_locus_genes)) == apart
                and set(list(the_best.targets("best"))) == best
                and the_best.tie is (len(best) > 1)
                and list(the_best.targets("best")) == sorted(list(the_best.targets("best")))
                and list(the_best.from_databases) == [database]
                and (release_read(the_best), the_best.read_at_fallback) == (release, False)
                and the_best.graph_id.lower() == value.lower()
            )
            if not right:
                wrong.append(
                    (
                        database,
                        value,
                        sorted(best),
                        list(the_best.targets("best")),
                        the_best.tie,
                        list(all_of_them.targets("all")),
                    )
                )
    assert not wrong, wrong[:10]
    assert asked >= 20


@pytest.mark.parametrize("organism, release", SPREAD)
def test_id_without_a_named_database_stands_for_the_genes_of_every_database(real_world, organism, release):
    """Without a database an identifier stands for every gene that some database attaches it to at the release.

    The best answer is the gene with the most databases behind it; a symbol that two databases give to two genes
    with equal support is a tie, flagged, in ascending order of id. Asked for the identifiers that the tables
    write exactly so and in one letter case only (how another spelling is matched is tested with the truth file).
    """
    world = real_world(organism)
    view = at(world, release)
    api = world.api
    wrong = []
    asked = 0
    for database in view.databases:
        ids = sorted(value for value, name in view.genes_of_id if name == database)
        shared = [value for value in ids if len(view.databases_of[value.lower()]) > 1]
        for value in sample(ids, 5) + shared[:4]:
            match, here, databases = world.ensembl.meaning(value, release)
            if match != "exact" or not here:
                continue
            everyone, best, apart = view.answer(set(view.databases_of[value.lower()]), value)
            all_of_them = api.convert(value, from_release=release, to_release=release)
            the_best = api.convert(value, from_release=release, to_release=release)
            asked += 1
            right = (
                set(list(all_of_them.targets("all"))) == everyone
                and set(list(all_of_them.alternative_locus_genes)) == apart
                and list(the_best.targets("best")) == sorted(best)
                and the_best.tie is (len(best) > 1)
                and (the_best.match, the_best.graph_id) == ("exact", value)
                and sorted(list(the_best.from_databases)) == sorted(databases or ())
            )
            if not right:
                wrong.append(
                    (
                        value,
                        sorted(best),
                        list(the_best.targets("best")),
                        the_best.tie,
                        list(all_of_them.targets("all")),
                    )
                )
    assert not wrong, wrong[:10]
    assert asked >= 20


@pytest.mark.parametrize("organism, release", SPREAD)
def test_every_gene_id_of_a_release_is_itself_at_that_release(real_world, organism, release):
    """A gene id, with its version or without, converted to a release at which it exists, is that gene.

    Without ``from_release`` an id that exists at the target release is read there, also when the target is an
    old release and the id has later versions. Every gene of the release is asked, in both spellings.
    """
    world = real_world(organism)
    api = world.api
    genes = world.genes_at(release)
    assert len(genes) >= 20
    wrong = []
    for gene, version in genes.items():
        node = f"{gene}.{version}"
        for identifier in (node, gene):
            free = api.convert(identifier, to_release=release)
            given = api.convert(identifier, from_release=release, to_release=release)
            for result, inferred, strategy in ((free, True, "best"), (given, False, "all")):
                if gene.startswith("LRG_"):
                    # decision 96: an LRG id answers the gene its record describes, the record listed apart
                    right = (
                        result.match == "lrg:exact"
                        and node in result.alternative_locus_genes
                        and result.targets(strategy)
                        and not any(t.startswith("LRG_") for t in result.targets(strategy))
                    )
                    if not right:
                        wrong.append((identifier, inferred, list(result.targets(strategy)), release_read(result)))
                    continue
                right = (
                    list(result.targets(strategy)) == [node]
                    and [[c.gene, c.target] for c in result.view(strategy)] == [[node, node]]
                    and (result.graph_id, result.match) == (identifier, "exact")
                    and (release_read(result), release_inferred(result)) == (release, inferred)
                    and not (result.tie or len(result.targets(strategy)) > 1 or result.read_at_fallback)
                    and result.final_database == "ensembl_gene"
                )
                if not right:
                    wrong.append((identifier, inferred, list(result.targets(strategy)), release_read(result)))
    assert not wrong, wrong[:10]


@pytest.mark.parametrize("organism", AVAILABLE)
def test_gene_id_that_exists_at_the_target_release_is_its_own_answer(real_world, organism):
    """Whatever lies between two releases, an id that Ensembl has at both is answered with itself.

    Every gene of the tables is asked from its first release to its last, back, and from a release in between
    (also over the changes of assembly): the best answer is the id with its version of the target release, alone
    and not as a tie, or first in the first exception's tie within one assembly; in the view ``"all"`` of the same
    search it is the first of the genes returned, and every other gene there is one of the target release. The one
    exception is the copy rule: where the id lies outside the reference sequence at the target release and the
    statements name the gene it copies, it is listed apart and is no candidate, and the answer is genes of the target
    release.
    """
    world = real_world(organism)
    api = world.api
    releases_of: dict[str, list[int]] = collections.defaultdict(list)
    for release in sorted(world.backbone):
        for gene in world.genes_at(release):
            releases_of[gene].append(release)
    wrong = []
    asked = versions_changed = 0
    for gene, releases in sorted(releases_of.items()):
        if gene.startswith("LRG_"):
            continue  # decision 96: an LRG id answers the gene its record describes (test_every_gene_id_...)
        first, last, middle = releases[0], releases[-1], releases[len(releases) // 2]
        for source, target in {(first, last), (last, first), (middle, last), (first, middle)}:
            if source == target:
                continue
            node = f"{gene}.{world.genes_at(target)[gene]}"
            versions_changed += world.genes_at(source)[gene] != world.genes_at(target)[gene]
            result = api.convert(gene, from_release=source, to_release=target)
            best, everyone = list(result.targets("best")), list(result.targets("all"))
            asked += 1
            there = world.genes_at(target)
            # the first exception: within one assembly, the id and the one gene that holds strictly more of its
            # transcripts of the release read tie, the id first, and the note says so
            first_exception = (
                len(best) == 2
                and result.tie is True
                and result.assembly_relation == "same"
                and "id_kept_content_moved" in result.note_codes()
            )
            if node in result.alternative_locus_genes:
                # the copy rule: the id is a copy at the target release, beside the gene it copies
                outside = world.ensembl.non_reference_genes(world.backbone[target], target)
                if not (
                    gene in outside
                    and best
                    and node not in everyone
                    and all(there.get(other.rpartition(".")[0]) == int(other.rpartition(".")[2]) for other in everyone)
                ):
                    wrong.append((gene, source, target, best, everyone[:3]))
                continue
            if not (
                (best == [node] and result.tie is False or best[:1] == [node] and first_exception)
                and everyone[:1] == [node]
                and [c.target for c in result.view("best")] == best
                and [c.target for c in result.view("all")][: len(result.view("best"))] == best
                and release_read(result) == source
                # whatever else the history reaches is a gene of the target release
                and all(there.get(other.rpartition(".")[0]) == int(other.rpartition(".")[2]) for other in everyone)
            ):
                wrong.append((gene, source, target, best, everyone[:3]))
    assert not wrong, wrong[:10]
    assert asked >= 500 and versions_changed >= 100


def one_session_fates(world) -> list[tuple[int, str, dict[str, float], int]]:
    """Return the ids that one mapping session replaced by several ids, or merged from several, read from the tables.

    Each item: the release the id is read at, the id with its version, the ids it is to become at the
    neighbouring release with Ensembl's mapping score of each, and that release. Taken are the sessions between two consecutive
    releases in which the id is not mapped onto itself, exists on its side only, and every counterpart exists on
    the other side with the version of the event; forward (an id that was split) and backward (an id that was
    merged from several).
    """
    events = world.ensembl.events(world.backbone[SNAPSHOT], SNAPSHOT)
    events = events[events["new_release"] == events["old_release"] + 1]
    events = events[events["old_stable_id"].notna() & events["new_stable_id"].notna()]
    found = []
    for (old_release, new_release), session in events.groupby(["old_release", "new_release"]):
        old_release, new_release = int(old_release), int(new_release)
        if old_release not in world.backbone or new_release not in world.backbone:
            continue
        sides = (
            ("old", "new", old_release, new_release),  # forward: what an id of the old release became
            ("new", "old", new_release, old_release),  # backward: what an id of the new release was made from
        )
        for this, other, here, there in sides:
            genes_here, genes_there = world.genes_at(here), world.genes_at(there)
            for identifier, rows in session.groupby(f"{this}_stable_id"):
                version = int(rows[f"{this}_version"].iloc[0])
                partners = {
                    f"{row[f'{other}_stable_id']}.{int(row[f'{other}_version'])}": float(row["score"])
                    for _, row in rows.iterrows()
                }
                if (
                    len(partners) < 2
                    or identifier in set(rows[f"{other}_stable_id"])
                    or genes_here.get(identifier) != version
                    or identifier in genes_there
                    or rows[f"{this}_version"].nunique() != 1
                    or any(genes_there.get(p.rpartition(".")[0]) != int(p.rpartition(".")[2]) for p in partners)
                    or any(p.rpartition(".")[0] in genes_here for p in partners)
                ):
                    continue
                found.append((here, f"{identifier}.{version}", partners, there))
    return found


@pytest.mark.parametrize("organism", AVAILABLE)
def test_split_or_merged_id_goes_to_every_counterpart_as_a_tie(real_world, organism):
    """An id that one session split into several ids: the record names all of them, and the answer is their tie.

    Read from Ensembl's events: the counterparts of the id in the session and the mapping score of each. The record's
    answer is every counterpart (backward in time the same holds for an id that was made from several), each with
    Ensembl's score on its row of evidence. The best answer is all of them as a tie (rule B): no kind below the record
    separates recorded successors, and Ensembl's score chooses none. Counterparts on patches and haplotypes are reported
    apart when a counterpart of the reference sequence exists (the genes of the human MHC haplotypes).
    """
    world = real_world(organism)
    api = world.api
    cases = one_session_fates(world)
    forward = [case for case in cases if case[3] > case[0]]
    backward = [case for case in cases if case[3] < case[0]]
    assert len(forward) >= 5 and len(backward) >= 5
    wrong = []
    for here, identifier, counterparts, there in cases:
        result = api.convert(identifier, from_release=here, to_release=there, explain=True)
        # counterparts outside the reference sequence leave an answer that holds a gene of the reference sequence
        outside = world.ensembl.non_reference_genes(world.backbone[there], there)
        copies = {p for p in counterparts if p.rpartition(".")[0] in outside}
        apart = copies if len(copies) < len(counterparts) else set()
        partners = {p: score for p, score in counterparts.items() if p not in apart}
        rows = {row.gene: row for row in result.evidence if row.kind == "gene_record"}
        best = set(result.genes)
        if not (
            set(result.record_answer or ()) - apart == set(partners)
            and set(result.alternative_locus_genes) == apart
            and all(p in rows and abs(rows[p].events[-1][4] - partners[p]) < 1e-9 for p in partners)
            and best == set(partners)
            and result.decided_by == ("tie" if len(partners) > 1 else "record")  # one left beside the copies set apart
            and all(shared_identifier_links(result, c) == (0, 0) for c in result.view("all"))
        ):
            wrong.append((here, there, identifier, counterparts, sorted(best), result.decided_by))
    assert not wrong, wrong[:5]


@pytest.mark.parametrize("organism, release", SPREAD)
def test_transcripts_and_translations_stand_for_their_gene_of_the_release(real_world, organism, release):
    """A transcript or translation id of a release, with its version or without, converts to its gene there."""
    world = real_world(organism)
    api = world.api
    genes = world.genes_at(release)
    products = world.ensembl.products(world.backbone[release], release)
    wrong = []
    asked = 0
    for form in ("transcript", "translation"):
        for identifier in sample(sorted(products[form]), 25):
            version, gene = products[form][identifier]
            node = f"{gene}.{genes[gene]}"
            for typed in (f"{identifier}.{version}", identifier):
                result = api.convert(typed, from_release=release, to_release=release)
                asked += 1
                if not (
                    list(result.targets("all")) == [node]
                    and result.graph_id == f"{identifier}.{version}"
                    and release_read(result) == release
                    and not (result.status in ("not_found", "unknown_version"))
                ):
                    wrong.append((typed, node, list(result.targets("all")), result.graph_id))
    assert not wrong, wrong[:10]
    assert asked >= 40


def ids_attached_on_several_forms(world) -> list[tuple[int, str, list[str]]]:
    """Return ``(release, identifier, databases)`` of the identifiers that reach a gene through several forms.

    Read from the tables at the releases of the spread: an identifier that one database attaches to a gene and
    another to a transcript or translation of the same gene, written in one way and matched exactly.
    """
    found = []
    for release in spread_of_releases(world.organism):
        view = at(world, release)
        for value in sorted({written for written, _database in view.genes_of_id}):
            match, here, databases = world.ensembl.meaning(value, release)
            if not view.nearest_form_has_every_database(value) and match == "exact" and here:
                found.append((release, value, sorted(databases or ())))
    return found


@pytest.mark.parametrize("organism", ["sus_scrofa"] if "sus_scrofa" in AVAILABLE else [])
def test_tables_hold_ids_that_reach_a_gene_through_several_forms(real_world, organism):
    """The case of the next test exists in the tables (pig, the releases of the first assembly)."""
    assert len(ids_attached_on_several_forms(real_world(organism))) >= 2


@pytest.mark.parametrize("organism", ["sus_scrofa"] if "sus_scrofa" in AVAILABLE else [])
def test_databases_of_an_id_attached_on_several_forms_are_all_reported(real_world, organism):
    """``from_databases`` names every database through which the identifier belongs to its gene at the release.

    An identifier that one database attaches to a gene and another to its translation (pig release 63: ``O19071``
    is a UniProtKB Gene Name id of ``ENSSSCG00000005006`` and the Uniprot/SWISSPROT accession of its translation)
    is read through both, and both count as the support of the gene.
    """
    world = real_world(organism)
    wrong = []
    for release, value, databases in ids_attached_on_several_forms(world):
        result = world.api.convert(value, from_release=release, to_release=release)
        engine = world.api.engine.convert(value, from_release=release, to_release=release)
        view = at(world, release)
        support = {
            view.node(gene): len({database for owner, _form, database in view.attached[value.lower()] if owner == gene})
            for gene in {owner for owner, _form, _database in view.attached[value.lower()]}
        }
        if sorted(list(result.from_databases)) != databases or any(
            len(entry.entry_databases) != support[entry.entry_gene] for entry in engine.candidates
        ):
            wrong.append((release, value, list(result.from_databases), databases, support))
    assert not wrong, wrong[:10]


# --------------------------------------------------------------------------- a named database (decisions 33, 36)


def symbols_of(world) -> tuple[str, dict[str, tuple[set[str], set[str]]]]:
    """Return the symbol database of the snapshot and, per symbol, its best genes named and not named.

    Only symbols that the tables write in one spelling and that are matched exactly are taken.
    """
    view = at(world, SNAPSHOT)
    database = next(d for d in organisms.SYMBOL_DATABASES[world.organism] if d in view.databases)
    found = {}
    for value, name in sorted(view.genes_of_id):
        if name != database or world.ensembl.meaning(value, SNAPSHOT)[0] != "exact":
            continue
        named = view.answer(view.genes_of_id[(value, database)], value)[1]
        unnamed = view.answer(set(view.databases_of[value.lower()]), value)[1]
        found[value] = (named, unnamed)
    return database, found


@pytest.mark.parametrize("organism", AVAILABLE)
def test_naming_the_database_removes_the_ties_it_should_and_makes_none(real_world, organism):
    """Every symbol of the snapshot, read with its database named and without, against the tables.

    The tables must hold the three cases the rule is about: a symbol that another database gives to another gene
    with equal support (a tie without the database, one gene with it), a symbol whose gene in the symbol database
    is not the gene most databases give it to (two different single answers), and a symbol that the symbol
    database itself gives to several genes.
    """
    world = real_world(organism)
    database, symbols = symbols_of(world)
    cases = collections.Counter()
    for symbol, (named, unnamed) in symbols.items():
        with_database = world.api.convert(symbol, to_release=SNAPSHOT, from_database=database)
        without = world.api.convert(symbol, to_release=SNAPSHOT)
        assert (list(with_database.targets("best")), with_database.tie) == (sorted(named), len(named) > 1), symbol
        assert (list(without.targets("best")), without.tie) == (sorted(unnamed), len(unnamed) > 1), symbol
        assert list(with_database.from_databases) == [database]
        cases["tie without the database, one gene with it"] += len(unnamed) > 1 and len(named) == 1
        cases["another gene with the database than without"] += (
            len(unnamed) == 1 and len(named) == 1 and named != unnamed
        )
        cases["several genes in the symbol database"] += len(view_owners(world, symbol, database)) > 1
    assert len(symbols) > 100
    # Ensembl's display name ranks first (I144): of the ties of equal support only those where both genes or neither
    # display the symbol are left (pig: one in the cut tables)
    assert cases["tie without the database, one gene with it"] >= 1, dict(cases)
    assert cases["another gene with the database than without"] >= 2, dict(cases)
    # the symbol database of pig gives no symbol to two genes at this release; HGNC does
    assert (cases["several genes in the symbol database"] >= 2) is (organism == "homo_sapiens"), dict(cases)


def view_owners(world, symbol: str, database: str) -> set[str]:
    """Return the genes that a database attaches a symbol to at the snapshot release."""
    return at(world, SNAPSHOT).genes_of_id[(symbol, database)]


@pytest.mark.parametrize("organism", AVAILABLE)
def test_harmonizer_reads_a_dataset_in_the_database_it_is_told(real_world, organism, tmp_path):
    """``HarmonizeFeatures(from_database_by_dataset=...)``: the symbols of a dataset are read as ids of that database.

    A dataset of symbols of the snapshot release, among them every symbol on which naming the database matters,
    converted to the same symbol database. Each feature's gene is compared with the tables: with the database
    named, the gene that the database gives the symbol to (the best supported, should it give it to several);
    without, the best of all genes that carry the string (I151: the answer is a gene before it is an id of the target
    database, ``converted_no_final_id`` where it has none), a tie judged among its genes that have a symbol there,
    and ``ambiguous`` when two are equal.
    """
    ad = pytest.importorskip("anndata")
    pytest.importorskip("scipy")

    from idtrack import HarmonizeFeatures

    world = real_world(organism)
    view = at(world, SNAPSHOT)
    database, symbols = symbols_of(world)
    differing = [symbol for symbol, (named, unnamed) in symbols.items() if named != unnamed]
    names = sorted(set(differing) | set(sample(sorted(symbols), 40)))
    assert len(differing) >= 4
    path = tmp_path / "study.h5ad"
    ad.AnnData(X=np.ones((2, len(names)), dtype=np.float32), var=pd.DataFrame(index=names)).write_h5ad(path)

    def harmonized(folder, **more):
        harmonizer = HarmonizeFeatures(
            "real", {"study": str(path)}, str(tmp_path / folder), world.repository, SNAPSHOT,
            to_database=database, api=world.api, verbosity=0, **more,
        )  # fmt: skip
        table = harmonizer.feature_table("study")
        return {name: (row["status"], row["ensembl_gene"]) for name, row in table.iterrows()}

    def expected(owners, symbol):
        # the answer is first a gene, ranked as Ensembl genes (I151: a target in a database is an id of the gene
        # answered); one result has one final database, so a tie is judged among its genes that have a symbol in it
        best = view.answer(set(owners), symbol)[1]
        base = {view.node(gene): gene for gene in owners}
        named = {node for node in best if view.ids_of_gene.get((base[node], database))}
        if len(best) == 1:
            return ("converted" if named else "converted_no_final_id", next(iter(best)))
        return ("converted", next(iter(named))) if len(named) == 1 else ("ambiguous", None)

    without = harmonized("unnamed")
    named = harmonized("named", from_database_by_dataset={"study": database})
    statuses = collections.Counter()
    for symbol in names:
        pairs = (
            (named[symbol], expected(view.genes_of_id[(symbol, database)], symbol)),
            (without[symbol], expected(set(view.databases_of[symbol.lower()]), symbol)),
        )
        for (status, gene), (status_expected, gene_expected) in pairs:
            assert status == status_expected, (symbol, status, status_expected)
            assert gene == gene_expected or (gene_expected is None and pd.isna(gene)), (symbol, gene, gene_expected)
        statuses[(pairs[0][0][0], pairs[1][0][0])] += 1
        if pairs[0][1] != pairs[1][1]:
            statuses["changed by naming the database"] += 1
    # a symbol whose gene changes with the database named: where one of the genes displays the symbol, it is the
    # answer with the database named and without (I144), so fewer such symbols are left (human: one in the cut tables)
    assert statuses["changed by naming the database"] >= 1, dict(statuses)


# --------------------------------------------------------------------------- cases of the truth file


def lines(shows: str | None = None, kind: str | None = None):
    """Return the parameters of the truth lines that show a rule (``shows``) or are of a kind."""
    return [
        pytest.param(organism, query, id=f"{organism}:{query['source']}")
        for organism in AVAILABLE
        if truth_path(organism).is_file()
        for query in read_truth(organism)
        if (shows is None or query.get("shows") == shows) and (kind is None or query["kind"] == kind)
    ]


def ask(api, query, **more):
    """Ask a query of the truth file (its strategy is the view :py:func:`tests._real_tables.verdict` reads)."""
    return api.convert(
        query["id"], from_release=query["from_release"], to_release=query["to_release"],
        to_database=query["final_database"], **more,
    )  # fmt: skip


def _considered(result, nodes: set) -> list[tuple[str, str, str]]:
    """Return the bridges a conversion considered between two genes (two stable ids) through one of the nodes.

    The explained path names the ids between two genes as results name nodes (decision 56: a synonym without the
    graph's prefix, its node of kind ``synonym``), so each is read back as the graph's node through the explanation's
    nodes. Returns ``(source, target, rule)`` per bridge and node.
    """
    graph_name = {
        node.id: ids.SYNONYM_PREFIX + node.label if node.kind == "synonym" else node.id for node in result.path.nodes
    }
    return [
        (check.source, check.target, rule)
        for check in result.path.shared_identifiers
        if ids.split(check.source)[0] != ids.split(check.target)[0]
        for middle, rule in check.through
        if graph_name.get(middle, middle) in nodes
    ]


def _shown_by_one_of_two_rules(query, result, nodes: set) -> None:
    """Check that a truth line shows the rule lifted in ``result``.

    The answer is wrong, or the bridge rule of decision 72 (which the line predates) refuses the same bridge, through
    one of ``nodes``, at least once and takes none.
    """
    if verdict(query, result) is not None:
        return
    considered = _considered(result, nodes)
    assert considered, "the lifted rule changed nothing that the answer shows"
    assert all(rule not in SHARED_IDENTIFIER_RULES_TAKEN for _, _, rule in considered), considered


@pytest.mark.parametrize("organism, query", lines(shows="threshold"))
def test_id_shared_by_more_than_five_genes_at_once_is_no_bridge(real_world, organism, query):
    """A retired id that Ensembl gives no successor is not bridged through a family name to another gene.

    With the threshold of the graph (more than 5 genes at once) the answer is Ensembl's: nothing. The same graph
    read with a threshold of 20 follows the family name and returns genes that Ensembl's history does not give,
    which is what the threshold is for.
    """
    world = real_world(organism)
    assert world.api.graph.graph_settings.hyperconnective_threshold == 5
    strict = ask(world.api, query, explain=True)
    assert verdict(query, strict) is None
    family = set(world.api.graph.hyperconnective_nodes)
    assert not _considered(strict, family)  # a family name is never considered as a bridge

    import idtrack

    lenient = idtrack.API.load(
        world.api.graph_path(organism, SNAPSHOT, world.repository),
        graph_settings=GraphSettings(hyperconnective_threshold=20),
    )
    if strict.decided_by in ("content", "place", "keys"):
        # a kind of statement above the last one answers: no identifier two genes carried is asked, a family's or not
        assert ask(lenient, query).genes == strict.genes
        return
    _shown_by_one_of_two_rules(query, ask(lenient, query, explain=True), family)
    assert verdict(query, ask(world.api, query)) is None  # the setting is the loaded graph's, not the process's


@pytest.mark.parametrize("organism, query", lines(shows="clone"))
def test_clone_based_name_is_no_bridge_between_two_genes(real_world, organism, query):
    """A retired id is not carried to another gene by a clone-based name that both once had.

    Clone-based names (``AC012345.1``) name a stretch of sequence, not a gene. With them excluded from bridging
    the answer is Ensembl's; the same graph asked with these names allowed as bridges returns genes that
    Ensembl's history does not give.
    """
    import idtrack

    world = real_world(organism)
    assert any(name.startswith("Clone_based") for name in world.api.search.non_bridging_databases)
    strict = ask(world.api, query, explain=True)
    assert verdict(query, strict) is None
    if strict.decided_by in ("content", "place", "keys"):
        # a kind of statement above the last one answers: no identifier two genes carried is asked, clone-based or not
        allowed = idtrack.API(world.api.graph, search=SearchSettings(non_bridging_databases=frozenset()))
        assert ask(allowed, query).genes == strict.genes
        return

    allowed = idtrack.API(world.api.graph, search=SearchSettings(non_bridging_databases=frozenset()))
    result = ask(allowed, query, explain=True)
    # the ids a clone-based database names (the same string may also be a symbol, through which it can bridge)
    clones = {node.id for node in result.path.nodes if any(d.startswith("Clone_based") for d in node.databases)}
    _shown_by_one_of_two_rules(query, result, clones)
    assert verdict(query, ask(world.api, query)) is None  # the setting is the API's, not the process's


def born_later(world) -> tuple[str, int]:
    """Return a gene born after the first release of its assembly, and the release before its birth.

    The gene is one of the cut tables that Ensembl first lists at a release after the first one of its assembly, that
    no assembly lists at any earlier release, and that Ensembl lists at the snapshot.
    """
    releases = sorted(world.backbone)
    present = {r: set(world.ensembl.genes(world.backbone[r], r)) for r in releases}
    for before, release in zip(releases, releases[1:]):
        if world.backbone[before] != world.backbone[release]:
            continue
        for gene in sorted(present[release] - present[before]):
            if gene in present[SNAPSHOT] and all(gene not in present[r] for r in releases if r <= before):
                return gene, before
    raise AssertionError("the cut tables hold no gene born after the first release of its assembly")


@pytest.mark.parametrize("organism", AVAILABLE)
def test_engine_is_strict_about_the_release_and_the_api_falls_back_with_a_flag(real_world, organism):
    """An identifier that the graph does not hold at ``from_release``: the engine raises, the API says what it did.

    The case is from the tables: a gene asked at the release before Ensembl first lists it.
    """
    world = real_world(organism)
    gene, before = born_later(world)
    with pytest.raises(InactiveAtReleaseError) as error:
        world.api.engine.convert(gene, from_release=before, to_release=SNAPSHOT)
    assert str(before) in str(error.value)

    result = world.api.convert(gene, from_release=before, to_release=SNAPSHOT)
    version = world.ensembl.genes(world.backbone[SNAPSHOT], SNAPSHOT)[gene]
    assert list(result.targets("all")) == [f"{gene}.{version}"]
    assert (result.read_at_fallback, release_given(result)) == (True, before)
    assert release_read(result) != before and release_inferred(result) is True
    # the fall-back is the reading without a release: the same node, the same release, the same answer
    free = world.api.convert(gene, to_release=SNAPSHOT)
    assert (release_read(free), free.graph_id, list(free.targets("all"))) == (
        release_read(result),
        result.graph_id,
        list(result.targets("all")),
    )
    assert free.read_at_fallback is False


@pytest.mark.parametrize("organism, query", lines(shows="mirna_name"))
def test_mirna_name_is_read_at_its_release(real_world, organism, query):
    """A miRNA's miRBase name is a name of its gene at every release that Ensembl lists it (decision 73).

    Ensembl attaches the miRBase cross reference to the miRNA gene; read at the release asked, without a fall-back,
    the name gives the gene that the truth expects.
    """
    world = real_world(organism)
    world.api.engine.convert(query["id"], from_release=query["from_release"], to_release=query["to_release"])
    result = ask(world.api, query)
    assert release_read(result) == query["from_release"] and result.read_at_fallback is False
    assert verdict(query, result) is None


@pytest.mark.parametrize("organism, query", lines(kind="version_unknown"))
def test_engine_raises_for_a_version_that_never_existed(real_world, organism, query):
    """The engine names the versions that exist; the API reports the same facts as data (tested with the truth)."""
    world = real_world(organism)
    with pytest.raises(UnknownVersionError) as error:
        world.api.engine.convert(query["id"], to_release=query["to_release"])
    assert error.value.versions == world.api.convert(query["id"]).known_versions
    assert error.value.versions


@pytest.mark.parametrize("organism", AVAILABLE)
def test_version_suffix_is_cut_off_an_accession_and_never_off_a_symbol(real_world, organism):
    """An accession is read with the version Ensembl's cross references attached; a symbol is never cut (I140).

    ``<accession>.<version>`` of a version that a link attached at the snapshot is that accession as those links carry
    it; a version above every version attached is the latest, flagged; a version below the latest that no link
    attached is ``unknown_version`` naming the versions there are (Ensembl's ``xref.version``, read by the oracle from
    the cut tables). A symbol followed by ``.<digits>`` is no identifier.
    """
    world = real_world(organism)
    view = at(world, SNAPSHOT)
    written = world.ensembl.written(None)
    versions = world.ensembl.accession_versions()
    # decision 101: the databases whose number is an edit counter, read from the tables by the oracle
    counters = world.ensembl.edit_counter_databases(settings.VERSION_EDIT_COUNTER_SHARE)
    assert set(counters) == set(world.api.graph.edit_counter_databases())
    assert {d for d in counters if d.startswith("Uniprot/")} and not {d for d in counters if d.startswith("RefSeq")}
    by_counter = {accession for (database, accession, _node) in world.ensembl._link_versions if database in counters}
    for value in sample(sorted(a for a in by_counter if "." not in a), 8):
        result = world.api.convert(f"{value}.1", to_release=SNAPSHOT)
        plain = world.api.convert(value, to_release=SNAPSHOT)
        assert (result.match, first_note(result), result.graph_id) == (
            "version_not_judged",
            "version_not_judged",
            value,
        )
        assert list(result.targets("best")) == list(plain.targets("best")) and result.known_versions == ()
    symbol_databases = [d for d in organisms.SYMBOL_DATABASES[organism] if d in view.databases]
    assert versions and symbol_databases

    def symbol(value: str) -> bool:
        return any(
            name in symbol_databases for names in view.databases_of.get(value.lower(), {}).values() for name in names
        )

    now = sorted(
        a
        for a, per in versions.items()
        if any(SNAPSHOT in releases for releases in per.values()) and a not in by_counter
    )
    asked = 0

    def own_identifier(typed: str) -> bool:  # an identifier of its own (CCDS's label ``CCDS10027.1``): read exactly
        return any((kind, fold(typed)) in written for kind in ("id", "synonym"))

    for value in sample([a for a in now if not symbol(a) and "." not in a], 40):
        held = versions[value]
        current = max(v for v, releases in held.items() if SNAPSHOT in releases)
        if any(own_identifier(f"{value}.{v}") for v in range(1, max(held) + 2)):
            continue
        result = world.api.convert(f"{value}.{current}", to_release=SNAPSHOT)
        assert (result.match, result.graph_id, release_read(result)) == ("version", value, SNAPSHOT), value
        carriers = {gene for v, releases in held.items() if v == current for gene in releases[SNAPSHOT]}
        assert {c.gene for c in result.best} <= carriers, value
        newer = world.api.convert(f"{value}.{max(held) + 1}", to_release=SNAPSHOT)
        assert (newer.match, newer.graph_id) == ("version_newer_than_graph", value), value
        never = [v for v in range(1, max(held)) if v not in held]
        if never:
            missing = world.api.convert(f"{value}.{never[0]}", to_release=SNAPSHOT)
            assert (missing.status, missing.known_versions) == (
                "unknown_version",
                tuple(f"{value}.{v}" for v in sorted(held)),
            ), value
        asked += 1
    assert asked >= 8

    asked = 0
    for database in symbol_databases:
        for value in sample(sorted(v for v, name in view.genes_of_id if name == database), 60):
            typed = f"{value}.7"
            if any((kind, typed.lower().replace("_", "-").replace(".", "-")) in written for kind in ("id", "synonym")):
                continue  # really an identifier in another spelling
            result = world.api.convert(typed, to_release=SNAPSHOT)
            assert (
                (result.status in ("not_found", "unknown_version")),
                list(result.targets("best")),
                result.match,
            ) == (True, [], None), typed
            asked += 1
    assert asked >= 20


@pytest.mark.parametrize("organism", AVAILABLE)
def test_spelling_returned_is_that_of_the_target_release(real_world, organism):
    """A database that changed the letter case of an identifier: it is returned as written at the target release.

    The cases are read from the tables: a gene whose identifier in a database is written in one way at a release
    and in another letter case at the last release at which the database has it for the gene.
    """
    world = real_world(organism)
    history: dict[tuple[str, str, str], dict[int, set[str]]] = collections.defaultdict(dict)
    for release in sorted(world.backbone):
        view = at(world, release)
        for (gene, database), values in view.ids_of_gene.items():
            for value in values:
                history[(gene, database, value.lower())].setdefault(release, set()).add(value)
    asked = 0
    for (gene, database, _lower), spellings in sorted(history.items()):
        latest = spellings[max(spellings)]
        earlier = [r for r, written in sorted(spellings.items()) if len(written) == 1 and not written & latest]
        if len(latest) != 1 or not earlier or asked >= 25:
            continue
        release = earlier[-1]
        node = f"{gene}.{world.genes_at(release)[gene]}"
        result = world.api.convert(node, from_release=release, to_release=release, to_database=database)
        (then,), (now,) = spellings[release], latest
        assert then in list(result.targets("all")) and now not in list(result.targets("all")), (
            gene,
            database,
            release,
            then,
            now,
        )
        asked += 1
    assert asked >= 3


# --------------------------------------------------------------------------- a name before a synonym


def names_that_are_also_synonyms(world) -> list[tuple[int, str, set[str], bool]]:
    """Return the strings that are a name of one gene and a synonym of another at one release, from the tables.

    Each item: the release, the string exactly as a database writes it there as an identifier, the genes that
    carry it so written as an identifier there (a gene whose databases write it only in another letter case is not
    one of them: decision 75), and whether this is the one way in which the identifier is written at the last
    release at which a database has it (``False`` also when two databases write it in two ways there). Taken are
    the strings whose genes as a synonym are not the genes of the name, so that the reading matters.
    """
    found = world.__dict__.get("names_and_synonyms")
    if found is not None:
        return found
    views = {release: at(world, release) for release in sorted(world.backbone)}
    last_spellings: dict[str, set[str]] = {}
    for release in sorted(views):
        now: dict[str, set[str]] = collections.defaultdict(set)
        for value, _database in views[release].genes_of_id:
            now[value.lower()].add(value)  # noqa: B909 - adds to `now`, not to the iterated `genes_of_id`
        last_spellings.update(now)
    found = []
    for release, view in views.items():
        synonym_genes: dict[str, set[str]] = collections.defaultdict(set)
        for gene, name, value, kind, form in world.ensembl.links(view.assembly, release):
            if kind == "synonym" and world.ensembl.selected(form, SYNONYM + name, view.assembly, release):
                synonym_genes[value].add(gene)
        written_by: dict[str, set[str]] = collections.defaultdict(set)
        for (written, _database), genes in view.genes_of_id.items():
            written_by[written] |= genes
        for value in sorted(written_by):
            owners = written_by[value]
            if value in synonym_genes and synonym_genes[value] != owners:
                found.append((release, value, owners, last_spellings[value.lower()] == {value}))
    world.__dict__["names_and_synonyms"] = found
    return found


def read_as_names(world, cases) -> list[tuple]:
    """Ask each string at its release; return the cases that were not answered with the genes of the name."""
    wrong = []
    for release, value, owners, _same in cases:
        expected = at(world, release).answer(owners, value)[0]
        result = world.api.convert(value, from_release=release, to_release=release)
        if set(list(result.targets("all"))) != expected or str(result.match).startswith("synonym"):
            wrong.append((release, value, sorted(expected), list(result.targets("all")), result.match))
    return wrong


@pytest.mark.parametrize("organism", AVAILABLE)
def test_name_of_one_gene_wins_over_the_same_string_as_a_synonym_of_another(real_world, organism):
    """A string that is a name of one gene and a synonym of another at the release asked about is the name.

    Each step of the matching is tried on names and then on synonyms. The cases are read from the tables: a
    database writes the string as an identifier of a gene at the release, another gene has exactly that string as
    a synonym at the same release, and the identifier is still written so at its last release.
    """
    world = real_world(organism)
    cases = [case for case in names_that_are_also_synonyms(world) if case[3]]
    assert len({value for _release, value, _owners, _same in cases}) >= 5
    assert not read_as_names(world, cases)
    # the tables also hold the case of the next test: such a name written in another letter case today
    assert any(not case[3] for case in names_that_are_also_synonyms(world))


@pytest.mark.parametrize("organism", AVAILABLE)
def test_name_written_otherwise_today_still_wins_over_a_synonym_at_its_release(real_world, organism):
    """The same rule for a name that is written otherwise, or in two ways, at its last release.

    At the release asked about a database writes the string exactly as typed for one gene, and another gene has
    it as a synonym; at its last release the identifier is written in another letter case, or two databases
    write it in two letter cases (the graph then names it by one of them). The step "exact" is judged against
    how the databases wrote the name at the release asked about, so the string is the name there (pig: ``PRR2``
    at release 82 is NCBI's name of one gene and a synonym of another, and the node is ``prr2`` after UniProt's
    spelling of today).
    """
    world = real_world(organism)
    cases = [case for case in names_that_are_also_synonyms(world) if not case[3]]
    assert cases
    assert not read_as_names(world, cases)


# --------------------------------------------------------------------------- copies outside the reference sequence

HUMAN = [organism for organism in AVAILABLE if organism == "homo_sapiens"]


@pytest.mark.parametrize("organism", HUMAN)
def test_copies_outside_the_reference_sequence_are_reported_apart(real_world, organism):
    """A symbol of a gene of the reference sequence and of its copies on patches, haplotypes and LRG records.

    Which genes lie outside the reference sequence is Ensembl's ``non_ref`` mark of their sequence region, read
    from the tables of the target release (the last release, and the last release of GRCh37). Every symbol of the
    symbol database that a copy carries is asked: the genes of the reference sequence are the answer, in both
    strategies, and the copies are listed in ``alternative_locus_genes``; a symbol that only copies carry is
    answered with them, and nothing is listed apart.
    """
    world = real_world(organism)
    api = world.api
    database = "HGNC Symbol"
    last_of_earlier = max(r for r, assembly in world.backbone.items() if assembly != world.backbone[SNAPSHOT])
    cases = collections.Counter()
    for release in (SNAPSHOT, last_of_earlier):
        view = at(world, release)
        assert view.outside, release
        for (value, name), owners in sorted(view.genes_of_id.items()):
            copies = owners & view.outside
            if name != database or not copies or world.ensembl.meaning(value, release)[0] != "exact":
                continue
            everyone, best, apart = view.answer(owners, value)
            for strategy, expected in (("all", everyone), ("best", best)):
                result = api.convert(value, from_release=release, to_release=release, from_database=database)
                assert set(list(result.targets(strategy))) == expected, (release, value, strategy)
                assert list(result.alternative_locus_genes) == sorted(apart), (release, value, strategy)
                assert not set(list(result.alternative_locus_genes)) & set(list(result.targets(strategy)))
            # the ids of a copy in the target database are no answer for the gene: the symbol comes back once
            named = api.convert(
                value, from_release=release, to_release=release, from_database=database, to_database=database
            )
            assert list(named.targets("best")) == [value] and list(named.alternative_locus_genes) == sorted(apart)
            if owners - copies:
                cases[(release, "reference gene and a copy on a patch or haplotype")] += any(
                    not gene.startswith("LRG_") for gene in copies
                )
                cases[(release, "reference gene and an LRG record")] += any(gene.startswith("LRG_") for gene in copies)
            else:
                cases[(release, "copies only")] += 1
    assert cases[(SNAPSHOT, "reference gene and a copy on a patch or haplotype")] >= 3, dict(cases)
    assert cases[(SNAPSHOT, "reference gene and an LRG record")] >= 3, dict(cases)
    assert cases[(SNAPSHOT, "copies only")] >= 1, dict(cases)
    assert cases[(last_of_earlier, "reference gene and a copy on a patch or haplotype")] >= 2, dict(cases)


@pytest.mark.parametrize("organism", HUMAN)
def test_copy_asked_by_its_own_id_is_the_answer(real_world, organism):
    """A gene on a patch or a haplotype, asked by its id, is itself, and nothing is listed apart.

    An LRG record's id answers the gene of the reference sequence the record describes, the record itself listed
    apart (decision 96).
    """
    world = real_world(organism)
    view = at(world, SNAPSHOT)
    asked = collections.Counter()
    for gene in sorted(view.outside):
        node = view.node(gene)
        for identifier in (node, gene, gene.lower()):
            result = world.api.convert(identifier, to_release=SNAPSHOT)
            if gene.startswith("LRG_"):
                described = list(result.targets("all"))
                assert described and node not in described and node in result.alternative_locus_genes, identifier
                assert result.match.startswith("lrg:"), identifier
                assert all(target not in view.outside for target in described), identifier
            else:
                assert (list(result.targets("all")), list(result.alternative_locus_genes)) == ([node], []), identifier
        asked["LRG record" if gene.startswith("LRG_") else "gene on a patch or haplotype"] += 1
    assert asked["LRG record"] >= 3 and asked["gene on a patch or haplotype"] >= 5


@pytest.mark.parametrize("organism", HUMAN)
def test_id_that_lay_outside_the_reference_sequence_at_the_target_release_is_set_apart_only_beside_its_gene(
    real_world, organism
):
    """An id that Ensembl has on a patch of the earlier assembly and on a chromosome today, converted back.

    The mark of a copy counts at the target release. The queried id's own version there is set apart as a copy only
    beside the gene it copies among the genes the statements name, as any copy is (so that the gene and its transcripts
    are answered alike): then it is listed apart and is no candidate, the gene it copies answers, and the note
    ``read_as_copy`` says so. Elsewhere it is the best answer, the first of all answers, and not listed apart. Asked
    for its own release, the copy answers itself (rule G).
    """
    world = real_world(organism)
    api = world.api
    today = at(world, SNAPSHOT)
    own, apart = 0, 0
    for release in sorted(world.backbone):
        if world.backbone[release] == world.backbone[SNAPSHOT]:
            continue
        genes = world.genes_at(release)
        beside = world.ensembl.non_reference_genes(world.backbone[release], release)
        for gene in sorted(beside & set(today.genes) - today.outside):
            if gene.startswith("LRG_"):
                continue
            node = f"{gene}.{genes[gene]}"
            # rule G: asked for the release read, the copy answers itself (the table of that release)
            same = api.convert(gene, from_release=release, to_release=release)
            assert (list(same.targets("best")), same.decided_by) == ([node], "same_release"), (gene, release)
            result = api.convert(gene, from_release=SNAPSHOT, to_release=release)
            everyone = list(result.targets("all"))
            if node in result.alternative_locus_genes:
                assert node not in everyone and result.genes and node not in result.genes, (gene, release)
                assert "read_as_copy" in result.note_codes(), (gene, release)
                apart += 1
            else:
                assert (list(result.targets("best")), result.tie) == ([node], False), (gene, release)
                assert everyone[0] == node, (gene, release)
                own += 1
    assert own + apart >= 5 and own >= 1, (own, apart)


@pytest.mark.parametrize("organism", HUMAN)
def test_frozen_parallel_assembly_supplies_nothing_at_a_release_the_primary_assembly_serves(real_world, organism):
    """GRCh37 is still listed at the releases of GRCh38, frozen; what it says there is no part of an answer.

    Read from the tables of both assemblies at releases of GRCh38: a gene that has the same id and version on both,
    and an identifier that a database gives it on GRCh37 only. Converted into that database at that release, the
    gene gets what GRCh38 says and never the identifier of the frozen assembly.
    """
    world = real_world(organism)
    api = world.api
    primary = world.backbone[SNAPSHOT]
    others = sorted({int(a) for a in world.tables.indices} - {primary})
    asked = 0
    for release in [r for r in spread_of_releases(organism) if world.backbone[r] == primary]:
        view = at(world, release)
        for other in others:
            if release not in world.ensembl.releases(other):
                continue
            there = world.ensembl.genes(other, release)
            taken = 0
            for gene, name, value, kind, form in world.ensembl.links(other, release):
                if kind != "id" or not world.ensembl.selected(form, name, other, release) or name not in view.databases:
                    continue
                if gene not in view.genes or view.genes[gene] != there.get(gene):
                    continue  # another version on the frozen assembly: another node of the graph
                here = {written.lower() for written in view.ids_of_gene.get((gene, name), ())}
                if value.lower() in here or taken >= 25:
                    continue
                result = api.convert(view.node(gene), from_release=release, to_release=release, to_database=name)
                found = {target.lower() for target in list(result.targets("all"))} if not result.no_target else set()
                assert found == here, (release, gene, name, value)
                taken += 1
            asked += taken
    assert asked >= 20
