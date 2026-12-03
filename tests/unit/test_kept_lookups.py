"""The look-ups a loaded graph keeps made: kept or made afresh, they give the same values and the same answers.

A table of places keeps the places of the nodes read last (:py:meth:`idtrack.graph.store._Places.of_node`). On the
graphs of real organisms built from the cut tables of ``tests/data/real``: every node's places read through the kept
look-up are those made afresh, and conversions answer the same, in every field, whether the kept places were made by
the same conversions in another order or not made at all.
"""

from __future__ import annotations

import copy
import pickle  # noqa: S403 - a table pickled and read back by the test itself

import pytest

from tests._real_tables import ORGANISMS, SNAPSHOT, tables_path

AVAILABLE = [organism for organism in ORGANISMS if tables_path(organism).is_file()]


def _tables(api):
    store = api.graph._frozen()
    return store, (store.places, store.carried)


@pytest.mark.parametrize("organism", AVAILABLE)
def test_the_places_kept_are_the_places_made_afresh(real_world, organism):
    """Every node's places, read twice through the kept look-up, are the places made from the table's rows."""
    store, tables = _tables(real_world(organism).api)
    for table in tables:
        for node in range(store.n):
            made = table._of_node(node)
            assert table.of_node(node) == made
            assert table.of_node(node) == made  # the second read is the kept one


@pytest.mark.parametrize("organism", AVAILABLE)
def test_answers_do_not_depend_on_the_places_kept(real_world, organism):
    """Conversions answer the same, every field, with the places kept by the same conversions in reverse or by none."""
    world = real_world(organism)
    api = world.api
    _, tables = _tables(api)
    releases = sorted(world.backbone)
    queries = [(gene, release) for release in (releases[0], SNAPSHOT) for gene in sorted(world.genes_at(release))[:40]]
    for table in tables:
        table._recent.cache_clear()
    cold = [api.convert(gene, from_release=release).to_dict() for gene, release in queries]
    warm = [api.convert(gene, from_release=release).to_dict() for gene, release in reversed(queries)][::-1]
    assert warm == cold
    for table in tables:
        table._recent.cache_clear()
    assert [api.convert(gene, from_release=release).to_dict() for gene, release in queries] == cold


@pytest.mark.parametrize("organism", AVAILABLE)
def test_a_table_of_places_is_copied_and_pickled_without_its_kept_places(real_world, organism):
    """A copy or a pickle of a table reads the same places and keeps its own."""
    store, tables = _tables(real_world(organism).api)
    for table in tables:
        for other in (copy.deepcopy(table), pickle.loads(pickle.dumps(table))):  # noqa: S301 - a pickle made here
            assert other._recent is not table._recent
            assert [other.of_node(node) for node in range(store.n)] == [table.of_node(node) for node in range(store.n)]
