#!/usr/bin/env python3

# Kemal Inecik
# k.inecik@gmail.com

"""The tables of a graph file that the builder computes beside its nodes and edges.

Each function makes one stored table of the graph file from what the build already holds (Ensembl's tables through
the managers, the history edges, the packed store): the fork and merge groups of the gene-level events
(:py:func:`history_groups`). Every table is a tuple of NumPy arrays with the dtypes, shapes and row orders the graph
layer reads (:py:mod:`idtrack.graph.store`). Node numbers are positions in the graph's sorted node names; a release
mask is a row of 64-bit words, lowest word first, bit ``r`` set for release ``r``, and every mask of one graph has the
same number of words (:py:func:`mask_words`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from idtrack import ids
from idtrack.errors import IntegrityError

# ---------------------------------------------------------------------------------------------- release masks


def mask_words(releases: Iterable[int]) -> int:
    """Return the number of 64-bit words of every release mask of a graph: enough for its highest release.

    Args:
        releases: The releases of the graph.

    Returns:
        int: ``highest release // 64 + 1`` (2 for a graph that ends at a release between 64 and 127).
    """
    return max((int(r) for r in releases), default=0) // 64 + 1


def masks_of(masks: Sequence[int], words: int) -> np.ndarray:
    """Return release masks (Python integers) as rows of ``words`` 64-bit words, lowest word first.

    Args:
        masks: Bit ``r`` set for release ``r``.
        words: The number of words (:py:func:`mask_words`).

    Returns:
        numpy.ndarray: uint64 ``[len(masks), words]``.

    Raises:
        IntegrityError: If a mask holds a release beyond the words.
    """
    rows = np.zeros((len(masks), words), dtype=np.uint64)
    for row, mask in enumerate(masks):
        if int(mask) >> (64 * words):
            raise IntegrityError(f"A release mask needs more than {words} words of 64 bits.")
        for word in range(words):
            rows[row, word] = (int(mask) >> (64 * word)) & 0xFFFFFFFFFFFFFFFF
    return rows


def bits_of(releases: np.ndarray, words: int) -> np.ndarray:
    """Return one release mask per row with the single bit of that row's release set.

    Args:
        releases: Releases, one per row.
        words: The number of words.

    Returns:
        numpy.ndarray: uint64 ``[len(releases), words]``.
    """
    releases = np.asarray(releases, dtype=np.int64)
    rows = np.zeros((len(releases), words), dtype=np.uint64)
    if len(releases):
        if int(releases.min()) < 0 or int(releases.max()) >= 64 * words:
            raise IntegrityError(f"A release lies outside a mask of {words} words of 64 bits.")
        rows[np.arange(len(releases)), releases >> 6] = np.left_shift(np.uint64(1), (releases & 63).astype(np.uint64))
    return rows


def grouped_masks(keys: Sequence[np.ndarray], masks: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Return the distinct rows of some key columns, ascending, with the union of the masks of each.

    Args:
        keys: Integer columns of equal length; the rows are ordered by the first, then the second, ...
        masks: uint64 ``[n, words]``, one per row.

    Returns:
        tuple: The key columns of the distinct rows (ascending, in the order of ``keys``) and their masks.
    """
    n = len(masks)
    words = masks.shape[1] if masks.ndim == 2 else 1
    if not n:
        return [np.asarray(k, dtype=np.int64)[:0] for k in keys], np.zeros((0, words), dtype=np.uint64)
    columns = [np.asarray(k, dtype=np.int64) for k in keys]
    order = np.lexsort(tuple(reversed(columns)))
    columns = [c[order] for c in columns]
    sorted_masks = masks[order]
    change = np.zeros(n, dtype=bool)
    change[0] = True
    for c in columns:
        change[1:] |= c[1:] != c[:-1]
    starts = np.flatnonzero(change)
    return [c[starts] for c in columns], np.bitwise_or.reduceat(sorted_masks, starts, axis=0)


# ---------------------------------------------------------------------------------------------- 1.1 history groups


class HistoryGroups(NamedTuple):
    """The fork and merge groups of the gene-level events (graph format, section 1.1).

    Attributes:
        h_fork: int32 ``[H]``, aligned with the history rows (``h_old``): the fork group of an event edge, ``-1`` for
            an edge that is no event edge.
        hf_size: int32 ``[F]``: per fork group, the number of distinct new stable ids its events name.
        h_merge: int32 ``[H]``: the merge group of an event edge, ``-1`` likewise.
        hm_size: int32 ``[M]``: per merge group, the number of distinct old stable ids its events name.
    """

    h_fork: np.ndarray
    hf_size: np.ndarray
    h_merge: np.ndarray
    hm_size: np.ndarray


def is_event_edge(old: str, new: str, new_release: float) -> bool:
    """Tell whether a history edge is an event edge: between two gene versions, ending at a release.

    An event edge joins two versions (neither end the mark of a birth, ``<id>.Void``, or of a retirement,
    ``<id>.Retired``) and has a new release (the self-loop of an id of the snapshot release has none): an event between
    two stable ids, an id's event onto itself, or a change of version of one id.

    Args:
        old: The old end's node name.
        new: The new end's node name.
        new_release: The new release (``math.inf`` or ``-1`` on the self-loops of the snapshot release).

    Returns:
        bool: Whether the edge is an event edge.
    """
    if new_release == math.inf or new_release == -1:
        return False
    return all(ids.is_versioned_name(name) and ids.split(name)[1] not in ids.SENTINEL_VERSIONS for name in (old, new))


def _groups(key_node: np.ndarray, release: np.ndarray, other: np.ndarray, event: np.ndarray) -> tuple:
    """Number the groups of ``(key node, release)`` ascending and count the distinct ``other`` of each."""
    group = np.full(len(key_node), -1, dtype=np.int32)
    if not event.any():
        return group, np.zeros(0, dtype=np.int32)
    keys = (key_node[event].astype(np.int64) << 16) | release[event].astype(np.int64)
    distinct, inverse = np.unique(keys, return_inverse=True)
    group[event] = inverse.astype(np.int32)
    pairs = np.unique((inverse.astype(np.int64) << 32) | other[event].astype(np.int64))
    size = np.bincount((pairs >> 32).astype(np.int64), minlength=len(distinct)).astype(np.int32)
    return group, size


def history_groups(history_edges: Sequence[tuple], number: Mapping[str, int]) -> HistoryGroups:
    """Return the fork and merge groups of the gene-level events.

    A fork group holds the event edges that leave the versions of one old stable id at one release step (one
    ``old_release``); its size is the number of distinct new stable ids they name, the old id itself counted where the
    group holds its event onto itself or its change of version. A merge group holds the event edges that enter the
    versions of one new stable id at one release step, sized by the distinct old stable ids. A group of size above 1 is
    a fork (a merge); a merge is the fork of a walk to an earlier release. Groups are numbered ascending by the node
    number of the stable id's base gene node, then the release.

    Args:
        history_edges: The keyed history edges of :py:meth:`idtrack.build.GraphMaker.history` in the order of the
            graph's history rows: ``(old, new, old release, new release, weight, key)``.
        number: The node number of every node name of the graph (the base gene nodes among them).

    Returns:
        HistoryGroups: The four arrays.

    Raises:
        IntegrityError: If the stable id of an event edge has no base gene node.
    """
    n = len(history_edges)
    event = np.zeros(n, dtype=bool)
    old_base = np.zeros(n, dtype=np.int64)
    new_base = np.zeros(n, dtype=np.int64)
    old_release = np.zeros(n, dtype=np.int64)
    new_release = np.zeros(n, dtype=np.int64)
    for row, edge in enumerate(history_edges):
        old, new, old_at, new_at = edge[0], edge[1], edge[2], edge[3]
        if not is_event_edge(old, new, new_at):
            continue
        event[row] = True
        for name, column in ((old, old_base), (new, new_base)):
            stable_id = ids.split(name)[0]
            found = number.get(stable_id)
            if found is None:
                raise IntegrityError(f"The gene {stable_id!r} of the history edge {old} → {new} has no base gene node.")
            column[row] = found
        old_release[row], new_release[row] = int(old_at), int(new_at)
    h_fork, hf_size = _groups(old_base, old_release, new_base, event)
    h_merge, hm_size = _groups(new_base, new_release, old_base, event)
    return HistoryGroups(h_fork, hf_size, h_merge, hm_size)


__all__ = [
    "HistoryGroups",
    "bits_of",
    "grouped_masks",
    "history_groups",
    "is_event_edge",
    "mask_words",
    "masks_of",
]
