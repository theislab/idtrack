"""The explained path of a conversion: the steps the search took, typed, and the nodes they pass, as data.

The search records each path as a tuple of raw steps: ``(source, target, key)`` for a history edge,
``(source, target, 0, release)`` for a cross-reference edge used at a release (``None`` for the final hop of
confidence 1), and ``(None, gene, None)`` for a gene that is its own answer. :py:class:`PathBuilder` turns them into
:py:class:`idtrack.results.PathStep` and :py:class:`idtrack.results.PathNode` records with what the graph says about
each (releases, scores, splits and merges, databases and assemblies, where each gene lies and whether a history step
moves it), every step and node once per conversion, and the bridges the search considered with the rule that took or
refused each (:py:class:`idtrack.results.SharedIdentifierCheck`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

from idtrack import ids
from idtrack.errors import IntegrityError
from idtrack.graph import genes
from idtrack.results import ExplainedPath, GenePlace, PathNode, PathStep, SharedIdentifierCheck

if TYPE_CHECKING:
    from idtrack.graph.graph import TheGraph


def _finite(value: float) -> int | None:
    return None if value is None or (isinstance(value, float) and not math.isfinite(value)) else int(value)


def history_counts(
    graph: TheGraph, kind: str, earlier: str, later: str, old_release: int, new_release: int
) -> tuple[int, int, str]:
    """Return the splits, the merges and the reason of a step of Ensembl's gene history, as its stored groups state them.

    The one rule of every history step IDTrack shows (an explained path's and :py:meth:`idtrack.API.gene_page`'s),
    whichever way a walk passes it. For an event between two versions, the splits are the other stable ids of its fork
    group (the events that leave the earlier version's stable id at the release step) and the merges the other stable
    ids of its merge group (the events that enter the later version's stable id there); nothing is counted again from
    the edges, so an id that Ensembl maps to itself at the same step, by a new version or a scored re-mapping, is one of
    the group's ids (an id that also passed to another id split; an id that another id passed into had a merge). An
    event's score, given or not, does not change its groups.

    A birth (``<id>.Void``), a retirement (``<id>.Retired``) and a return after a retirement are no events and in no
    group: a step with such an end (a walk passes a retirement and the return of the id) counts the stable ids of the
    fork group that leaves its earlier version at the release step, and of the merge group that enters its later
    version there, where the graph stores one, else none. A scored re-mapping of a version to itself (``self_loop``) is
    no split and no merge.

    Args:
        graph: The graph.
        kind: ``"history"`` or ``"self_loop"``.
        earlier: The step's earlier version (the event's old side, whichever way the walk goes).
        later: Its later version.
        old_release: The last release of the earlier side.
        new_release: The first release of the later side.

    Returns:
        tuple[int, int, str]: The splits, the merges and the reason (a key of
        :py:data:`idtrack.results.STEP_REASONS`).
    """
    if kind == "self_loop":
        return 0, 0, "self_loop"
    leaving = [e for e in graph.gene_events(earlier) if e.old_release == old_release and e.old != e.new]
    event = next((e for e in leaving if e.new == later), None)
    if event is not None:
        splits, merges = event.fork_size - 1, event.merge_size - 1
    else:  # a step with a mark of birth or retirement at one end: the groups beside it
        entering = [e for e in graph.gene_events(later, reverse=True) if e.new_release == new_release]
        splits = leaving[0].fork_size if leaving else 0
        merges = entering[0].merge_size if entering else 0
    if splits and merges:
        reason = "split_and_merge"
    elif splits:
        reason = "split"
    elif merges:
        reason = "merge"
    elif ids.split(earlier)[0] == ids.split(later)[0]:
        reason = "new_version"
    else:
        reason = "replaced"
    return splits, merges, reason


class PathBuilder:
    """Collect the steps and nodes of every candidate of one conversion.

    Args:
        graph: The graph.
        reverse: Whether the walk goes back in time (a history step ``(u, v, key)`` then follows the edge
            ``v -> u``).
        to_release: The target release.
    """

    def __init__(self, graph: TheGraph, reverse: bool, to_release: int):
        """Start an empty explanation."""
        self.graph = graph
        self.reverse = reverse
        self.to_release = to_release
        self._steps: list[PathStep] = []
        self._step_index: dict[tuple, int] = {}
        self._nodes: dict[str, PathNode] = {}
        self._serving = graph.serving_assembly
        # The releases each assembly serves, as bit masks (``serving_assembly`` read the other way round).
        self._serving_masks = tuple((int(assembly), releases.mask) for assembly, releases in graph.serving_line.items())
        self._last = graph.snapshot_release
        self._real: dict[str, bool] = {}
        self._facts: dict[str, genes.GeneFacts] = {}
        self._places: dict[str, tuple] = {}
        self._bridges: tuple[SharedIdentifierCheck, ...] = ()
        self._refused: list[PathStep] = []

    # ------------------------------------------------------------------ nodes

    def _node(self, name: str) -> None:
        if name in self._nodes:
            return
        graph = self.graph
        node_type = graph.node_type(name)
        kind = str(node_type)
        databases: tuple[str, ...] = ()
        active: tuple = ()
        assemblies: tuple[int, ...] = ()
        non_reference: tuple = ()
        places: tuple[GenePlace, ...] = ()
        if node_type == ids.EXTERNAL:
            if name.startswith(ids.SYNONYM_PREFIX):
                kind = "synonym"
            found: set[str] = set()
            for _, connection in graph.xref_edges(name):
                found.update(database for database, _, _ in connection.items)
            databases = tuple(sorted(found))
        elif node_type == ids.GENE and self._is_real(name):
            ranges = graph.active_ranges(name)
            active = tuple((int(a), _finite(b)) for a, b in ranges)
            alive = 0  # the releases of the ranges up to the last release of the graph, as a bit mask
            for a, b in ranges:
                low, high = int(a), int(min(b, self._last))
                if high >= low:
                    alive |= (1 << (high + 1)) - (1 << low)
            assemblies = tuple(sorted(assembly for assembly, served in self._serving_masks if served & alive))
            outside = graph.non_reference_releases(name)
            non_reference = outside.ranges()
            places = tuple(
                GenePlace(
                    assembly=int(place.assembly),
                    region=str(place.region),
                    start=int(place.start),
                    end=int(place.end),
                    strand=int(place.strand),
                    releases=place.releases.ranges(),
                    reference=not place.releases.mask & outside.mask,
                )
                for place in self._places_of(name)
            )
        self._nodes[name] = PathNode(
            id=name,
            kind=kind,
            label=name,
            databases=databases,
            active=active,
            assemblies=assemblies,
            non_reference=non_reference,
            places=places,
        )

    def _is_real(self, name: str) -> bool:
        """Whether a backbone node is a gene id with a version (not ``<id>.Void`` or ``<id>.Retired``)."""
        real = self._real.get(name)
        if real is None:
            real = self._real[name] = self.graph.version(name) not in ids.SENTINEL_VERSIONS
        return real

    # ------------------------------------------------------------------ steps

    def _history(self, kind: str, source: str, target: str, key: int) -> PathStep:
        graph = self.graph
        # The walk's step (u, v) follows the edge u -> v forward in time and v -> u backward.
        tail, head = (target, source) if self.reverse else (source, target)
        edge = next((e for e in graph.history_edges(tail) if e[0] == head and e[4] == key), None)
        if edge is None:  # pragma: no cover - the search only takes edges of the graph
            raise IntegrityError(f"No history edge {tail} -> {head} (key {key}) in the graph.")
        _, old, new, weight, _ = edge
        splits, merges, reason = history_counts(graph, kind, tail, head, old, new)
        weight_value = None if weight != weight else float(weight)
        new_release = _finite(new)
        old_release = _finite(old)
        relation = None
        if kind == "history" and self._is_real(tail) and self._is_real(head):
            relation = genes.relation(self._place_facts(tail), self._place_facts(head))
        return PathStep(
            kind=kind,
            source=source,
            target=target,
            key=int(key),
            old_release=old_release,
            new_release=new_release,
            weight=weight_value,
            splits=splits,
            merges=merges,
            assembly=None if new_release is None else self._assembly(new_release),
            old_assembly=None if old_release is None else self._assembly(old_release),
            reason=reason,
            places=relation,
        )

    def _places_of(self, name: str) -> tuple:
        """The places of a gene, read once per conversion (for its node and for the history steps it is on)."""
        found = self._places.get(name)
        if found is None:
            found = self._places[name] = self.graph.places(name)
        return found

    def _place_facts(self, name: str) -> genes.GeneFacts:
        """The facts of a gene version for :py:func:`idtrack.graph.genes.relation`, read once: the engine's facts."""
        found = self._facts.get(name)
        if found is None:
            found = self._facts[name] = genes.facts_of_nodes(self.graph, [name])
        return found

    def _assembly(self, release: int) -> int | None:
        assembly = self._serving.get(release)
        return None if assembly is None else int(assembly)

    def _xref(self, kind: str, source: str, target: str, release: int | None) -> PathStep:
        graph = self.graph
        connection = graph.connection(source, target) or graph.connection(target, source)
        databases: tuple[str, ...] = ()
        assembly = None
        if release is not None:
            assembly = self._assembly(release)
            if connection is not None:
                databases = tuple(
                    sorted(
                        {
                            database
                            for database, edge_assembly, releases in connection.items
                            if release in releases and (assembly is None or int(edge_assembly) == assembly)
                        }
                    )
                )
        elif connection is not None:
            databases = tuple(sorted({d for d, _, _ in connection.items}))
        reason = "final_other_release" if kind == "final" and release is None else kind
        if kind in ("shared_identifier_out", "shared_identifier_in"):
            kind = "shared_identifier"  # both sides of the link are one kind of step; the reason says which side
        return PathStep(
            kind=kind,
            source=source,
            target=target,
            key=None,
            release=None if release is None else int(release),
            databases=databases,
            assembly=assembly,
            reason=reason,
        )

    def _add(self, raw: tuple, kind: str) -> int:
        token = (kind, *raw)
        index = self._step_index.get(token)
        if index is not None:
            return index
        if kind == "identity":
            step = PathStep(kind="identity", source=None, target=raw[1], reason="identity")
        elif kind == "statement":
            # the gene read to a gene another kind of statement names: its facts are the candidate's rows of evidence
            step = PathStep(kind=raw[2], source=raw[0], target=raw[1], release=self.to_release, reason=raw[2])
        elif kind in ("history", "self_loop"):
            step = self._history(kind, raw[0], raw[1], raw[2])
        else:
            step = self._xref(kind, raw[0], raw[1], raw[3])
        for name in (step.source, step.target):
            if name is not None:
                self._node(name)
        index = len(self._steps)
        self._steps.append(step)
        self._step_index[token] = index
        return index

    def _inward(self, source: str, target: str) -> bool:
        """Whether a cross-reference step walks towards the gene (along the edge ``source -> target``)."""
        return any(other == target for other, _ in self.graph.xref_edges(source))

    def search_path(self, raw_path: tuple[Any, ...]) -> tuple[int, ...]:
        """Return the indices of the steps of a path from the identifier to a gene.

        Args:
            raw_path: The engine's steps.

        Returns:
            tuple[int, ...]: Indices into :py:attr:`steps`.
        """
        indices = []
        # A path from a gene (a gene id with version as the query) has no entry steps: a cross-reference step that
        # leaves it is a bridge. Any other query enters through cross-reference steps up to its first gene.
        first = raw_path[0] if raw_path else None
        seen_gene = first is not None and first[0] is not None and self.graph.is_backbone(first[0])
        for raw in raw_path:
            if raw[0] is None:
                indices.append(self._add(raw, "identity"))
                seen_gene = True
            elif len(raw) == 3 and isinstance(raw[2], str):
                indices.append(self._add(raw, "statement"))
                seen_gene = True
            elif len(raw) == 3:
                indices.append(self._add(raw, "self_loop" if raw[0] == raw[1] else "history"))
                seen_gene = True
            elif not seen_gene:
                indices.append(self._add(raw, "entry"))
                if self.graph.is_backbone(raw[1]):
                    seen_gene = True
            else:
                side = "shared_identifier_in" if self._inward(raw[0], raw[1]) else "shared_identifier_out"
                indices.append(self._add(raw, side))
        return tuple(indices)

    def final_path(self, raw_path: tuple[Any, ...]) -> tuple[int, ...]:
        """Return the indices of the steps of a final hop.

        Args:
            raw_path: The engine's steps from the gene to the target.

        Returns:
            tuple[int, ...]: Indices into :py:attr:`steps`.
        """
        return tuple(self._add(raw, "final") for raw in raw_path)

    def bridges(self, checks: tuple[SharedIdentifierCheck, ...]) -> None:
        """Record the bridges the search considered, and their nodes (both genes and every id between them).

        Args:
            checks: The bridges, ordered by source and target.
        """
        for check in checks:
            self._node(check.source)
            self._node(check.target)
            for middle, _ in check.through:
                self._node(middle)
        self._bridges = tuple(checks)

    def refused(self, steps: dict[tuple[str, str, int], str]) -> None:
        """Record the history steps the search did not follow, each with its rule, and their nodes.

        Args:
            steps: ``{(gene, other, key): rule}`` as the walk would have taken each step (a key of
                :py:data:`idtrack.results.STEP_REASONS`).
        """
        for (source, target, key), rule in sorted(steps.items()):
            step = dataclasses.replace(self._history("history", source, target, key), reason=rule)
            self._node(source)
            self._node(target)
            self._refused.append(step)

    def result(self) -> ExplainedPath:
        """Return the explanation collected, its nodes and databases named as results name them.

        A synonym is named without the graph's prefix (its node is of kind ``synonym``), as is the database of a
        synonym; should the same text name another node of the same explanation as well, the synonym's id is written
        ``synonym:<text>`` so that every node keeps an id of its own. The bridges considered name their genes and the
        ids between them by the same ids as the nodes.

        Returns:
            ExplainedPath: Nodes, steps and the bridges considered.
        """
        plain = {name for name in self._nodes if not name.startswith(ids.SYNONYM_PREFIX)}
        public: dict[str, str] = {}
        for name in self._nodes:
            text = ids.public_name(name)
            public[name] = f"synonym:{text}" if name not in plain and text in plain else text

        def databases(found: tuple[str, ...]) -> tuple[str, ...]:
            return tuple(sorted({ids.public_name(d) for d in found}))

        def node_of(name: str, node: PathNode) -> PathNode:
            named = (public[name], ids.public_name(name), databases(node.databases))
            if named == (node.id, node.label, node.databases):
                return node  # named as results name it already (an Ensembl id, its databases in order): as it is
            return dataclasses.replace(node, id=named[0], label=named[1], databases=named[2])

        def step_of(step: PathStep) -> PathStep:
            source = None if step.source is None else public[step.source]
            named = (source, public[step.target], databases(step.databases))
            if named == (step.source, step.target, step.databases):
                return step
            return dataclasses.replace(step, source=named[0], target=named[1], databases=named[2])

        nodes = tuple(node_of(name, node) for name, node in self._nodes.items())
        steps = tuple(step_of(step) for step in self._steps)
        bridges = tuple(
            dataclasses.replace(
                check,
                source=public[check.source],
                target=public[check.target],
                through=tuple((public[middle], rule) for middle, rule in check.through),
            )
            for check in self._bridges
        )
        refused = tuple(
            dataclasses.replace(step, source=public[step.source or ""], target=public[step.target])
            for step in self._refused
        )
        return ExplainedPath(nodes=nodes, steps=steps, shared_identifiers=bridges, refused=refused)
