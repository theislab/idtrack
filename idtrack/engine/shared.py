"""The last kind of statement: a link through an identifier two genes carried, asked only where every other is silent.

Where Ensembl's record of the genes read and of their transcripts, the identical place and the keys name no gene at the
target release, the search may pass from a gene to another gene that carried the same external id (or the same
transcript) at the same time or later, and walk Ensembl's history on from there, at most
:py:attr:`idtrack.settings.SearchSettings.bridge_limit` times, with as few such links as possible. A link is taken only
where it is evidence that one gene became the other (:py:data:`idtrack.results.SHARED_IDENTIFIER_RULES`): never through
a synonym; where the two genes lie on the reference sequence of one assembly, only when their places overlap there;
from or to a copy outside the reference sequence, only through an id both carried at one release that names one gene
at each such release; elsewhere (their places cannot be compared), only when no release gave the id to both. Every link
considered is listed with the rule that took or refused it (:py:class:`idtrack.results.SharedIdentifierCheck`). No
release distance between the two carriers is compared, and no product of Ensembl's scores: of the paths that reach a
gene with as few links as possible, the one of the fewest steps is kept for the explanation. ``inference=False`` never
asks this kind.

The search is a mixin of :py:class:`idtrack.engine.Track`: its methods read the graph through the engine's reader and
keep their facts in the scratch memory of one conversion (``_Search``).
"""

from __future__ import annotations

import bisect
import heapq
import math
from typing import TYPE_CHECKING

from idtrack import ids
from idtrack.graph import genes
from idtrack.graph.types import ReleaseSet
from idtrack.results import SHARED_IDENTIFIER_RULES_TAKEN, SharedIdentifierCheck

if TYPE_CHECKING:
    from idtrack.engine.track import _GraphReader, _Search
    from idtrack.graph.graph import TheGraph


class SharedIdentifierSearch:
    """The search through identifiers two genes carried (the methods :py:class:`idtrack.engine.Track` holds)."""

    graph: TheGraph

    @property
    def _reader(self) -> _GraphReader:
        """The reader of the graph (:py:class:`idtrack.engine.Track` creates it at first use)."""
        raise NotImplementedError

    def _bridges(self, search: _Search, gene: str) -> list[tuple]:
        """Return the chains of cross-reference edges that link a gene to other genes.

        A chain has one external id or one shared transcript in the middle. For each chain the releases at which
        its two sides hold on the primary line are returned, so that the caller can place the bridge in time; the
        caller then takes a chain it can place only where the rules take it (:py:meth:`_taken`).

        Args:
            search (_Search): Scratch memory of the conversion; the result is kept there per gene.
            gene (str): The gene the walk stands on.

        Returns:
            list[tuple]: ``(other gene, releases of the near side, releases of the far side at which the other gene
            is active, near-side edges, far-side edges)`` in a fixed order. Edges are ``(source, target)`` pairs in
            the direction of the walk.
        """
        if gene in search._chains:
            return search._chains[gene]
        reader = self._reader
        skip = search.settings.non_bridging_databases
        chains: list[tuple] = []

        def far_releases(other: str, releases: frozenset) -> tuple:
            return tuple(r for r in sorted(releases) if search.range_at(other, r) is not None)

        def add(other: str, near: frozenset, far: frozenset, near_edges: tuple, far_edges: tuple) -> None:
            if other == gene or not near or not far or not reader.is_real_gene(other):
                return
            far_active = far_releases(other, far)
            if far_active:
                chains.append((other, tuple(sorted(near)), far_active, near_edges, far_edges))

        def through_external(external: str, near: frozenset, near_edges: tuple, direct_only: bool) -> None:
            if not near or reader.is_hyperconnective(external):
                return
            search.spend()
            for other, items in search.xrefs(external, False):
                far = reader.primary_releases(items, skip)
                if not far:
                    continue
                if reader.is_backbone(other):
                    add(other, near, far, near_edges, ((external, other),))
                elif not direct_only:
                    for upper, upper_items in search.xrefs(other, False):
                        far_2 = far & reader.primary_releases(upper_items)
                        if not far_2:
                            continue
                        if reader.is_backbone(upper):
                            add(upper, near, far_2, near_edges, ((external, other), (other, upper)))
                        else:
                            for top, top_items in search.xrefs(upper, False):
                                far_3 = far_2 & reader.primary_releases(top_items)
                                if far_3 and reader.is_backbone(top):
                                    add(top, near, far_3, near_edges, ((external, other), (other, upper), (upper, top)))

        for first, items in search.xrefs(gene, True):
            first_type = reader.node_type(first)
            if first_type == ids.EXTERNAL:
                through_external(first, reader.primary_releases(items, skip), ((gene, first),), False)
            elif first_type != reader.base_type:  # a transcript of the gene
                near_1 = reader.primary_releases(items)
                if not near_1:
                    continue
                for other, other_items in search.xrefs(first, False):  # a transcript shared with another gene
                    if reader.is_backbone(other) and reader.base_id(other) != reader.base_id(gene):
                        add(other, near_1, reader.primary_releases(other_items), ((gene, first),), ((first, other),))
                for second, second_items in search.xrefs(first, True):
                    second_type = reader.node_type(second)
                    if second_type == ids.EXTERNAL:
                        near_2 = near_1 & reader.primary_releases(second_items, skip)
                        through_external(second, near_2, ((gene, first), (first, second)), True)
                    else:  # a translation of the transcript
                        near_2 = near_1 & reader.primary_releases(second_items)
                        if not near_2:
                            continue
                        for third, third_items in search.xrefs(second, True):
                            if reader.node_type(third) == ids.EXTERNAL:
                                near_3 = near_2 & reader.primary_releases(third_items, skip)
                                through_external(third, near_3, ((gene, first), (first, second), (second, third)), True)
        chains.sort()
        search._chains[gene] = chains
        return chains

    def _taken(self, search: _Search, gene: str, other: str, middle: str) -> bool:
        """Tell whether the rules take a bridge the walk can place in time, and record it with its rule.

        Args:
            search (_Search): Scratch memory of the conversion; every bridge decided is kept in
                ``search.bridge_checks``.
            gene (str): The gene the walk leaves.
            other (str): The gene the walk would enter.
            middle (str): The external id, or the transcript, that the two genes carry.

        Returns:
            bool: ``True`` when the rule of the bridge is one that takes it (:py:meth:`_bridge_rule`).
        """
        checks = search.bridge_checks.setdefault((gene, other), {})
        rule = checks.get(middle)
        if rule is None:
            rule = checks[middle] = self._bridge_rule(search, gene, other, middle)
        return rule in SHARED_IDENTIFIER_RULES_TAKEN

    def _bridge_rule(self, search: _Search, gene: str, other: str, middle: str) -> str:
        """Decide whether a chain from one gene through an id to another gene is a bridge.

        A bridge is evidence that one gene became the other only when the id leaves one gene for the other at the same
        place, so the rules are, in order:

        1. A synonym is no bridge (``synonym``): a synonym names other genes far more often than it stands for one.
           Nor is any id between the two sides of a stable id that Ensembl reused across the mitochondrial genome and
           a nuclear sequence (``mitochondrial_genome``: two genes, as the history step between them is
           refused); the places of such an id are compared per side (:py:meth:`_Search.sides`).
        2. Where the two genes lie on the reference sequence of one assembly, or Ensembl's mapping of their two
           assemblies carries the earlier place onto the later one, the bridge is taken when the places overlap
           (``places_overlap``) and refused when they do not (``places_apart``), whatever else the id names; so is a
           copy whose assembly exception's reference region shares no base with the other gene.
        3. Where a gene lies outside the reference sequence (a patch, a haplotype, an alternative locus, an LRG
           record) and the reference region its assembly exception replaces holds the other gene (or it has none: an
           LRG record), places are not compared base by base (a copy outside that region lies apart: rule 2). Such a
           copy stands for the gene whose names it carries while it exists: the
           bridge is taken when the two stable ids carry the id at one release and, at every release at which both
           carry it, the genes that carry it are one gene (:py:meth:`idtrack.TheGraph.count_genes` at that release: a
           copy adds no gene) (``outside_reference``); it is refused when the id names several genes at such a release
           (``copy_id_of_several_genes``: a family label or a shared alias does not say which gene the copy stands
           for), and when the id came to the other gene only at another time (``copy_id_elsewhere``: a name Ensembl
           moved to another gene after the copy's end, or before its start).
        4. Elsewhere the places cannot be compared (the genes never lie on one assembly and no published mapping
           carries one onto the other's assembly; or the graph holds no place of one of them). The bridge is refused
           when the two stable ids
           carry the id at one release (``shared_at_one_release``: a shared alias, a duplicated symbol or a family
           label names two living genes at once, and the end of one says nothing about the other), and taken when no
           release gives it to both (``never_shared``: the id left one gene for the other). On a built graph, which
           holds a place of every gene version, only ``never_shared`` comes here: two stable ids that carry the id at
           one release on the primary line both lie on that release's assembly, so rule 2 or 3 decides first;
           ``shared_at_one_release`` decides for a graph without places (one made in memory).

        Args:
            search (_Search): Scratch memory of the conversion.
            gene (str): The gene the walk leaves.
            other (str): The gene the walk would enter.
            middle (str): The external id, or the transcript, that the two genes carry.

        Returns:
            str: A key of :py:data:`idtrack.results.SHARED_IDENTIFIER_RULES`.
        """
        if middle.startswith(ids.SYNONYM_PREFIX):
            return "synonym"
        reader = self._reader
        sides = search.sides(reader.base_id(gene)) if reader.base_id(gene) == reader.base_id(other) else {}
        if sides and sides.get(gene) != sides.get(other):
            # the two sides of an id Ensembl reused across the mitochondrial genome and a nuclear sequence:
            # two genes, joined by no id, as the step between them joins nothing
            return "mitochondrial_genome"
        relation = search.relation(gene, other)
        if relation in ("places_overlap", "places_apart"):
            return relation
        mine, theirs = reader.base_id(gene), reader.base_id(other)
        holders = self._holders(search, middle) if mine != theirs else {}
        shared = self._held(search, middle, gene, holders) & self._held(search, middle, other, holders)
        if relation == "outside_reference":
            if mine == theirs:
                return "outside_reference"
            if not shared:
                return "copy_id_elsewhere"
            return "outside_reference" if self._one_gene_holds(holders, shared) else "copy_id_of_several_genes"
        return "shared_at_one_release" if shared else "never_shared"

    def _one_gene_holds(self, holders: dict[str, int], releases: int) -> bool:
        """Tell whether, at every release of a mask, the genes that carry an id there are one gene.

        At a release, the holders are counted by the one rule of a gene at that release
        (:py:meth:`idtrack.TheGraph.count_genes` with ``release``): ids that live then are one gene only where their
        places overlap then, and a holder that lies outside the reference sequence at that release is a copy and adds
        no gene (copies alone are one gene).

        Args:
            holders (dict[str, int]): Per stable gene id, the releases at which it carries the id
                (:py:meth:`_holders`).
            releases (int): A bit mask of releases.

        Returns:
            bool: ``True`` when the holders of each release of the mask are at most one gene.
        """
        for release in ReleaseSet.from_mask(releases):
            group = [stable_id for stable_id, mask in holders.items() if mask >> release & 1]
            if self.graph.count_genes(group, release=release) > 1:
                return False
        return True

    def _holders(self, search: _Search, middle: str) -> dict[str, int]:
        """Return the releases at which each stable id carries an id, on the primary line.

        Args:
            search (_Search): Scratch memory of the conversion; the result is kept there per id.
            middle (str): An external id or a transcript.

        Returns:
            dict[str, int]: Per stable gene id, the bit mask of the releases at which the id is attached (by any
            database) to one of its versions: to the gene itself, or to its transcript or translation.
        """
        found = search._holders.get(middle)
        if found is not None:
            return found
        reader = self._reader
        found = {}
        by_version: dict[str, int] = {}

        def walk(node: str, mask: int, depth: int) -> None:
            for upper, items in search.xrefs(node, False):
                held = mask & reader.primary_mask(items)
                if not held:
                    continue
                if reader.is_backbone(upper):
                    if reader.is_real_gene(upper):
                        stable_id = reader.base_id(upper)
                        found[stable_id] = found.get(stable_id, 0) | held
                        by_version[upper] = by_version.get(upper, 0) | held
                elif depth < 3 and reader.node_type(upper) != ids.EXTERNAL:
                    walk(upper, held, depth + 1)

        walk(middle, -1, 1)
        search._holders[middle] = found
        search._held_by_version[middle] = by_version
        return found

    def _held(self, search: _Search, middle: str, gene: str, holders: dict[str, int]) -> int:
        """Return the releases at which the gene a node stands for carries an id, on the primary line.

        The gene is its stable id (:py:meth:`_holders`), or, for an id Ensembl reused across the mitochondrial genome
        and a nuclear sequence, the versions of the node's side (:py:meth:`_Search.sides`).

        Args:
            search (_Search): Scratch memory of the conversion (after :py:meth:`_holders` of the id).
            middle (str): The external id or transcript.
            gene (str): A gene version.
            holders (dict[str, int]): :py:meth:`_holders` of the id (empty where no release needs comparing).

        Returns:
            int: A bit mask of releases.
        """
        if not holders:
            return 0
        stable_id, side = search._side_of(gene)
        if side is None:
            return holders.get(stable_id, 0)
        by_version = search._held_by_version.get(middle, {})
        mask = 0
        for version in side:
            mask |= by_version.get(version, 0)
        return mask

    @staticmethod
    def _place_bridge(near: tuple, far: tuple, low: int, high: int, target: int, reverse: bool) -> tuple | None:
        """Place a bridge in time.

        Forward, the walk leaves the gene at a release ``x`` of the near side within ``[low, high]`` and enters the
        other gene at a release ``y`` of the far side with ``x <= y <= target``. The pair with the smallest gap is
        chosen, and among those the latest ``x``. Reverse is the mirror image.

        Args:
            near (tuple): Sorted releases at which the near side of the chain holds.
            far (tuple): Sorted releases at which the far side holds and the other gene is active.
            low (int): First release of the window in which the walk stands on the gene.
            high (int): Last release of that window.
            target (int): The target release.
            reverse (bool): Direction of the walk.

        Returns:
            tuple | None: ``(x, y)`` or ``None`` when the bridge cannot be placed.
        """
        best: tuple | None = None
        if not reverse:
            for i in range(bisect.bisect_right(near, high) - 1, -1, -1):
                x = near[i]
                if x < low:
                    break
                j = bisect.bisect_left(far, x)
                if j < len(far) and far[j] <= target:
                    gap = far[j] - x
                    if best is None or gap < best[0]:
                        best = (gap, x, far[j])
                        if gap == 0:
                            break
        else:
            for i in range(bisect.bisect_left(near, low), len(near)):
                x = near[i]
                if x > high:
                    break
                j = bisect.bisect_right(far, x) - 1
                if j >= 0 and far[j] >= target:
                    gap = x - far[j]
                    if best is None or gap < best[0]:
                        best = (gap, x, far[j])
                        if gap == 0:
                            break
        return None if best is None else (int(best[1]), int(best[2]))

    def _search_paths(
        self, search: _Search, entries: list, start: int, to_release: int, inference: bool
    ) -> dict[str, dict]:
        """Find the genes at the target release that the entry genes lead to, each with its best path.

        Args:
            search (_Search): Scratch memory of the conversion.
            entries (list): ``(gene, steps)`` pairs of :py:meth:`_entries`.
            start (int): The starting release.
            to_release (int): The target release.
            inference (bool): Whether links through ids two genes carried may be used where the history leads nowhere.

        Returns:
            dict[str, dict]: Per destination gene: ``entry_gene`` (the entry gene its path starts from),
            ``entry_genes`` (every entry gene from which a path of the search reaches it, the path's own among them:
            several where the history merges genes), ``external_jump`` (the links through a shared identifier on its
            path), ``external_step`` (its cross-reference steps), ``ensembl_step`` (its history steps) and ``the_path``.
        """
        reader = self._reader
        reverse = start > to_release
        bridge_limit = int(search.settings.bridge_limit) if inference else 0

        # cost = (links through a shared identifier, cross-reference steps, history steps): no release distance and no
        # score is compared;
        # state = (gene, release, bridges, beamed)
        heap: list = []
        settled: dict[tuple, tuple] = {}
        destinations: dict[str, tuple] = {}
        # Every step the search considered, also into a state already reached (one path is kept per state), and every
        # state that arrived at a gene: the entry genes whose paths reach a gene are read from them.
        children: dict[tuple, set] = {}
        arrivals: dict[str, set] = {}
        counter = 0

        def push(cost: tuple, state: tuple, parent: tuple | None, steps: tuple) -> None:
            nonlocal counter
            if parent is not None:
                children.setdefault(parent, set()).add(state)
            if state not in settled:
                counter += 1
                heapq.heappush(heap, (cost, state, counter, parent, steps))

        def loops_passed(gene: str, low: int, high: int) -> tuple:
            """The steps of the scored self loops of a gene whose event lies in [low, high) (shown on the path)."""
            steps: tuple = ()
            for other, old, new, _, key in search.history(gene, False):
                if other == gene and not math.isinf(new):
                    event = new if reverse else old
                    inside = (low < event <= high) if reverse else (low <= event < high)
                    if inside:
                        steps += ((gene, gene, key),)
            return steps

        def arrive(gene: str, cost: tuple, state: tuple, steps: tuple) -> None:
            if not reader.is_real_gene(gene):
                return
            candidate = (cost, state, steps)
            arrivals.setdefault(gene, set()).add(state)
            if gene not in destinations or candidate[0] < destinations[gene][0]:
                destinations[gene] = candidate

        def expand(cost: tuple, state: tuple, level_states: list) -> None:
            gene, release, bridges, beamed = state
            found = search.range_at(gene, release)
            if found is None:
                return
            first, last = found
            n_bridges, external_steps, history_steps = cost

            if (not reverse and to_release <= last) or (reverse and to_release >= first):
                if not reverse:
                    loop_steps = loops_passed(gene, release, to_release)
                else:
                    loop_steps = loops_passed(gene, to_release, release)
                arrive(gene, (n_bridges, external_steps, history_steps + len(loop_steps)), state, loop_steps)

            for other, old, new, _, key in search.history(gene, reverse):
                if other == gene:
                    continue
                if not reverse:
                    if not (release <= old <= last and old < to_release):
                        continue
                    loop_steps = loops_passed(gene, release, old)
                    step, entered = (gene, other, key), new
                else:
                    if not (first <= new <= release and new > to_release):
                        continue
                    loop_steps = loops_passed(gene, new, release)
                    step, entered = (gene, other, key), old
                if math.isinf(entered):
                    continue
                if self._joins_mitochondrial_and_nuclear(search, gene, other, old, new, key, reverse):
                    continue  # no lineage between the mitochondrial genome and a nuclear sequence
                push(
                    (n_bridges, external_steps, history_steps + len(loop_steps) + 1),
                    (other, int(entered), bridges, False),
                    state,
                    loop_steps + (step,),
                )
            if not beamed and reader.is_real_gene(gene):
                level_states.append((cost, state))

        def run(level_states: list) -> None:
            while heap:
                cost, state, _, parent, steps = heapq.heappop(heap)
                if state in settled:
                    continue
                search.spend()
                settled[state] = (parent, steps)
                expand(cost, state, level_states)

        def bridge_out(cost: tuple, state: tuple) -> None:
            gene, release, bridges, _ = state
            first, last = search.range_at(gene, release)  # type: ignore[misc]
            n_bridges, external_steps, history_steps = cost
            # The gene is one entity throughout its active range: evidence from any release of that range counts.
            if not reverse:
                low, high = int(first), int(min(last, to_release))
            else:
                low, high = int(max(first, to_release)), int(min(last, reader.snapshot_release))
            for other, near, far, near_edges, far_edges in self._bridges(search, gene):
                placed = self._place_bridge(near, far, low, high, to_release, reverse)
                if placed is None or not self._taken(search, gene, other, far_edges[0][0]):
                    continue
                left, entered = placed
                steps = tuple((u, v, 0, left) for u, v in near_edges) + tuple((u, v, 0, entered) for u, v in far_edges)
                push(
                    (n_bridges + 1, external_steps + len(near_edges) + len(far_edges), history_steps),
                    (other, entered, bridges + 1, True),
                    state,
                    steps,
                )

        for gene, steps in entries:
            push((0, len(steps), 0), (gene, start, 0, False), None, steps)

        level_states: list = []
        run(level_states)
        level = 0
        while not destinations and level < bridge_limit:
            sources, level_states = level_states, []
            for cost, state in sources:
                bridge_out(cost, state)
            run(level_states)
            level += 1

        # The entry genes that reach each state, carried along every step considered until nothing grows.
        reaching: dict[tuple, set] = {}
        pending = [((gene, start, 0, False), gene) for gene, _ in entries]
        while pending:
            state, entry = pending.pop()
            if entry in reaching.setdefault(state, set()):
                continue
            reaching[state].add(entry)
            pending.extend((child, entry) for child in children.get(state, ()))

        result: dict[str, dict] = {}
        for gene in sorted(destinations):
            cost, state, last_steps = destinations[gene]
            path: list = list(last_steps)
            cursor: tuple | None = state
            entry_gene = gene
            while cursor is not None:
                entry_gene = cursor[0]
                parent, steps = settled[cursor]
                path[0:0] = steps
                cursor = parent
            result[gene] = {
                "entry_gene": entry_gene,
                "entry_genes": tuple(sorted(set().union(*(reaching.get(each, set()) for each in arrivals[gene])))),
                "external_jump": cost[0],
                "external_step": cost[1],
                "ensembl_step": cost[2],
                "the_path": tuple(path) if path else ((None, gene, None),),
            }
        return result

    def _joins_mitochondrial_and_nuclear(
        self, search: _Search, gene: str, other: str, old: float, new: float, key: int, reverse: bool
    ) -> bool:
        """Tell whether a history step joins a gene of the mitochondrial genome and a gene of a nuclear sequence.

        At assembly changes Ensembl gave the ids of mitochondrial genes to nuclear genes (rhesus MT-ND1 to a gene of
        chromosome 8 of Mmul_10); such a step is no lineage: the walk does not follow it, the id has no
        successor across it (the other rules answer, such as a bridge), and the step is recorded with its rule for the
        explained path. The rule reads the kinds of the places of the two versions
        (:py:func:`idtrack.graph.genes.joins_mitochondrial_and_nuclear`, from Ensembl's sequence regions). A version
        without a place there is no evidence either way, and the step is followed. Every other move of place is
        followed. The versions on the two sides of such a step are two genes that share a stable id by
        Ensembl's reuse (:py:meth:`_Search.sides`): bridges compare the places of each side, and a bridge between the
        two sides is refused like the step.

        Args:
            search (_Search): Scratch memory of the conversion; a refused step is recorded there.
            gene (str): The version the walk stands on.
            other (str): The version the step leads to.
            old (float): The old side of the event (the last release of its earlier version).
            new (float): The new side of the event (the first release of its later version).
            key (int): The key of the history edge.
            reverse (bool): Whether the walk goes back in time.

        Returns:
            bool: ``True`` when the step is refused.
        """
        older, newer = (other, gene) if reverse else (gene, other)
        reader = self._reader
        if not (reader.is_real_gene(older) and reader.is_real_gene(newer)):
            return False
        if not genes.joins_mitochondrial_and_nuclear(self.graph, older, int(old), newer, int(new)):
            return False
        search.refused_steps[(gene, other, int(key))] = "mitochondrial_genome"
        return True

    def _bridge_report(self, search: _Search) -> tuple[SharedIdentifierCheck, ...]:
        """Return every bridge the search considered, per pair of genes, with the rule of each id between them.

        Args:
            search (_Search): Scratch memory of the conversion.

        Returns:
            tuple[SharedIdentifierCheck, ...]: Ordered by source and target; the ids of each in order.
        """
        return tuple(
            SharedIdentifierCheck(
                source=source,
                target=target,
                places=search.relation(source, target),
                taken=any(rule in SHARED_IDENTIFIER_RULES_TAKEN for rule in through.values()),
                through=tuple(sorted(through.items())),
            )
            for (source, target), through in sorted(search.bridge_checks.items())
        )


__all__ = ["SharedIdentifierSearch"]
