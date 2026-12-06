import random

# Translation ids no longer listed at the snapshot release that Ensembl's history replaces by one other translation id,
# listed there in one gene; up to 2,000 of each organism (a seeded sample), each asked without a release.
for name, api in graphs.items():
    graph, snapshot = api.graph, api.releases()[-1]
    replaced = {}
    for node in graph.nodes:
        if graph.node_type(node) != "ensembl_translation" or graph.base_id(node) in replaced:
            continue
        stable = graph.base_id(node)
        if graph.versions_at(stable, snapshot):
            continue
        events = [e for e in graph.part_events(node, form="translation") if graph.base_id(e.new) != stable]
        if len(events) != 1 or events[0].fork_size != 1:
            continue
        holders = {graph.base_id(h.gene) for h in graph.holders_of_part(graph.base_id(events[0].new), snapshot)}
        if len(holders) == 1:
            replaced[stable] = holders.pop()
    asked = sorted(replaced)
    random.Random(20261205).shuffle(asked)
    outcomes = Counter()
    for stable in asked[:2000]:
        result = api.convert(stable)
        genes = {api.graph.base_id(g) for g in result.genes}
        if not genes:
            outcomes["nothing"] += 1
        elif genes == {replaced[stable]}:
            outcomes["the replacing translation's gene"] += 1
        elif replaced[stable] in genes:
            outcomes["a tie holding it"] += 1
        else:
            outcomes["another gene"] += 1
    kinds = ("the replacing translation's gene", "a tie holding it", "another gene", "nothing")
    print(name, f"{len(replaced):,} ids, {min(len(asked), 2000):,} asked:", ", ".join(f"{k} {outcomes[k]:,}" for k in kinds))
node = next(n for n in human.graph.versions_of("ENSP00000520926"))
for event in human.graph.part_events(node, form="translation"):
    new = human.graph.base_id(event.new)
    holder = [h.gene for h in human.graph.holders_of_part(new, human.releases()[-1])]
    print(event.old, "->", event.new, f"at {event.old_release} to {event.new_release}; {new} is held by", holder)
result = human.convert("ENSP00000520926")
print("ENSP00000520926", result.status, result.genes, result.decided_by, result.note_codes())
