from idtrack import API, organisms

for organism in ("human", "mouse", "pig", "rhesus", "cynomolgus", "rat", "zebrafish", "marmoset", "chimpanzee",
                 "gorilla", "rabbit", "mouse lemur"):
    graph = API.open(organism).graph
    serving = graph.serving_assembly  # release: the assembly that serves it
    ordered = sorted(serving)
    changes = [(a, b) for a, b in zip(ordered, ordered[1:]) if serving[a] != serving[b]]
    wanted = {release for change in changes for release in change}
    place = {}  # (gene id, release): its place on the assembly that serves the release
    for node in graph.nodes:
        if graph.is_backbone(node):
            for found in graph.places(node):
                for release in wanted.intersection(found.releases):
                    if found.assembly == serving[release]:
                        place[graph.base_id(node), release] = (found.region, found.start, found.end, found.strand)
    names = {key: entry["Name"] for key, entry in organisms.ORGANISM_TABLE[graph.organism].items()}
    for before, after in changes:
        kept = [gene for gene, release in place if release == before and (gene, after) in place]
        same = sum(place[gene, before] == place[gene, after] for gene in kept)
        print(
            f"{graph.organism} {names[serving[before]]} to {names[serving[after]]} ({before} to {after}):",
            f"{same} of {len(kept)} genes that keep their id keep their place ({100 * same / len(kept):.1f} %)",
        )
