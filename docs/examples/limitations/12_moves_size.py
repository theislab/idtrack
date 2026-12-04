# Stable gene ids whose versions lie, on one assembly, on chromosomes of two names, or on both strands of one.
for name, api in graphs.items():
    seen = {}
    for node in gene_versions(api):
        for place in api.graph.places(node):
            if place.kind == "chromosome":
                seen.setdefault((api.graph.base_id(node), place.assembly), set()).add((place.region, place.strand))
    chromosome = {gene for (gene, _), places in seen.items() if len({region for region, _ in places}) > 1}
    strand = {gene for (gene, _), places in seen.items() if len(places) > len({region for region, _ in places})}
    print(name, len(chromosome), "to another chromosome,", len(strand), "to the other strand")
