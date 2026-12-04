# The answers that only a bridge gives, by the assembly of the gene id's last release; and the pairs of genes that a
# shared identifier links across two assemblies, each stable id on one chromosome, the two chromosomes of one name: how
# many of them lie apart, compared through Ensembl's mapping of the two assemblies where it publishes one.
for name, api in graphs.items():
    described = api.describe()
    serving = {int(release): number for release, number in described.serving_assembly.items()}
    assembly_name = {assembly.assembly: assembly.name for assembly in described.assemblies}
    last = last_releases(api)
    gone, bridged = Counter(), Counter()
    for gene, result in ended[name].items():
        gone[assembly_name[serving[last[gene]]]] += 1
        bridged[assembly_name[serving[last[gene]]]] += result.decided_by == "shared_identifier"
    print(name, {assembly: f"{bridged[assembly]} of {gone[assembly]}" for assembly in gone})
    places = {}
    for node in gene_versions(api):
        places.setdefault(api.graph.base_id(node), set()).update(
            (p.assembly, p.region, p.kind) for p in api.graph.places(node)
        )
    pairs = {}
    for result in ended[name].values():
        for check in result.path.shared_identifiers:
            old = places[api.graph.base_id(check.source)]
            new = places[api.graph.base_id(check.target)]
            if len(old) == len(new) == 1 and old != new:
                (old_assembly, old_region, old_kind), (new_assembly, new_region, new_kind) = *old, *new
                if old_assembly != new_assembly and old_region == new_region and old_kind == new_kind == "chromosome":
                    change = (assembly_name[old_assembly], assembly_name[new_assembly])
                    pairs[(check.source, check.target)] = (change, check.places == "places_apart")
    for change in sorted({change for change, _ in pairs.values()}):
        apart = [is_apart for each, is_apart in pairs.values() if each == change]
        print("   ", " to ".join(change), sum(apart), "of", len(apart), "pairs on chromosomes of one name lie apart")
