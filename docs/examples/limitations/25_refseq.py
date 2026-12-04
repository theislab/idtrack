import re

# The values of RefSeq_mRNA that genes carry at a few releases, by their prefix (a value of another form apart).
for name, release in (("mouse", 80), ("mouse", 81), ("pig", 63), ("pig", 66), ("human", 76)):
    api = graphs[name]
    prefixes = Counter(
        value[:3] if re.match(r"[A-Z]{2}_\d", value) else "other"
        for node in gene_versions(api)
        if api.graph.is_active(node, release)
        for value in api.gene_to_database(node, "RefSeq_mRNA", release)[0]
    )
    print(name, release, dict(sorted(prefixes.items())))
result = mouse.convert("ENSMUSG00000037064", from_release=80, to_release=80, to_database="RefSeq_mRNA")
print("ENSMUSG00000037064 at 80:", result.targets())
