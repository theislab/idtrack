for query in ("mmu-let-7d", "mmu-mir-29b-2"):
    result = mouse.convert(query, from_release=73, to_release=73)
    print(query, result.status, result.targets())
    for match in mouse.genes_named(query):
        if 73 in match.releases:
            print("   at 73:", match.gene, match.database)
for node in sorted(n for n in mouse.graph.nodes if n.startswith("ENSMUSG00000097375.")):
    if mouse.graph.is_active(node, 73):
        print(node, "at 73:", sorted({(m.name, m.database) for m in mouse.names_of(node, 73)}))
