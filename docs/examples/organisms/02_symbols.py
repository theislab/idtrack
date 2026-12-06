# Per organism, the genes that carry a symbol of each of its symbol databases (not a synonym) at the last two releases.
for organism in ("human", "mouse", "pig", "rhesus", "cynomolgus", "rat", "zebrafish", "marmoset", "chimpanzee",
                 "gorilla", "rabbit", "mouse lemur"):
    api = API.open(organism)
    graph, last = api.graph, api.releases()[-1]
    genes = [node for node in graph.nodes if graph.node_type(node) == "ensembl_gene" and node.rsplit(".", 1)[1].isdigit()]
    counts = {}
    for database in organisms.SYMBOL_DATABASES[graph.organism]:
        for release in (last - 1, last):
            counts[database, release] = sum(
                graph.is_active(gene, release)
                and any(m.database == database and not m.synonym for m in api.names_of(gene, release))
                for gene in genes
            )
    print(graph.organism, "; ".join(f"{d} {counts[d, last - 1]:,} at {last - 1}, {counts[d, last]:,} at {last}"
                                    for d in organisms.SYMBOL_DATABASES[graph.organism]))
rabbit = API.open("rabbit")
for release in (116, 115):
    result = rabbit.convert("BRCA2", to_release=release, to_database="HGNC Symbol")
    print("rabbit BRCA2 to HGNC Symbol at", release, result.status, result.targets(), result.note_codes())
