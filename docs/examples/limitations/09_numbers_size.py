# The NCBI gene ids that, written with the version 1, are read as a Havana translation id.
api = human
ncbi = sorted(
    node
    for node in api.graph.nodes
    if node.isdigit() and any(m.database in ("EntrezGene", "NCBI gene (formerly Entrezgene)") for m in api.genes_named(node))
)
both = [node for node in ncbi if "Havana translation" in api.convert(node + ".1").from_databases]
print(len(both), "of", len(ncbi), "NCBI gene ids, e.g.", both[:3])
