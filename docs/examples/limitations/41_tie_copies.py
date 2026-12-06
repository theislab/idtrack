import time

# The name that names the most genes at release 116 (every database, names and synonyms), alone and with 20 copies
# of it made unique by a suffix, as a single-cell tool writes a matrix's repeated features.
graph = human.graph
shared = {}
for gene in (n for n in graph.nodes if graph.node_type(n) == "ensembl_gene" and graph.is_active(n, 116)):
    for name in {match.name for match in graph.names_of(gene, 116)}:
        shared[name] = shared.get(name, 0) + 1
name = min(shared, key=lambda n: (-shared[n], n))
for copies in (0, 20):
    batch = [name] + [f"{name}-{i}" for i in range(1, copies + 1)]
    started = time.perf_counter()
    table = list(human.convert_many(batch, from_release=116))
    seconds = time.perf_counter() - started
    statuses, sizes = {r.status for r in table}, {len(r.genes) for r in table}
    print(name, "with", copies, "copies:", statuses, sizes, f"genes, {seconds:.1f} s")
