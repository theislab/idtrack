import time

from idtrack.releases import ReleaseRange

# 200 gene ids of release 116, read at 116 and at ranges of 5, 20 and 50 releases that end there.
graph = human.graph
genes = sorted(
    {graph.base_id(n) for n in graph.nodes if graph.node_type(n) == "ensembl_gene" and graph.is_active(n, 116)}
)
for width in (1, 5, 20, 50):
    started = time.perf_counter()
    table = human.convert_many(genes[:200], from_release=ReleaseRange(117 - width, 116))
    seconds = time.perf_counter() - started
    differ = sum("answers_differ_in_range" in result.note_codes() for result in table)
    print(f"{width} releases ({table.provenance.options['from_release']}): {seconds:.1f} s, {differ} answers differ")
