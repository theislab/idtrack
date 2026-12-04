# The first pig gene id (by id) last at Sscrofa10.2, an assembly that Ensembl maps onto no later one, whose bridges
# reach two genes or more.
api = pig
releases = next(assembly.releases for assembly in api.describe().assemblies if assembly.name == "Sscrofa10.2")
gene, result = next(
    (gene, result)
    for gene, result in ended["pig"].items()
    if result.read_at.first in releases
    and len({api.graph.base_id(check.target) for check in result.path.shared_identifiers if check.taken}) > 1
)
print(gene, "read at", result.read_at, "answers", result.targets(), "and in view all", result.targets("all"))
for check in result.path.shared_identifiers:
    if check.taken:
        print("   bridge", check.source, "->", check.target, check.places, [node for node, rule in check.through])
