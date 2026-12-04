api = human
for start, target in ((107, 108), (110, 108)):
    result = api.convert("ENSG00000288686", from_release=start, to_release=target)
    print("read at", start, "to", target, "|", result.status, result.targets())
# Gene versions whose releases have a gap: Ensembl retired the id and brought the same version back.
for name, api in graphs.items():
    position = {release: index for index, release in enumerate(api.releases())}
    gaps = []
    for node in gene_versions(api):
        held = sorted(api.graph.active_releases(node))
        if position[held[-1]] - position[held[0]] + 1 > len(held):
            gaps.append(node)
    print(name, len(gaps), "gene versions with two lives, e.g.", sorted(gaps)[:2])
