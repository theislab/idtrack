# A list that joins two lists of different releases: 25 gene versions listed at releases 76 to 84 only, and 25 listed
# from 97 on. The band of its gene ids has a gap, and its range runs over the gap.
def listed_only(api, first, last):
    """The gene versions listed at exactly the releases first to last."""
    wanted = set(range(first, last + 1))
    return sorted(node for node in gene_versions(api) if set(api.graph.active_releases(node)) == wanted)


joined = listed_only(human, 76, 84)[:25] + listed_only(human, 97, human.releases()[-1])[:25]
dated = human.date_list(joined)
band = sorted(dated.by_kind["gene ids"].band)
print("band:", band)
print(
    "range:",
    dated.range,
    "| releases of the range outside the band:",
    [release for release in range(band[0], band[-1] + 1) if release not in band],
)
print(dated.sentence)
