dated = api.date_list(genes)
print(dated.range, dated.assembly, dated.datable, dated.years)
print(dated.sentence)
for kind, counted in dated.by_kind.items():
    print(f"{kind}: band {counted.band}, {counted.identifiers} found, {counted.not_found} not found")
print(dated.margin, dated.next_best, dated.found, dated.distinct)
later = api.date_list(features)
print(later.sentence)
print({kind: counted.band for kind, counted in later.by_kind.items()})
