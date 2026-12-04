api = human
for query in ("ENSG00000141510.20", "ENSG00000141510.020"):
    result = api.convert(query)
    print(query, result.status, result.targets(), result.known_versions[-3:])
