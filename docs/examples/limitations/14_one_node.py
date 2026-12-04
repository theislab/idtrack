api = human
for query in ("ENST00000515292", "ENST00000703410"):
    result = api.convert(query, from_release=107, to_release=107)
    print(query, result.status, result.targets())
