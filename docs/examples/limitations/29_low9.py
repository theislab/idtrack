for query in ("„TP53“", "‚TP53‘", "“TP53”"):
    result = human.convert(query)
    print(query, result.status, result.targets())
