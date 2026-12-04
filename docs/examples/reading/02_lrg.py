for query in ["LRG_7", "LRG_7t1", "LRG_7_g1"]:
    result = api.convert(query)
    print(query, result.targets(), result.match, result.alternative_locus_genes)
