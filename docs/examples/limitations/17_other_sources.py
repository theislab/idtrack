api = human
for query, start, target, database in (("BBS1", 69, 116, None), ("HLA-DRB3", 70, 70, None), ("HLA-DRB3", 70, 70, "HGNC Symbol")):
    result = api.convert(query, from_release=start, to_release=target, from_database=database)
    print(query, start, target, database or "", "|", result.status, result.targets(), "all:", result.targets("all"))
    print("   copies apart:", len(result.alternative_locus_genes))
