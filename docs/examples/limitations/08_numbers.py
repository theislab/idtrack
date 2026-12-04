api = human
for query, database in (("1898", None), ("39152", None), ("1898", "NCBI gene (formerly Entrezgene)"), ("2633.1", None)):
    result = api.convert(query, from_database=database)
    print(query, database or "", "|", result.status, result.targets(), "read at", result.read_at, result.from_databases)
    for reading in result.other_readings:
        print("   beside it:", reading.reason, reading.graph_id, reading.genes)
