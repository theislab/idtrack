for query in ["P04637-2", "P04637-99", "LOC7157", "sp|P04637|P53_HUMAN"]:
    result = api.convert(query)
    print(query, result.targets(), result.match, result.graph_id)
