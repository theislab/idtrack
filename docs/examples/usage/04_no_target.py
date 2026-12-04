for query in ["NOT_A_GENE", "ENSG00000141510.3", "SNORD116"]:
    result = api.convert(query)
    print(query, result.status, result.note_codes(), result.targets())
