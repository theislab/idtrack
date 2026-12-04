table = api.convert_many(["TP53", "ENSG00000141510", "NOT_A_GENE"], to_database="HGNC Symbol")
print(table.summary()["status"])
print(table.provenance.options)
