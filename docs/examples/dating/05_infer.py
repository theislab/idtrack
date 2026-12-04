table = api.convert_many(genes.identifiers, from_release="infer", to_database="HGNC Symbol")
print(table.provenance.options["read_at"], table.provenance.options["dating"])
