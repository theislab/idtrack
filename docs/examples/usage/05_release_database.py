print(api.convert("ENSG00000141510", from_release=100).targets())
print(api.convert("ENSG00000141510", from_release=100, to_release=75).targets())
print(api.convert("ENSG00000141510", to_database="HGNC Symbol").targets())
print(api.convert("TP53", to_database="base_ensembl_gene").targets())
