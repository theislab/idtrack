from idtrack import API, read_gene_list

api = API.open("human")
a = read_gene_list("pbmc3k/filtered_gene_bc_matrices/hg19")  # a matrix folder: its features and counts
b = read_gene_list("pbmc500/filtered_feature_bc_matrix")
joined = api.join(a, b, to_database="HGNC Symbol")
joined.to_html("join.html")
joined.to_tsv("join.tsv")  # or "join.parquet"
print(joined.methods_sentence())
