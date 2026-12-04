import tarfile

from idtrack import API, read_gene_list

for archive, folder in (
    ("pbmc3k_filtered_gene_bc_matrices.tar.gz", "pbmc3k"),
    ("pbmc_1k_v3_filtered_feature_bc_matrix.tar.gz", "pbmc1k"),
):
    with tarfile.open(archive) as files:
        files.extractall(folder, filter="data")

api = API.open("human")
genes = read_gene_list("pbmc3k/filtered_gene_bc_matrices/hg19/genes.tsv")
print(genes.kind, len(genes), genes.identifiers[0], genes.symbols[0])
print(genes.source)
features = read_gene_list("pbmc1k/filtered_feature_bc_matrix")
print(features.kind, len(features), int(sum(features.counts)), features.set_apart)
