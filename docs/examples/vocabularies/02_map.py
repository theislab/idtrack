import pickle

from scipy import io

from idtrack import API, read_gene_list

# the vocabulary: the gene ids of Geneformer's token dictionary, in its order, one per line
with open("token_dictionary_gc104M.pkl", "rb") as handle, open("tokens.txt", "w") as out:
    out.writelines(f"{token}\n" for token in pickle.load(handle) if token.startswith("ENSG"))

api = API.open("human")
features = read_gene_list("pbmc3k/filtered_gene_bc_matrices/hg19")  # in the order of the matrix's rows
tokens = read_gene_list("tokens.txt")
mapped = api.map_to_vocabulary(features, tokens)  # ties="none"
print(mapped.provenance.options["vocabulary_read_at"], mapped.provenance.options["to_release"])
for name, entry in mapped.report()["classes"].items():
    print(name, entry["features"], int(entry["counts"]))
counts = io.mmread("pbmc3k/filtered_gene_bc_matrices/hg19/matrix.mtx").T.tocsr()  # cells by features
x, measured = mapped.apply(counts)  # cells by tokens, and the mask
print(x.shape, int(measured.sum()), "tokens measured;", f"{x.sum() / counts.sum():.1%} of the molecules reach a token")
