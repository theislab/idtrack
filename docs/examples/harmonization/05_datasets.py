import collections
import gzip

from scipy import io

DATASETS = {  # name: the matrix folder, its feature file, and the release of its reference
    "pbmc3k": ("pbmc3k/filtered_gene_bc_matrices/hg19", "genes.tsv", 75),
    "pbmc_1k_v3": ("pbmc_1k_v3/filtered_feature_bc_matrix", "features.tsv.gz", 93),
    "500_PBMC_3p_LT": ("500_PBMC_3p_LT_Chromium_X/filtered_feature_bc_matrix", "features.tsv.gz", 98),
}


def write_h5ad(name, folder, features, by):
    """Write a 10x matrix folder as an .h5ad file, its features named by gene id or by symbol (made unique as scanpy
    does: a repeated name gets -1, -2, ...)."""
    opener = gzip.open if features.endswith(".gz") else open
    with opener(f"{folder}/{features}", "rt") as handle:
        rows = [line.rstrip("\n").split("\t") for line in handle]
    X = io.mmread(f"{folder}/matrix.mtx" + (".gz" if features.endswith(".gz") else "")).T.tocsr()
    seen = collections.Counter()
    names = []
    for row in rows:
        written = row[0] if by == "ids" else row[1]
        names.append(f"{written}-{seen[written]}" if seen[written] else written)
        seen[written] += 1
    cells = pd.DataFrame(index=[f"cell_{i}" for i in range(X.shape[0])])
    ad.AnnData(X=X, obs=cells, var=pd.DataFrame(index=names)).write_h5ad(f"{name}_{by}.h5ad")
    return f"{name}_{by}.h5ad"


files = {by: {name: write_h5ad(name, *DATASETS[name][:2], by) for name in DATASETS} for by in ("ids", "symbols")}
print({by: list(written.values()) for by, written in files.items()})
