import anndata as ad
import numpy as np
import pandas as pd

from idtrack import API
from idtrack.harmonize import HarmonizeFeatures

api = API.open("human")
for name, genes in {"study_a": ["TP53", "BRCA1", "ENSG00000146648"], "study_b": ["TP53", "KRAS", "NOT_A_GENE"]}.items():
    X = np.arange(10 * len(genes), dtype=np.float32).reshape(10, len(genes))
    cells = pd.DataFrame(index=[f"cell_{i}" for i in range(10)])
    ad.AnnData(X=X, obs=cells, var=pd.DataFrame(index=genes)).write_h5ad(f"{name}.h5ad")

harmonizer = HarmonizeFeatures(
    project_name="my_project",
    data_h5ad_dict={"study_a": "study_a.h5ad", "study_b": "study_b.h5ad"},
    project_local_repository="./harmonization",  # the result cache, one JSON file per dataset
    idtrack_local_repository="./idtrack_cache",  # the local repository that holds the graph
    to_release=116,
    to_database="HGNC Symbol",
    api=api,  # the graph already loaded; without it, the harmonizer loads it from idtrack_local_repository
    verbosity=0,
)
report = harmonizer.conversion_report()  # one row per input feature
print(report[["dataset", "query_id", "status", "ensembl_gene", "final_id", "read_at"]].to_string())

adata = harmonizer.unify_multiple_anndatas(features="union")  # or features="intersect"
print(adata.var[["converted_id", "idtrack_status_study_a", "idtrack_status_study_b"]].to_string())
print(adata.varm["idtrack_measured"].to_string())
print(adata.uns["idtrack"]["datasets"]["study_a"]["dating"])
