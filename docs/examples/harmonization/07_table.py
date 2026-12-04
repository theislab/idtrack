# per dataset, read by the default: the features, the releases read, those with a gene (and with no symbol), the ties
# by the rule that made them, the unresolved, and the share of its molecules the merged intersection keeps
rows = []
for by in ("ids", "symbols"):
    harmonizer = harmonizers[by, "default"]
    report = harmonizer.conversion_report()
    merged = harmonizer.unify_multiple_anndatas(features="intersect", merge="sum", keep_unconverted=False)
    for name in DATASETS:
        own = report[report["dataset"] == name]
        status = own["status"].value_counts()
        by_rule = ", ".join(f"{rule} {n}" for rule, n in own["tie"].value_counts().items())
        kept = merged[merged.obs["handle_anndata"] == name].X.sum() / ad.read_h5ad(files[by][name]).X.sum()
        rows.append({
            "dataset": name,
            "by": by,
            "features": len(own),
            "read at": harmonizer.provenance()["datasets"][name].get("read_at", "-"),
            "with a gene": int(status.get("converted", 0) + status.get("converted_no_final_id", 0)),
            "no symbol": int(status.get("converted_no_final_id", 0)),
            "ties": f"{int(status.get('tie', 0))}" + (f": {by_rule}" if by_rule else ""),
            "unresolved": int(status.get("unresolved", 0)),
            "molecules kept": f"{kept:.2%}",
        })
    print(f"by {by}: the merged intersection holds {merged.n_vars} genes")
print(pd.DataFrame(rows).to_string(index=False))
