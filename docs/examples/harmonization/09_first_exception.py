from idtrack.harmonize import feature_table

harmonizer = harmonizers["ids", "default"]
# the ids still listed whose transcripts are now mostly another gene's, with their molecules
report = harmonizer.report(counts="X")
print(report[report["section"] == "first_exception"].to_string(index=False))
# the features each option takes a gene of
for option in ("take_transcript_holder", "take_nearest_successor"):
    taken = {
        name: int(feature_table(
            harmonizer.feature_names[name], harmonizer.matchings[name], harmonizer.gene_names[name], **{option: True}
        )["taken_by"].notna().sum())
        for name in DATASETS
    }
    print(option, taken)
union = harmonizer.unify_multiple_anndatas(features="union")
measured = union.varm["idtrack_measured"]
print("the union by ids:", union.n_vars, "features,", int(measured.all(axis=1).sum()), "measured in all three datasets")
