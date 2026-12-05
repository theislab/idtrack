holder = HarmonizeFeatures(
    project_name="my_project",
    data_h5ad_dict={"study_a": "study_a.h5ad", "study_b": "study_b.h5ad"},
    project_local_repository="./harmonization",
    idtrack_local_repository="./idtrack_cache",
    to_release=116,
    api=api,
    take_transcript_holder=True,
    verbosity=0,
)
print(holder.provenance()["options"])
