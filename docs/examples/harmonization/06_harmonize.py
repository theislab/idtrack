# each dataset by ids and by symbols, read by the default (dated from its features) and at its reference's release
harmonizers = {}
for by in ("ids", "symbols"):
    for reading in ("default", "given"):
        harmonizers[by, reading] = HarmonizeFeatures(
            project_name=f"public_{by}_{reading}",
            data_h5ad_dict=files[by],
            project_local_repository="./harmonization",
            idtrack_local_repository="./idtrack_cache",
            to_release=115,
            to_database="HGNC Symbol",
            from_release_by_dataset="infer" if reading == "default" else {n: d[2] for n, d in DATASETS.items()},
            api=api,
            verbosity=0,
        )
for (by, reading), harmonizer in harmonizers.items():  # the releases each dataset is read at
    print(by, reading, {name: d.get("read_at") for name, d in harmonizer.provenance()["datasets"].items()})
