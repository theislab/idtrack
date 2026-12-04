from idtrack import API

api = API.open("human")
walked = api.crosswalk(110, 114)  # the gene ids of 110 that 114 no longer lists; all_ids=True for every one
print(walked.table["report_class"].value_counts().to_string())
walked.to_tsv("crosswalk_110_114.tsv")  # or walked.to_parquet("crosswalk_110_114.parquet")
