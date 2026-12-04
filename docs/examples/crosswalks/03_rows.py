# the first row of each class, some columns; "-" stands for an empty cell
columns = ["old_id", "old_symbol", "report_class", "new_ids", "new_symbols", "new_at_old_release", "decided_by"]
columns += ["ensembl_scores", "place"]
first = walked.table.groupby("report_class", sort=False).head(1)
print(first[columns].replace("", "-").to_string(index=False))
