# a few rows of the table, some columns, with what the methods do to them
queries = [("a", "ENSG00000161570"), ("a", "ENSG00000117289"), ("a", "ENSG00000108294"), ("a", "ENSG00000128534")]
queries += [("b", "ENSG00000183011"), ("a", "ENSG00000213240"), ("a", "ENSG00000233276")]
columns = ["side", "query", "written_symbol", "counts", "gene", "symbol", "route", "by_id", "by_symbol", "history"]
columns += ["report_class"]
table = joined.table.set_index(["side", "query"], drop=False)
print(table.loc[queries, columns].to_string(index=False))
print("GPX1 among the second list's symbols:", "GPX1" in set(b.symbols))
