short = api.date_list(["TP53", "BRCA1", "EGFR", "KRAS", "MYC"])
print(short.range, short.datable)
print(short.sentence)
old = ["MLL", "MLL2", "MLL3", "C10orf2", "FAM5B", "C11orf30", "C1orf186", "C9orf3", "SEPT9", "GPR98", "TP53", "BRCA1"]
print(api.date_list(old).sentence)
print(api.date_list(old, written=2012).sentence)
