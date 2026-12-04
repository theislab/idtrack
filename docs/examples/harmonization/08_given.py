# the releases of the references given: the same status, gene and rule of a tie for every feature?
columns = ["status", "ensembl_gene", "tie"]
for by in ("ids", "symbols"):
    default = harmonizers[by, "default"].conversion_report()[columns]
    given = harmonizers[by, "given"].conversion_report()[columns]
    print(by, "the same answers with the releases given:", default.fillna("").equals(given.fillna("")))
