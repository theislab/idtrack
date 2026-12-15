# Human "RNU6-318P" read at 75: the record names the read gene's own id, which lies outside the reference sequence at
# the target release and is set apart as a copy; the answer is the gene at its place.
result = human.convert("RNU6-318P", from_release=75)
print(result.targets(), result.decided_by, "record:", result.record_answer, "apart:", result.alternative_locus_genes)
