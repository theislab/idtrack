# Of the gene ids kept above (their history ends before the snapshot release and their record names no gene there),
# those whose view "all" holds more genes than the answer, and of them those whose answer is a gene.
for name in graphs:
    more = [result for result in ended[name].values() if len(result.targets("all")) > len(result.targets())]
    answered = sum(bool(result.targets()) for result in more)
    print(name, len(more), "of", len(ended[name]), "list more genes in view all;", answered, "of them answer a gene")
