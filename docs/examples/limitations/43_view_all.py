# Of the gene ids asked above (their history ends before the snapshot release), those whose view "all" holds more genes
# than the answer, and of them those whose answer is a gene (the others are answered with nothing).
for name in graphs:
    more = [result for result in asked[name].values() if len(result.targets("all")) > len(result.targets())]
    answered = sum(bool(result.targets()) for result in more)
    print(name, len(more), "of", len(asked[name]), "list more genes in view all;", answered, "of them answer a gene")
