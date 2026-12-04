import re

api = human
for query in ("LRG_7_g1", "LRG_7", "LRG_7t1"):
    result = api.convert(query)
    print(query, result.status, result.targets(), "apart:", result.alternative_locus_genes)
forms = {"gene": r"LRG_\d+_g\d+", "transcript": r"LRG_\d+_t\d+", "translation": r"LRG_\d+_p\d+"}
print({form: len({node.split(".")[0] for node in api.graph.nodes if re.fullmatch(pattern + r"(\.\d+)?", node)}) for form, pattern in forms.items()})
