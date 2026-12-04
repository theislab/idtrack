result = api.convert("TP53", explain=True)
print("Read as:", result.graph_id, "| match:", result.match, "| at release", result.read_at)
print("Decided by:", result.decided_by, "| record's answer:", result.record_answer, "| class:", result.answer_class)
print("Copies set apart:", list(result.alternative_locus_genes))
best = result.view("best")[0]
for index in best.path + best.final_path:
    step = result.path.steps[index]
    print(step.kind, step.source, "->", step.target, "| release", step.release, "|", ", ".join(step.databases))
