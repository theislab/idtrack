result = api.convert("ENSG00000198477", from_release=48, to_release=76, explain=True)
print(result.status, result.targets(), result.decided_by)
best = result.view("best")[0]
for index in best.path + best.final_path:
    step = result.path.steps[index]
    at = step.release if step.release is not None else f"{step.old_release} to {step.new_release}"
    print(step.kind, step.source, "->", step.target, "| release", at, "|", step.reason)
