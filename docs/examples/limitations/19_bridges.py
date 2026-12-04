api = human
result = api.convert("ENSG00000198477", from_release=48, to_release=76, explain=True)
print(result.status, result.targets(), result.decided_by)
for check in result.path.shared_identifiers:
    if check.taken:
        print("   bridge", check.source, "->", check.target, [node for node, rule in check.through])
# How the gene ids whose history ends without a recorded gene are answered (decided_by; None: nothing).
for name in graphs:
    print(name, len(ended[name]), sorted(Counter(str(r.decided_by) for r in ended[name].values()).items()))
