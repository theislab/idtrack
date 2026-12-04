result = api.convert("TP53")  # to the snapshot release
print(result.status, result.targets(), result.route, result.change)
