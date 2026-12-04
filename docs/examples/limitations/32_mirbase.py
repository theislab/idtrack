result = rhesus.convert("mml-mir-126", from_release=76, to_release=76)
print(result.status, result.targets(), "all:", result.targets("all"))
