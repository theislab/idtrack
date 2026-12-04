for api, query in ((rhesus, "100425060"), (mouse, "668009")):
    result = api.convert(query)
    print(api.describe().organism, query, "|", result.status, result.targets(), result.match, "read at", result.read_at)
