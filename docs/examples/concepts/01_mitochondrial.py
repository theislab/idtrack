from idtrack import API

api = API.open("human")
result = api.convert("ENSG00000198744", from_release=55, to_release=53)
print(result.status, result.record_answer, result.note_codes())
