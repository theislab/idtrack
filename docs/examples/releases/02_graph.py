from idtrack import API

api = API.open("human")
dates = api.release_dates()
first, last = api.releases()[0], api.releases()[-1]
print(first, dates[first].text, "to", last, dates[last].text)
