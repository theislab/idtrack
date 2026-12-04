from idtrack import releases

date = releases.release_date(67)
print(date.text, date.iso, date.sources)
print([d.release for d in releases.releases_in(2012)])
print(releases.release_date(2))
