print(len(api.external_databases()), "external databases;", len(api.final_databases(116)), "final databases at 116")
print(sorted(set(api.external_databases()) - set(api.final_databases(116))))
