print(len(api.external_databases()), "external databases;", len(api.final_databases(115)), "final databases at 115")
print(sorted(set(api.external_databases()) - set(api.final_databases(115))))
