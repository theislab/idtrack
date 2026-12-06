for api, query, start in (
    (human, "Q15086", None), (human, "URS0000761A87", None), (human, "P53_HUMAN", None), (human, "IPI00025087", None),
    (mouse, "MGI:98834", None), (pig, "VGNC:100174", None), (mouse, "MGI:2687328", 49),
):
    result = api.convert(query, from_release=start, to_release=start)
    print(api.describe().organism, query, start or "", result.status)
