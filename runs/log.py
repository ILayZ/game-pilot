"""Журнал следования коротко: python runs/log.py ПРОГОН [ОТ_с ДО_с]"""
import json,sys
a,b=(float(x) for x in sys.argv[2:4]) if len(sys.argv)>3 else (0,1e9)
for i,l in enumerate(x for x in open(f"runs/play_20261226_{sys.argv[1]}.jsonl",encoding="utf-8") if '"follow"' in x):
    o=json.loads(l)
    if a<=o["t"]<=b: print(i,o["t"],o["place"],f"п{o['search']}" if o["search"] else "",f"о{o.get('dodges')}" if o.get("dodges") else "",o["points"],o["error"],"снос",o.get("drift"),o["heading"],"".join(k[0] for k in o["hold"]),end=" | ")
print()
