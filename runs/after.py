"""Ожидания в маршруте: python runs/after.py УЗЕЛ СЕКУНДА ... (0 убирает); без аргументов показать"""
import json,sys
f="routes/west_arcade/route.json";R=json.load(open(f))
for i,t in zip(sys.argv[1::2],sys.argv[2::2]):
    R[int(i)].pop("after",None)
    if float(t): R[int(i)]["after"]=float(t)
if len(sys.argv)>1: json.dump(R,open(f,"w"))
print({i:n["after"] for i,n in enumerate(R) if n.get("after")})
