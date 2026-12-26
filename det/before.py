"""Кого и на каком расстоянии сеть видела перед поимкой, и как часто то же видно без поимки."""
import json,collections
R=collections.defaultdict(list)
for l in open('det/seen.jsonl',encoding='utf-8'):
    try: r=json.loads(l)
    except ValueError: continue
    R[r['run']].append(r)
A=collections.Counter()
for run,F in sorted(R.items()):
    E=[json.loads(l) for l in open(f'runs/play_{run}.jsonl',encoding='utf-8')];e=[x for x in E if x['event']=='route_end']
    if not e: continue
    over,t=bool(e[0].get('over')),e[0]['t'];s=[]
    for f in F:
        for n,c,a,h in f['seen']:
            if c>=.4 and n!='guard': s.append(f"{n[0]}{f['t']-t:.0f}s@{f['place'] or 0:.0f} {a:.0f}° h{h:.2f} c{c}")
    print(run,'ПОЙМАН' if over else 'иначе',round(e[0]['place']),'|',' ; '.join(s[-9:]))
