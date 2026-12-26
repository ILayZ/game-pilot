"""Разметка кадров через Gemini: python det/label.py [СКОЛЬКО]. Ответы в det/raw.jsonl, уже размеченные пропускает."""
import glob,io,json,os,re,sys,time,urllib.error,base64
sys.path.insert(0,'.')
from PIL import Image,ImageStat
from bot.strategist import _post
MODELS=['gemini-3.5-flash-lite','gemini-3.1-flash-lite']
TEXT='''Frame from Five Nights at Freddy's: Security Breach. Find every visible MOVING enemy robot:
"chica": Glamrock Chica, white/pink chicken with yellow-green beak
"monty": green alligator with red mohawk and purple shoulder pads
"guard": white-faced security S.T.A.F.F. robot with cap on a wheeled base, holding a flashlight
"dj": giant DJ Music Man, spider-like, white face with big piano-key teeth
Even small, far, dark or partly hidden ones. NOT statues on a pedestal, posters, cardboard cut-outs, arcade machine art, trash bins, toys, or the player's own hand.
Reply with a JSON list only: [{"name":"guard","box_2d":[ymin,xmin,ymax,xmax]}], coordinates 0-1000. Empty list [] if there are none.'''
def data(p):
    im=Image.open(p).convert('RGB');g=min(3,45/max(1,ImageStat.Stat(im.convert('L')).mean[0]))
    if g>1.3: im=im.point(lambda v:min(255,int(v*g)))
    b=io.BytesIO();im.save(b,'JPEG',quality=88);return 'data:image/jpeg;base64,'+base64.b64encode(b.getvalue()).decode()
out='det/raw.jsonl';done={json.loads(l)['f'] for l in open(out,encoding='utf-8')} if os.path.exists(out) else set()
todo=[p for p in sorted(glob.glob('det/images/*.jpg')) if os.path.basename(p) not in done]
import random;random.Random(2).shuffle(todo);todo=todo[:int(sys.argv[1]) if len(sys.argv)>1 else None];use=list(MODELS);bad=0
import threading
from concurrent.futures import ThreadPoolExecutor
lock,nxt=threading.Lock(),{m:0.0 for m in MODELS}
def turn():
    """Чья очередь: модель и ожидание, не чаще 14 запросов в минуту на каждую."""
    with lock:
        if not use: return None
        m=min(use,key=nxt.get);at=max(time.time(),nxt[m]);nxt[m]=at+4.4
    time.sleep(max(0,at-time.time()));return m
def one(p):
    global bad
    for _ in range(3):
        m=turn()
        if not m: return
        try:
            r=_post({'model':m,'temperature':0,'max_tokens':600,'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':data(p)}},{'type':'text','text':TEXT}]}]},40)
            line=json.dumps({'f':os.path.basename(p),'m':m,'boxes':json.loads(re.search(r'\[.*\]',r,re.S).group(0))})
            with lock: open(out,'a',encoding='utf-8').write(line+'\n')
            return
        except urllib.error.HTTPError as e:
            body=re.sub(r'\s+',' ',e.read().decode('utf-8','replace'))
            with lock:
                print(m,e.code,body[:120],flush=True)
                if e.code==429 and 'PerDay' in body and m in use: use.remove(m)
                nxt[m]=max(nxt[m],time.time()+15)
        except Exception as e:
            print(os.path.basename(p),type(e).__name__,flush=True)
    bad+=1
with ThreadPoolExecutor(6) as pool: list(pool.map(one,todo))
print('готово',sum(1 for _ in open(out)) if os.path.exists(out) else 0,'ошибок',bad)
