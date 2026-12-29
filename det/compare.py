"""Static validation, or GP-33 time-of-delivery audit of reviewed recordings."""
import argparse
import glob
import hashlib
import math
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, ".")
from det.warning_metrics import (NAMES, analyse_run, iou, load_dataset, replay_run,
                          replay_summary, summarise)

N = list(NAMES)


def compare_frames(models):
    # Legacy frame-level evaluation preserved; not an encounter benchmark.
    import cv2
    from bot.enemies import Detector
    frames = []
    for p in sorted(glob.glob('det/set/images/val/*.jpg')):
        truth = []
        with open(p.replace('images','labels')[:-4]+'.txt') as file:
            for line in file:
                if line.strip():
                    k,x,y,w,h=map(float,line.split())
                    truth.append((N[int(k)],(x-w/2,y-h/2,x+w/2,y+h/2)))
        frames.append((cv2.imread(p),truth))
    for model in models:
        d=Detector(model,N)
        results=[(d.look(im,.25),truth) for im,truth in frames]
        for sure in (.4,.65):
            hit={n:0 for n in N}
            all_={n:0 for n in N}
            false={n:0 for n in N}
            for found,truth in results:
                left=list(truth)
                for n,b in truth:
                    all_[n]+=1
                for e in sorted((e for e in found if e.sure>=sure),key=lambda e:-e.sure):
                    j=max(range(len(left)),key=lambda i:iou(e.box,left[i][1]) if left[i][0]==e.name else 0,default=None)
                    if j is not None and left[j][0]==e.name and iou(e.box,left[j][1])>=.4:
                        hit[e.name]+=1
                        left.pop(j)
                    else:
                        false[e.name]+=1
            print(Path(model).name,'порог',sure,'|',' '.join(
                f'{n}: найдено {hit[n]}/{all_[n]}, ложных {false[n]};' for n in N))


def file_sha256(path):
    digest=hashlib.sha256()
    with open(path,"rb") as file:
        while chunk:=file.read(1024*1024):
            digest.update(chunk)
    return digest.hexdigest()


def inference_summary(runs):
    values=sorted(ms for run in runs for ms in run["inference_ms"])
    return dict(n=len(values),p50_ms=values[math.ceil(.5*len(values))-1] if values else None,
                p95_ms=values[math.ceil(.95*len(values))-1] if values else None)


def compare_warnings(index, models, score):
    runs=load_dataset(index)
    results=[dict(run=name,**analyse_run(manifest,review,score))
             for name,_,manifest,review in runs]
    out=dict(version=1,score=score,kind="recorded_encounters",runs=results,summary=summarise(results))
    if models:
        import cv2
        from bot.enemies import Detector
        # Identical immutable byte content for both models during this process:
        # read each image once and pass the same decoded array sequentially.
        # Avoid loading the entire corpus into RAM.
        detections=[[] for _ in models]
        model_hashes=[file_sha256(m) for m in models]
        detectors=[Detector(m,N) for m in models]
        warmed=False
        frame_index=0
        for name,p,manifest,review in runs:
            frames={f["frame"]:f for f in manifest["frames"]}
            per_model=[{} for _ in models]
            for label in sorted(review["labels"],key=lambda l:l["frame"]):
                frame=label["frame"]
                image=cv2.imread(str(p.parent/frames[frame]["file"]))
                if image is None:
                    raise ValueError(f"{name}: labelled frame missing or unreadable")
                if not warmed:
                    for d in detectors:
                        d.look(image,.25)
                    warmed=True
                # Rotate which model runs first to reduce order/caching bias.
                order=[(frame_index+i)%len(detectors) for i in range(len(detectors))]
                frame_index+=1
                for i in order:
                    d=detectors[i]
                    at=time.perf_counter()
                    found=d.look(image,.25)
                    elapsed=time.perf_counter()-at
                    per_model[i][frame]=dict(seconds=elapsed, candidates=[
                        dict(name=e.name,box=e.box,score=e.sure) for e in found])
            for i,observations in enumerate(per_model):
                detections[i].append(dict(run=name,**replay_run(manifest,review,observations,score)))
        if [file_sha256(m) for m in models]!=model_hashes:
            raise ValueError("model bytes changed during replay")
        out["offline_replay"]=[dict(model_index=i,model_name=Path(model).name,
                                    model_sha256=model_hashes[i],inference=inference_summary(rs),
                                    runs=rs,summary=replay_summary(rs))
                               for i,(model,rs) in enumerate(zip(models,detections))]
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models",nargs="*",help="local ONNX files; no training")
    parser.add_argument("--warnings",type=Path,help="private, reviewed split index")
    parser.add_argument("--score",type=float,default=.4,help="warning audit threshold (default .4)")
    args=parser.parse_args()
    if args.warnings:
        try:
            print(json.dumps(compare_warnings(args.warnings,args.models,args.score),
                             ensure_ascii=False,allow_nan=False,indent=2))
        except (ValueError,OSError) as exc:
            parser.exit(2,f"GP-33: {exc}\n")
    else:
        if not args.models:
            parser.error("provide ONNX models or --warnings INDEX")
        compare_frames(args.models)


if __name__=="__main__":
    main()
