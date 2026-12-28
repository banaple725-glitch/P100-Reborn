# SPDX-License-Identifier: MIT
"""Compare two single-step trace CSVs by exact position. No new acceptance gate.
Required: position,wall_us. Optional semicolon-free columns are ignored.
Numbers must be intervals from the same timing boundary, not sums of GPU events.
"""
import argparse, csv, math, statistics, json

def rows(f):
    out={}
    for r in csv.DictReader(f):
        p,y=int(r['position']),float(r['wall_us'])
        if p<0 or p in out or not math.isfinite(y) or y<=0: raise ValueError(f'bad row at {p}')
        out[p]=y
    if not out: raise ValueError('empty trace')
    return out

def summary(a,b,period):
    common=sorted(a.keys()&b.keys())
    if not common: raise ValueError('no matched positions')
    d=[a[p]-b[p] for p in common]
    phases={}
    for p,x in zip(common,d): phases.setdefault(p%period,[]).append(x)
    return dict(matched=len(common),left_only=len(a)-len(common),right_only=len(b)-len(common),
        baseline_mean_us=statistics.mean(a[p] for p in common),candidate_mean_us=statistics.mean(b[p] for p in common),
        mean_saved_us=statistics.mean(d),median_saved_us=statistics.median(d),
        phase={k:dict(n=len(v),median_saved_us=statistics.median(v)) for k,v in sorted(phases.items())})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline');p.add_argument('candidate');p.add_argument('--period',type=int,default=256)
    a=p.parse_args()
    if a.period<=0: p.error('period must be positive')
    with open(a.baseline,newline='') as x, open(a.candidate,newline='') as y:
        print(json.dumps(summary(rows(x),rows(y),a.period),indent=2,ensure_ascii=False))
