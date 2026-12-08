import numpy as np, tifffile, csv, os, itertools
H=os.path.expanduser('~/vesuvius-work')
rows=list(csv.DictReader(open(f'{H}/data/val_all/manifest.csv')))
cands=[(0,0,0),(-1,-1,-1),(-1,-1,0),(-1,0,-1),(0,-1,-1),(-1,0,0),(0,-1,0),(0,0,-1),(1,1,1)]
for r in rows:
    cid=r['id']; lab=tifffile.imread(r['label']); c=(slice(8,-8),)*3
    g=(lab==1)[c]; k=(lab!=2)[c]
    line=[cid, r['scroll_id']]
    for model in ('p22_vm_ema_ep2800','m7'):
        pred=np.asarray(np.load(f'{H}/prob/{model}/{cid}.npy',mmap_mode='r')>=0.5)
        ds={}
        for sh in cands:
            a=np.roll(pred, sh, axis=(0,1,2))[c]
            tp=np.count_nonzero(a&g&k); fp=np.count_nonzero(a&~g&k); fn=np.count_nonzero(~a&g&k)
            ds[sh]=2*tp/max(2*tp+fp+fn,1)
        b=max(ds,key=ds.get)
        line.append(f"{model[:4]} D0 {ds[(0,0,0)]:.3f} D(-1,-1,-1) {ds[(-1,-1,-1)]:.3f} D(+1,+1,+1) {ds[(1,1,1)]:.3f} best{b} {ds[b]:.3f}")
    print(' | '.join(line), flush=True)
