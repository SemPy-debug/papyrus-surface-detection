import sys, numpy as np, tifffile, csv, os
H=os.path.expanduser('~/vesuvius-work')
man={r['id']:r for r in csv.DictReader(open(f'{H}/data/val_all/manifest.csv'))}
cid=sys.argv[1]; model=sys.argv[2]
lab=tifffile.imread(man[cid]['label']); pred=np.asarray(np.load(f'{H}/prob/{model}/{cid}.npy',mmap_mode='r')>=0.5)
c=(slice(10,-10),)*3; g=(lab==1)[c]; k=(lab!=2)[c]
def D(sh):
    a=np.roll(pred, sh, axis=(0,1,2))[c]
    tp=np.count_nonzero(a&g&k); fp=np.count_nonzero(a&~g&k); fn=np.count_nonzero(~a&g&k)
    return 2*tp/max(2*tp+fp+fn,1)
res={}
for kk in range(-4,5):
    for name,sh in (('z',(kk,0,0)),('y',(0,kk,0)),('x',(0,0,kk)),('diag',(kk,kk,kk))):
        res[(name,kk)]=D(sh)
best=max(res,key=res.get)
print(cid, model, 'zero %.3f'%res[('y',0)], ' '.join(f"{n}{kk:+d}:{res[(n,kk)]:.3f}" for n in ('y','diag') for kk in range(-4,5)), '| best', best, '%.3f'%res[best])
