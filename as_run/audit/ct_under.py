import sys, numpy as np, tifffile, csv, os
H=os.path.expanduser('~/vesuvius-work')
man={r['id']:r for r in csv.DictReader(open(f'{H}/data/val_all/manifest.csv'))}
cid=sys.argv[1]; sh=tuple(int(x) for x in sys.argv[2].split(','))
ct=tifffile.imread(man[cid]['image']).astype(np.float32); lab=tifffile.imread(man[cid]['label'])
c=(slice(8,-8),)*3
k=(lab!=2)[c]; g=(lab==1)[c]; ctc=ct[c]
def m(mask): return float(ctc[mask&k].mean())
ours=np.asarray(np.load(f'{H}/prob/p22_vm_ema_ep2800/{cid}.npy',mmap_mode='r')>=0.5)
m7=np.asarray(np.load(f'{H}/prob/m7/{cid}.npy',mmap_mode='r')>=0.5)
print(cid, 'ct dtype', tifffile.imread(man[cid]['image']).dtype, f'mean CT: known {float(ctc[k].mean()):.1f} | label {m(g):.1f} | m7 {m(m7[c]):.1f} | ours {m(ours[c]):.1f} | ours shifted{sh} {m(np.roll(ours,sh,axis=(0,1,2))[c]):.1f} | label-only-not-ours {m(g&~ours[c]):.1f} | ours-not-label {m(ours[c]&~g):.1f}')
