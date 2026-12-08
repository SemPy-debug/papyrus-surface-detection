# plane_fill_check.py TUNE_DIR -- decision_bar amendment (b): per-volume change of the tuned best config with plane_fill
# against the same config without it, from the tuning cache (no scoring). Read-only.
import hashlib, json, sys
from dataclasses import asdict, replace
from pathlib import Path
from nnunet_comparison.sheet_postprocess import PostConfig
d = Path(sys.argv[1])
best = PostConfig.from_dict(json.loads((d / "best.json").read_text()))
if not best.plane_fill:
    sys.exit(f"best config has plane_fill=False: nothing to check ({d})")
alt = replace(best, plane_fill=False)
rep = json.loads((d / "report.json").read_text())
def cached(cfg, cid):
    f = d / "cache" / f"{cid}_{hashlib.sha1(cfg.to_json().encode()).hexdigest()[:16]}.json"
    return json.loads(f.read_text())["composite"] if f.exists() else None
rows, missing = [], []
for cid in rep["cases"]:
    a, b = cached(alt, cid), cached(best, cid)
    if a is None or b is None:
        missing.append(cid); continue
    rows.append((b - a, cid))
if missing:
    sys.exit(f"cache lacks {len(missing)} volumes for the config without plane_fill: score it (score_fixed) first: {missing[:5]}")
rows.sort()
worst = rows[0]
print(f"plane_fill: mean {sum(r[0] for r in rows)/len(rows):+.4f}; worst volume {worst[1]} {worst[0]:+.4f}; "
      f"largest gain {rows[-1][1]} {rows[-1][0]:+.4f}; better {sum(r[0] > 0 for r in rows)} worse {sum(r[0] < 0 for r in rows)}")
print("AMENDMENT (b) " + ("HOLDS" if worst[0] >= -0.003 else "FAILS: ship plane_fill=false"))
