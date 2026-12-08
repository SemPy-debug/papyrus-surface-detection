"""r4_verdict.py OUT MANIFEST - package 4's R3 numbers and R4 breakage screen (logs/decision_bar.md, 5 Dec 20:53).
Reads the per-volume official v15 caches of P2 as shipped (OUT/ens_tta_<labels>) and of P4 (OUT/p4_ens_tta_<labels>),
both with P2's post-processing key, for labels minfix (primary), closed and raw; prints the paired change P4 - P2 per
label set (mean, per scroll, better/worse, mean without 1642047701) and the per-volume table. R4: NOT submitted if the
minfix or the closed mean is lower by more than 0.015, or more than 3 volumes lose more than 0.05 on minfix."""
import csv
import json
import sys
from pathlib import Path

out, man = Path(sys.argv[1]), Path(sys.argv[2])
KEY = "a14ee1086b6caec6"
scroll = {r["id"]: r["scroll_id"] for r in csv.DictReader(open(man))}
assert len(scroll) == 22, len(scroll)


def load(d):
    v = {}
    for f in (d / "cache").glob(f"*_{KEY}.json"):
        v[f.name.rsplit("_", 1)[0]] = json.loads(f.read_text())["composite"]
    return v


stats, table = {}, {}
for lab in ("minfix", "closed", "raw"):
    a, b = load(out / f"ens_tta_{lab}"), load(out / f"p4_ens_tta_{lab}")
    assert set(a) == set(b) == set(scroll), (lab, len(a), len(b))
    d = {i: b[i] - a[i] for i in scroll}
    m = lambda ids: sum(d[i] for i in ids) / len(ids)
    s53 = [i for i in scroll if scroll[i] == "53997"]; s44 = [i for i in scroll if scroll[i] == "44430"]
    rest = [i for i in scroll if i != "1642047701"]
    st = dict(p2=sum(a.values()) / 22, p4=sum(b.values()) / 22, mean=m(list(scroll)), s53997=m(s53), s44430=m(s44),
              better=sum(x > 0 for x in d.values()), worse=sum(x < 0 for x in d.values()),
              worse_005=sum(x < -0.05 for x in d.values()), without_1642047701=m(rest), worst=min(d.values()))
    stats[lab] = st
    table[lab] = (a, b, d)
    print(f"{lab:6s} P2 {st['p2']:.4f}  P4 {st['p4']:.4f}  paired {st['mean']:+.4f} (better {st['better']} / worse "
          f"{st['worse']}; scroll 53997 {st['s53997']:+.4f}, 44430 {st['s44430']:+.4f}; without 1642047701 "
          f"{st['without_1642047701']:+.4f}; worst {st['worst']:+.4f}; worse by > 0.05: {st['worse_005']})")
print("\nper volume (P2 -> P4, change), minfix | closed | raw")
for i in sorted(scroll, key=lambda k: (scroll[k], k)):
    print(f"{i:>11s} {scroll[i]}  " + " | ".join(f"{table[l][0][i]:.4f} -> {table[l][1][i]:.4f} ({table[l][2][i]:+.4f})"
                                                  for l in ("minfix", "closed", "raw")))
fail = []
if stats["minfix"]["mean"] < -0.015:
    fail.append(f"minfix mean {stats['minfix']['mean']:+.4f} < -0.015")
if stats["closed"]["mean"] < -0.015:
    fail.append(f"closed mean {stats['closed']['mean']:+.4f} < -0.015")
if stats["minfix"]["worse_005"] > 3:
    fail.append(f"{stats['minfix']['worse_005']} volumes lose more than 0.05 on minfix")
print("\nVERDICT R4 " + ("FAIL: " + "; ".join(fail) if fail else
      f"PASS (breakage screen only; minfix {stats['minfix']['mean']:+.4f}, closed {stats['closed']['mean']:+.4f}, "
      f"raw {stats['raw']['mean']:+.4f}; a local gain is not required and is not claimed)"))
