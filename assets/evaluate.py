import json, os, sys, time
sys.path.insert(0, os.getcwd())
import cv2
import tsr

meta = json.load(open("assets/testset.json", encoding="utf-8"))
os.makedirs("assets/results", exist_ok=True)
out = []
for case in meta:
    im = cv2.imread(case["file"])
    t0 = time.perf_counter()
    dets, dbg = tsr.detect(im, debug=True)
    dt = (time.perf_counter() - t0) * 1000
    ann = tsr.annotate(im, dets)
    cv2.imwrite(f"assets/results/{case['id']}.jpg", ann)
    row = {
        "id": case["id"], "file": case["file"], "description": case["description"],
        "gt": case["ground_truth"], "ms": round(dt, 1),
        "detections": [d.as_dict() for d in dets],
    }
    out.append(row)
    gt = [g["category"] for g in case["ground_truth"]]
    got = [d.notes for d in dets]
    print(f"{case['id']} gt={gt} got={got} n={len(dets)} {dt:.0f}ms")
    for d in dets:
        print(f"    {d.label:28s} {d.confidence:.2f} {d.color:6s} {d.shape:8s} v={d.vertices} "
              f"bar=({d.bar_frac:.2f},{d.bar_thick:.2f}) bbox={d.bbox}")
json.dump(out, open("assets/results.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("mean ms", sum(r["ms"] for r in out) / len(out))
