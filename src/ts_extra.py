"""Доп. проверки к src/timestamp.py (эксперимент, сайт не трогает).

    ~/ocr_venv/bin/python src/ts_extra.py series --budget 150   # часть 4: идут ли часы между кадрами серии
    python3 src/ts_extra.py sheets                               # листы с полосой даты для проверки глазами
"""
import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))
import timestamp as ts  # noqa: E402

PART4 = Path.home() / "mnt" / "2026_11_25_14_44_20_Большая разовая выгрузка (часть 4 из 6)"
SERIES_OUT = DATA / "timestamp_series.jsonl"
SHEETS = DATA / "_ts_tmp" / "sheets"


def checked():
    return {r["camera_id"]: r for r in csv.DictReader(open(ts.CHECK_OUT, encoding="utf-8"))}


def run_series(budget):
    """Для камер части 4 с расхождением: OCR первого и последнего кадра серии (по mtime). Часы идут — сбито время;
    время на кадре стоит, а снимки сделаны в разное время — картинка зависла."""
    import warnings
    warnings.filterwarnings("ignore")
    import cv2
    import easyocr
    import pandas as pd
    reader = easyocr.Reader(["en"], gpu=False, model_storage_directory=os.path.expanduser("~/ocr_models"), verbose=False)
    man = pd.read_csv(DATA / "manifest_part4.csv", dtype={"camera_id": str})
    chk = checked()
    want = [c for c, r in chk.items() if r["verdict"] in ("wrong", "minutes", "uncertain")]
    done = set()
    if SERIES_OUT.exists():
        done = {json.loads(l)["camera_id"] for l in SERIES_OUT.open(encoding="utf-8")}
    t0, n = time.time(), 0
    with SERIES_OUT.open("a", encoding="utf-8") as fh:
        for cid in want:
            if cid in done:
                continue
            if time.time() - t0 > budget:
                break
            fr = man[man.camera_id == cid].sort_values("mtime")
            if len(fr) < 2:
                continue
            out = {"camera_id": cid, "frames": []}
            for row in (fr.iloc[0], fr.iloc[-1]):
                im = cv2.imread(str(PART4 / row["path"]))
                items = []
                if im is not None:
                    h, w = im.shape[:2]
                    im = cv2.resize(im, (ts.WIDTH, int(h * ts.WIDTH / w)))
                    h = im.shape[0]
                    for where, (y0, y1) in (("top", (0, int(h * ts.STRIP))), ("bottom", (int(h * (1 - ts.STRIP)), h))):
                        for box, txt, conf in reader.readtext(im[y0:y1], allowlist=ts.ALLOW, detail=1, paragraph=False):
                            xs, ys = [p[0] for p in box], [p[1] for p in box]
                            items.append({"where": where, "x": int(min(xs)), "y": int((min(ys) + max(ys)) / 2), "text": txt, "conf": round(float(conf), 3)})
                out["frames"].append({"path": row["path"], "checked_at": row["mtime"], "items": items})
            fh.write(json.dumps(out, ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
    left = len([c for c in want if c not in done]) - n
    print(f"серии: +{n} камер за {time.time() - t0:.0f} с, осталось {left}")


def series_report():
    res = {}
    if not SERIES_OUT.exists():
        return res
    for l in SERIES_OUT.open(encoding="utf-8"):
        r = json.loads(l)
        js = [ts.judge(f) for f in r["frames"]]
        osd = [j["osd"] for j in js]
        real = [datetime.fromisoformat(f["checked_at"]).replace(tzinfo=None) for f in r["frames"]]
        if all(len(o) == 19 for o in osd):
            d_osd = (datetime.fromisoformat(osd[1]) - datetime.fromisoformat(osd[0])).total_seconds()
            d_real = (real[1] - real[0]).total_seconds()
            if d_real >= 20 and abs(d_osd) <= 2:
                kind = "frozen"                      # снимки в разное время, а на кадре одно и то же время
            elif abs(d_osd - d_real) <= max(5, 0.1 * d_real):
                kind = "clock_runs"                  # часы идут как надо — значит, просто сбиты
            else:
                kind = "odd"
            res[r["camera_id"]] = {"kind": kind, "d_osd": d_osd, "d_real": d_real, "osd": osd}
        else:
            res[r["camera_id"]] = {"kind": "unread", "osd": osd}
    return res


def make_sheets(per_sheet=16):
    """Полосы с датой (верх/низ кадра, где её нашёл OCR) + что прочитано и время съёмки — для проверки глазами."""
    import cv2
    import numpy as np
    SHEETS.mkdir(parents=True, exist_ok=True)
    chk = checked()
    ocr = {json.loads(l)["camera_id"]: json.loads(l) for l in ts.OCR_OUT.open(encoding="utf-8")}
    cams = {c["camera_id"]: c for c in ts.cameras()}
    for verdict in ("wrong", "uncertain"):
        ids = [c for c, r in chk.items() if r["verdict"] == verdict]
        for k in range(0, len(ids), per_sheet):
            rows = []
            for cid in ids[k:k + per_sheet]:
                im = cv2.imread(str(DATA / cams[cid]["evidence_frame"]))
                h, w = im.shape[:2]
                im = cv2.resize(im, (ts.WIDTH, int(h * ts.WIDTH / w)))
                h = im.shape[0]
                its = ocr[cid]["items"]
                where = "bottom" if its and sum(i["where"] == "bottom" for i in its) > sum(i["where"] == "top" for i in its) else "top"
                strip = im[:int(h * ts.STRIP)] if where == "top" else im[int(h * (1 - ts.STRIP)):]
                strip = cv2.resize(strip, (960, int(strip.shape[0] * 960 / ts.WIDTH)))
                lab = np.zeros((26, 960, 3), np.uint8)
                r = chk[cid]
                txt = f"{cid}  real {r['checked_at']}  ocr {r['osd']}"
                cv2.putText(lab, txt, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
                rows += [lab, strip, np.full((3, 960, 3), (0, 0, 200), np.uint8)]
            cv2.imwrite(str(SHEETS / f"{verdict}_{k // per_sheet + 1:02d}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 75])
    print("листы:", sorted(p.name for p in SHEETS.glob("*.jpg")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["series", "series_report", "sheets"])
    ap.add_argument("--budget", type=float, default=150)
    a = ap.parse_args()
    if a.step == "series":
        run_series(a.budget)
    elif a.step == "series_report":
        from collections import Counter
        r = series_report()
        print(Counter(v["kind"] for v in r.values()))
        for c, v in list(r.items())[:40]:
            print(c, v)
    else:
        make_sheets()
