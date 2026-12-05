"""Проверка времени, впечатанного в кадр (OSD), против настоящего времени съёмки.

Отдельный скрипт-эксперимент: findings.json, сайт и модель не трогает.
Камера с неверным временем видит, но её запись плохо годится как доказательство:
часы сброшены (2000 год), сбит часовой пояс, или картинка давно не обновляется.

Шаг 1 — OCR (медленный, ~1 с на кадр, можно запускать кусками, продолжает с места остановки):
    ~/ocr_venv/bin/python src/timestamp.py ocr --budget 150
Шаг 2 — разбор и вывод (мгновенно, можно гонять сколько угодно):
    python3 src/timestamp.py check
Читает полосы сверху и снизу кадра локальной моделью EasyOCR (веса в ~/ocr_models), без облака.
"""
import argparse
import json
import os
import re
import time
from datetime import datetime, timedelta
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OCR_OUT = DATA / "timestamp_ocr.jsonl"
CHECK_OUT = DATA / "timestamp_check.csv"
STRIP = 0.14          # доля высоты кадра сверху и снизу, где обычно стоят дата и время
WIDTH = 1280          # кадр приводим к этой ширине перед OCR
ALLOW = "0123456789-/:. MonTueWedThuFriSatSun"
OK_SEC = 120          # расхождение до 2 минут — норма (время файла и время на кадре могут отличаться на секунды)


def cameras():
    return json.load(open(DATA / "findings.json", encoding="utf-8"))


# ---------- шаг 1: OCR ----------
def run_ocr(budget):
    import warnings
    warnings.filterwarnings("ignore")
    import cv2
    import easyocr
    reader = easyocr.Reader(["en"], gpu=False, model_storage_directory=os.path.expanduser("~/ocr_models"), verbose=False)
    done = set()
    if OCR_OUT.exists():
        done = {json.loads(l)["camera_id"] for l in OCR_OUT.open(encoding="utf-8")}
    todo = [c for c in cameras() if c["camera_id"] not in done]
    t0, n = time.time(), 0
    with OCR_OUT.open("a", encoding="utf-8") as fh:
        for c in todo:
            if time.time() - t0 > budget:
                break
            im = cv2.imread(str(DATA / c["evidence_frame"]))
            items = []
            if im is not None:
                h, w = im.shape[:2]
                im = cv2.resize(im, (WIDTH, int(h * WIDTH / w)))
                h = im.shape[0]
                for where, (y0, y1) in (("top", (0, int(h * STRIP))), ("bottom", (int(h * (1 - STRIP)), h))):
                    for box, txt, conf in reader.readtext(im[y0:y1], allowlist=ALLOW, detail=1, paragraph=False):
                        xs, ys = [p[0] for p in box], [p[1] for p in box]
                        items.append({"where": where, "x": int(min(xs)), "y": int((min(ys) + max(ys)) / 2),
                                      "text": txt, "conf": round(float(conf), 3)})
            fh.write(json.dumps({"camera_id": c["camera_id"], "checked_at": c["checked_at"], "items": items},
                                ensure_ascii=False) + "\n")
            fh.flush()
            n += 1
    left = len(todo) - n
    print(f"OCR: +{n} кадров за {time.time() - t0:.0f} с, осталось {left}")


# ---------- шаг 2: разбор ----------
# Время файла (mtime) у некоторых объектов — время выгрузки, а не съёмки: у DKMASH кадры идут ровно через 11:45.
# Поэтому расхождение в минутах не считаем неисправностью, тревожим только грубое — больше часа.
WRONG_SEC = 3600
SEP = r"\s*[-/. ]\s*"
YMD = re.compile(rf"((?:19|20)\d\d){SEP}(\d{{1,2}}){SEP}(\d{{1,2}})")
XXY = re.compile(rf"(\d{{1,2}}){SEP}(\d{{1,2}}){SEP}((?:19|20)\d\d)")
CLEAN_TIME = re.compile(r"\D{0,4}?(\d{2})\s*[:.]\s*(\d{2})\s*[:.]\s*(\d{2})(?!\d)")
FUZZY = re.compile(r"(\d{4,7})\s*[-/.]?\s*((?:19|20)\d\d)")      # «277411/2026»: разделитель прочитан как цифры


def lines(items):
    """Склеиваем куски текста в строки: одна полоса, близкая высота, слева направо."""
    out = []
    for where in ("top", "bottom"):
        rows = []
        for it in sorted((i for i in items if i["where"] == where), key=lambda i: i["y"]):
            if rows and abs(rows[-1][-1]["y"] - it["y"]) <= 12:
                rows[-1].append(it)
            else:
                rows.append([it])
        for r in rows:
            r.sort(key=lambda i: i["x"])
            out.append(" ".join(i["text"] for i in r))
    return out


def date_candidates(line, year_max):
    """Толкования даты: (дата, конец совпадения, чисто ли прочитано). Чисто — день и месяц двумя цифрами, год не из будущего."""
    out = []
    for m in YMD.finditer(line):
        y, a, b = m.groups()
        out.append((y, a, b, m.end()))
    for m in XXY.finditer(line):
        a, b, y = m.groups()
        out += [(y, b, a, m.end()), (y, a, b, m.end())]          # день-месяц и месяц-день
    fuzzy = []
    if not out:
        for m in FUZZY.finditer(line):
            d = m.group(1)
            fuzzy.append((m.group(2), d[-2:], d[:2], m.end()))
    res = []
    for (y, mo, d, end), q in [(o, "clean") for o in out] + [(o, "fuzzy") for o in fuzzy]:
        if q == "clean" and (len(mo) != 2 or len(d) != 2 or int(y) > year_max):
            q = "noisy"
        try:
            res.append((datetime(int(y), int(mo), int(d)), end, q))
        except ValueError:
            pass
    return res


def time_candidates(rest):
    """Время после даты. OCR путает разделители, поэтому берём цифры: первые шесть, а если не годятся — все способы выбрать ЧЧММСС."""
    m = CLEAN_TIME.match(rest)                       # ЧЧ:ММ:СС с разделителями — чисто, даже если дальше на кадре что-то ещё
    if m:
        hh, mm, ss = map(int, m.groups())
        if hh < 24 and mm < 60 and ss < 60:
            return [(timedelta(hours=hh, minutes=mm, seconds=ss), "clean")]
    digits = re.sub(r"\D", "", rest)[:8]
    if len(digits) < 4:
        return []
    out = []
    def ok(v):
        hh, mm, ss = int(v[:2]), int(v[2:4]), int(v[4:6])
        return timedelta(hours=hh, minutes=mm, seconds=ss) if hh < 24 and mm < 60 and ss < 60 else None
    if len(digits) >= 6 and ok(digits[:6]) is not None:
        out.append((ok(digits[:6]), "clean" if len(digits) == 6 else "noisy"))
    if len(digits) > 6:
        out += [(t, "noisy") for t in {ok("".join(c)) for c in combinations(digits, 6)} if t is not None]
    if len(digits) in (4, 5) and ok(digits[:4] + "00") is not None:
        out.append((ok(digits[:4] + "00"), "noisy"))
    return out


def human(sec):
    s = abs(int(sec))
    sign = "отстаёт" if sec < 0 else "спешит"
    if s >= 86400 * 365:
        return f"{sign} на {s / 86400 / 365:.0f} лет"
    if s >= 86400:
        return f"{sign} на {s / 86400:.1f} сут"
    if s >= 3600:
        return f"{sign} на {s / 3600:.1f} ч"
    if s >= 60:
        return f"{sign} на {s // 60} мин"
    return f"{sign} на {s} с"


def fuzzy_match(text, real):
    """Нет чистого разбора: есть ли в цифрах кадра ожидаемые дата и ЧЧ:ММ (±2 мин). Только подтверждает норму, тревогу не поднимает."""
    digits = re.sub(r"\D", "", text)
    day, mon = f"{real.day:02d}", f"{real.month:02d}"
    if str(real.year) not in digits or day not in digits or mon not in digits:
        return False
    for k in range(-2, 3):
        t = real + timedelta(minutes=k)
        if f"{t.hour:02d}{t.minute:02d}" in digits:
            return True
    return False


def judge(rec):
    real = datetime.fromisoformat(rec["checked_at"]).replace(tzinfo=None)
    best = None                                      # (osd, Δ, строка, качество)
    date_only = None
    for line in lines(rec["items"]):
        for d, end, qd in date_candidates(line, real.year):
            times = time_candidates(line[end:])
            if not times:
                delta = (d - real.replace(hour=0, minute=0, second=0)).total_seconds()
                if date_only is None or abs(delta) < abs(date_only[0]):
                    date_only = (delta, d.strftime("%Y-%m-%d"), line, qd)
                continue
            for t, qt in times:
                osd = d + t
                delta = (osd - real).total_seconds()
                q = "clean" if qd == qt == "clean" else "noisy"
                key = (abs(delta), q != "clean")
                if best is None or key < (abs(best[1]), best[3] != "clean"):
                    best = (osd, delta, line, q)
    alltext = " ".join(lines(rec["items"]))
    if best:
        osd, delta, line, q = best
        a = abs(delta)
        if a <= OK_SEC:
            verdict = "ok"
        elif a <= WRONG_SEC:
            verdict = "minutes"
        else:
            verdict = "wrong" if q == "clean" else ("ok" if fuzzy_match(alltext, real) else "uncertain")
        tz = verdict == "wrong" and a < 86400 and abs(a - round(a / 3600) * 3600) <= 180
        note = "" if verdict == "ok" else ("похоже, не настроен часовой пояс; " if tz else "") + human(delta)
        return {"verdict": verdict, "osd": osd.isoformat(sep=" "), "delta_sec": int(delta), "quality": q, "note": note, "ocr": line}
    if fuzzy_match(alltext, real):
        return {"verdict": "ok", "osd": "", "delta_sec": "", "quality": "fuzzy", "note": "дата и время нашлись в цифрах кадра", "ocr": alltext[:120]}
    if date_only:
        delta, d, line, qd = date_only
        if abs(delta) >= 86400 * 2:                  # дата не та даже с запасом на полночь
            return {"verdict": "wrong" if qd == "clean" else "uncertain", "osd": d, "delta_sec": int(delta), "quality": "date_only",
                    "note": f"дата на кадре {d}, время не прочитано", "ocr": line}
        return {"verdict": "date_ok", "osd": d, "delta_sec": "", "quality": "date_only",
                "note": "дата совпадает, время не прочитано", "ocr": line}
    return {"verdict": "unreadable" if rec["items"] else "no_text", "osd": "", "delta_sec": "", "quality": "",
            "note": "дату на кадре не нашёл" if rec["items"] else "текста с цифрами у краёв кадра нет", "ocr": alltext[:120]}


def run_check():
    import csv
    recs = [json.loads(l) for l in OCR_OUT.open(encoding="utf-8")]
    rows = []
    for r in recs:
        j = judge(r)
        rows.append({"camera_id": r["camera_id"], "checked_at": r["checked_at"][:19].replace("T", " "), **j})
    with CHECK_OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    cnt = Counter(r["verdict"] for r in rows)
    total = len(rows)
    print(f"камер: {total} (из {len(cameras())})")
    for k in ("ok", "minutes", "wrong", "uncertain", "date_ok", "unreadable", "no_text"):
        print(f"  {k:10s} {cnt[k]:5d}  {cnt[k] / total:6.1%}")
    print(f"файл: {CHECK_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["ocr", "check"])
    ap.add_argument("--budget", type=float, default=150, help="сколько секунд работать за один запуск OCR")
    a = ap.parse_args()
    run_ocr(a.budget) if a.step == "ocr" else run_check()
