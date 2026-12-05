"""Сводки для сайта считаются здесь, в Python; сайт их только показывает.

    python src/report.py      # -> app/static/report/stats.json и compare_v3.json

stats.json      — вкладка «Статистика»: статусы, неисправности, кому уходят заявки, день/ночь, объекты, заявки,
                  перечень всего, что определяет vidit.
compare_v3.json — ВРЕМЕННО: вкладка «Сравнение v3» (v2 в работе против v3 с ночного дообучения) — удалить после решения.

Сервер пересчитывает stats.json сам при старте и после каждого решения оператора; запускать вручную — если сервер
старый или данные пересобраны.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from findings import CITY, CONTRACTOR, CRITICAL, FAULTS, GROUP, OPERATOR, WHO_SHORT, catalog, recipient_of  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "app" / "static" / "report"
OPEN = {"remote", "sent", "engineer", "verify"}          # заявка открыта (как в app/server.py)
DEFAULT_SETTINGS = {"routing": "by_type", "close": "auto_confirm"}


def read_json(path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def settings():
    s = read_json(DATA / "settings.json", {})
    return {k: s.get(k, d) for k, d in DEFAULT_SETTINGS.items()}


def build_stats():
    v = read_json(DATA / "verdicts.json", {})
    # статус с учётом решения оператора: «это норма» — камера в норме, «причина другая» — не видит
    def effective(c):
        verdict = (v.get(c["camera_id"]) or {}).get("verdict")
        return dict(c, status="green") if verdict == "reject" else dict(c, status="red") if verdict == "report" else c
    cams = [effective(c) for c in read_json(DATA / "findings.json", [])]
    prob = [c for c in cams if c["status"] in ("red", "yellow")]
    main = lambda c: c["defects"][0]["type"] if c["defects"] else "check"  # noqa: E731
    by_type = {}
    for c in prob:
        by_type.setdefault(main(c), Counter())[c["status"]] += 1
    found_any = Counter(d["type"] for c in prob for d in c["defects"])
    single = settings()["routing"] == "single_window"
    who = Counter()
    for c in prob:
        plan = (c["defects"][0].get("plan") if c["defects"] else None) or []
        w = recipient_of(plan[0]["who"]) if plan else OPERATOR
        who["единое окно «Безопасного города»" if single and w != OPERATOR else WHO_SHORT.get(w, w)] += 1
    light = {k: {"total": sum(1 for c in cams if c.get("light") == k),
                 "problems": sum(1 for c in prob if c.get("light") == k)} for k in ("day", "twilight", "night")}
    groups, gprob = Counter(c.get("group") for c in cams), Counter(c.get("group") for c in prob)
    states = Counter((r.get("case") or {}).get("state") or r.get("verdict") for r in v.values())
    times = sorted(c["checked_at"] for c in cams if c.get("checked_at"))
    by_part = []
    for p in sorted({c.get("part", 4) for c in cams}):
        pc = [c for c in cams if c.get("part", 4) == p]
        st = Counter(c["status"] for c in pc)
        by_part.append({"part": p, "total": len(pc), "red": st["red"], "yellow": st["yellow"], "green": st["green"],
                        "unknown": st["unknown"], "eye_checked": all(c.get("eye_checked", True) for c in pc),
                        # красные, по которым оператор уже принял решение (заявка или «это норма») — проверены глазами
                        "red_checked": sum(1 for c in pc if c["status"] == "red" and c["camera_id"] in v),
                        "marked_normal": sum(1 for c in pc if (v.get(c["camera_id"]) or {}).get("verdict") == "reject"),
                        "model": pc[0].get("model", "v2")})
    return {
        "total": len(cams), "status": Counter(c["status"] for c in cams),
        "critical": sum(1 for c in prob if main(c) in CRITICAL), "noncritical": sum(1 for c in prob if main(c) not in CRITICAL),
        "period": [times[0], times[-1]] if times else None,
        "by_type": [{"type": k, "fault": FAULTS.get(k, k), "group": GROUP.get(k, ""), "critical": k in CRITICAL,
                     "red": n["red"], "yellow": n["yellow"]} for k, n in sorted(by_type.items(), key=lambda x: -sum(x[1].values()))],
        "who": [{"who": k, "n": n} for k, n in who.most_common()],
        "light": light,
        "groups": [{"group": g, "problems": n, "total": groups[g]} for g, n in gprob.most_common(8)],
        "tickets": {"sent": sum(1 for r in v.values() if r.get("ticket")), "open": sum(states[s] for s in OPEN - {"verify"}),
                    "verify": states["verify"], "closed": states["closed"], "normal": states["reject"],
                    "repeats": sum((r.get("case") or {}).get("repeats", 0) for r in v.values())},
        "catalog": [dict(x, found=found_any.get(x["type"], 0)) for x in catalog()],
        "by_part": by_part,
        "settings": settings(),
    }


def build_compare():
    """ВРЕМЕННО: v2 (data/findings.json) против v3 (data/compare_v3/findings_v3_part4.json) на части 4."""
    f3 = DATA / "compare_v3" / "findings_v3_part4.json"
    if not f3.exists():
        return None
    old = {c["camera_id"]: c for c in read_json(DATA / "findings.json", []) if c.get("part", 4) == 4}
    new = {c["camera_id"]: c for c in read_json(f3, [])}
    fb = DATA / "operator_feedback.csv"
    eye_normal = set()
    if fb.exists():
        with fb.open(encoding="utf-8", newline="") as fh:
            eye_normal = {r["camera_id"] for r in csv.DictReader(fh) if r.get("verdict") == "normal"} & old.keys()
    eye_bad = {c for c, x in old.items() if x["status"] == "red"}          # все красные v2 подтверждены глазами
    types = lambda c: [d["type"] for d in c["defects"]]  # noqa: E731
    flagged = lambda c: c["status"] in ("red", "yellow")  # noqa: E731
    rows = []
    for cid, a in old.items():
        b = new.get(cid)
        if not b or (a["status"], types(a)) == (b["status"], types(b)):
            continue
        grp = ("red" if "red" in (a["status"], b["status"]) else "new" if a["status"] == "green"
               else "left" if b["status"] == "green" else "type")
        rows.append({"camera_id": cid, "group": grp, "frame": a.get("evidence_frame"), "light": a.get("light"),
                     "v2": {"status": a["status"], "types": types(a)}, "v3": {"status": b["status"], "types": types(b)},
                     "eye": "normal" if cid in eye_normal else "defect" if cid in eye_bad else None})
    synth, rep = [], DATA / "model_report_v3.txt"
    if rep.exists():
        lines = rep.read_text(encoding="utf-8").splitlines()
        starts = [k for k, line in enumerate(lines) if line.startswith("СРАВНЕНИЕ")]
        if starts:
            synth = [line.strip() for line in lines[starts[0] + 1:] if line.strip()]
    return {
        "counts": {"v2": Counter(x["status"] for x in old.values()), "v3": Counter(x["status"] for x in new.values())},
        "eye": {"bad": len(eye_bad), "bad_red_v3": sum(new[c]["status"] == "red" for c in eye_bad if c in new),
                "bad_flag_v3": sum(flagged(new[c]) for c in eye_bad if c in new),
                "normal": len(eye_normal), "normal_flag_v2": sum(flagged(old[c]) for c in eye_normal),
                "normal_red_v2": sum(old[c]["status"] == "red" for c in eye_normal),
                "normal_flag_v3": sum(flagged(new[c]) for c in eye_normal if c in new),
                "normal_red_v3": sum(new[c]["status"] == "red" for c in eye_normal if c in new)},
        "rows": rows, "synth": synth,
    }


def write(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------- ПРИМЕРНЫЕ данные за месяц ----------
# Показывают, как будет выглядеть отчёт, когда снимки пойдут каждый день. Цифры ПРИДУМАНЫ (фиксированный seed,
# чтобы не менялись при каждом пересчёте). На сайте блок подписан «Примерные данные».
# Когда появится история заявок за месяц — заменить на расчёт с тем же форматом и "sample": False.
SAMPLE_TYPES = [  # (неисправность, заявок за месяц, среднее дней до устранения, кто устраняет)
    ("no_signal", 38, 1.2, "contractor"), ("dirt", 46, 3.4, "contractor"), ("droplets_frost", 27, 2.1, "contractor"),
    ("too_dark", 19, 2.8, "contractor"), ("blur", 14, 2.2, "contractor"), ("frozen", 12, 0.8, "contractor"),
    ("branches", 9, 9.5, "city"), ("shift", 8, 1.5, "contractor"), ("cobweb", 7, 3.0, "contractor"),
    ("stripes", 6, 1.9, "contractor")]
SAMPLE_CAMS = [  # (объект, номер-заготовка, неисправность, поломок за месяц, дней простоя, что предлагает vidit)
    ("NUM", 1188, "no_signal", 5, 6.5, "Каждый раз помогает перезагрузка, через неделю снова. Похоже на питание или кабель: "
                                      "нужен выезд на замену блока питания, а не очередная перезагрузка."),
    ("GUSEV", 61, "dirt", 4, 11.0, "Объектив грязнится примерно раз в неделю. Включить камеру в график плановой чистки."),
    ("SKYANTARNIY", 340, "droplets_frost", 4, 9.0, "Купол запотевает после каждой холодной ночи: вероятно, разгерметизация. "
                                                    "Заменить купол, а не протирать."),
    ("NUM", 2207, "frozen", 6, 2.5, "Картинка зависает каждые 4–5 дней. Обновить прошивку камеры."),
    ("LESNAYA3A", 71, "branches", 3, 17.0, "Ветку срезают, она снова закрывает обзор. Заявка в городскую службу на обрезку "
                                          "дерева целиком или перенос камеры."),
    ("POBEDI32", 41, "too_dark", 3, 8.0, "Ночью кадр чёрный: отказывает ИК-подсветка. Заменить подсветку или камеру."),
    ("GVARDEISK", 90, "shift", 3, 3.0, "Обзор сбивается каждый раз в одну и ту же сторону. Проверить крепление, возможен вандализм."),
    ("BAGRATIONOVSK", 80, "blur", 3, 6.0, "Фокус уходит снова после настройки. Заменить объектив."),
]


def build_month_sample(total, existing_ids):
    import random
    rnd = random.Random(20261130)
    days = []
    for d in range(1, 31):                       # ноябрь 2026
        red = 2.1 - 0.8 * (d - 1) / 29 + rnd.uniform(-0.25, 0.25)        # подрядчик разбирает очередь — доля падает
        yellow = 11.5 + rnd.uniform(-1.2, 1.2)
        if d in (17, 18, 19):                    # холодные ночи: капли и иней на куполах
            red, yellow = red + 0.5, yellow + 3.2
        if d == 24:                              # отключение питания на одном объекте
            red += 1.1
        days.append({"day": f"2026-11-{d:02d}", "red": round(red / 100 * total), "yellow": round(yellow / 100 * total)})
    types = [{"type": t, "fault": FAULTS[t], "tickets": n, "days": dd, "who": w} for t, n, dd, w in SAMPLE_TYPES]
    sent = sum(t["tickets"] for t in types)
    still_open = 25
    avg = sum(t["tickets"] * t["days"] for t in types) / sent
    by_who = {}
    for t in types:
        x = by_who.setdefault(t["who"], {"tickets": 0, "daysum": 0.0})
        x["tickets"] += t["tickets"]
        x["daysum"] += t["tickets"] * t["days"]
    who = [{"who": WHO_SHORT[CITY if k == "city" else CONTRACTOR], "tickets": x["tickets"],
            "days": round(x["daysum"] / x["tickets"], 1)} for k, x in by_who.items()]
    cams = []
    for group, num, t, times, down, advice in SAMPLE_CAMS:
        n = num
        while True:                              # номер-заготовка не должен совпасть с настоящей камерой
            cid = str(n) if group == "NUM" else f"{group}#{n}"
            if cid not in existing_ids:
                break
            n += 1
        cams.append({"camera_id": cid, "group": "" if group == "NUM" else group, "fault": FAULTS[t], "times": times,
                     "down_days": down, "advice": advice})
    return {"sample": True, "month": "ноябрь 2026", "total": total, "days": days,
            "tickets": {"sent": sent, "closed": sent - still_open, "open": still_open, "avg_days": round(avg, 1),
                        "overdue": 14, "repeat_cams": 11, "downtime_cam_days": round(sum(t["tickets"] * t["days"] for t in types))},
            "by_type": sorted(types, key=lambda t: -t["days"]), "who": who, "problem_cams": cams}


def build_learning():
    """Вкладка «Дообучение»: сколько примеров собрал оператор и как прошли проверку версии модели (из отчётов обучения)."""
    import re
    fb = []
    p = DATA / "operator_feedback.csv"
    if p.exists():
        with p.open(encoding="utf-8", newline="") as fh:
            fb = list(csv.DictReader(fh))
    models = []
    for tag, name, state, note, why in (
            ("", "v2", "в работе", "часть 4: синтетика + трудные нормы", "работает с первого дня; проверена глазами на части 4"),
            ("_v3", "v3", "не поставлена", "ночное дообучение: части 1–4, в 4 раза больше камер",
             "на трудных нормах и на кадрах части 4, проверенных глазами, ошибается чаще v2 — правило «не хуже прежней» не пройдено")):
        f = DATA / f"model_report{tag}.txt"
        if not f.exists():
            continue
        t = f.read_text(encoding="utf-8")
        g = lambda pat: (re.search(pat, t).group(1) if re.search(pat, t) else None)  # noqa: E731
        models.append({"name": name, "state": state, "note": note, "why": why,
                       "train": g(r"обучение (\d+)"), "test": g(r"проверка (\d+)"),
                       "fp": g(r"ЛОЖНЫЕ ТРЕВОГИ[^:]*: ([\d.]+)%"), "hard": g(r"трудных нормах[^:]*: [\d.]+% \((\d+ из \d+)\)"),
                       "type": g(r"ТИП верный[^:]*: ([\d.]+)%")})
    return {"normal": sum(r["verdict"] == "normal" for r in fb), "defect": sum(r["verdict"].startswith("defect:") for r in fb),
            "by_operator": sum((r.get("by") or "").startswith("оператор") for r in fb),
            "by_eye": sum((r.get("by") or "").startswith("проверка глазами") for r in fb), "total": len(fb),
            "next_at": 50, "models": models}


def write_stats():
    st = build_stats()
    st["learning"] = build_learning()
    ids = {c["camera_id"] for c in read_json(DATA / "findings.json", [])}
    st["month_sample"] = build_month_sample(st["total"], ids)
    write("stats.json", st)


def main():
    write_stats()
    print("app/static/report/stats.json — готово")
    cmp = build_compare()
    if cmp is not None:
        write("compare_v3.json", cmp)
        print(f"app/static/report/compare_v3.json — готово, отличий: {len(cmp['rows'])}")
    else:
        print("сравнение v3 пропущено: нет data/compare_v3/findings_v3_part4.json")


if __name__ == "__main__":
    main()
