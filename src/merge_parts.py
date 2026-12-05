"""Сайт на всех обработанных частях: часть 4 (v2, красные проверены глазами) + части 1–3 (v3 со строгим порогом,
глазами не проверены, собраны на сервере в data/to_mac/).

    python src/merge_parts.py               # data/findings.json = часть 4 + части 1–3
    python src/merge_parts.py --only-part4  # вернуть сайт на одну часть 4

Часть 4 при первом запуске сохраняется в data/findings_part4.json. Если findings.py пересоберёт часть 4 —
снова удалите data/findings_part4.json и запустите объединение (иначе возьмётся старая копия).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
P4 = DATA / "findings_part4.json"
sys.path.insert(0, str(ROOT / "src"))
from findings import cap_yellow, recipient_of, score_and_status  # noqa: E402


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-part4", action="store_true")
    args = ap.parse_args()
    if not P4.exists():                                   # первая сборка: текущий findings.json — это часть 4
        cur = load(DATA / "findings.json")
        if any(c.get("part", 4) != 4 for c in cur):
            sys.exit("findings.json уже объединён, а копии части 4 нет — пересоберите часть 4: python src/findings.py ... --part 4")
        for c in cur:
            c["part"], c["eye_checked"], c["model"] = 4, True, "v2"
        P4.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
    out = load(P4)
    if not args.only_part4:
        for n in (1, 2, 3):
            f = DATA / "to_mac" / f"findings_part{n}.json"
            if f.exists():
                part = load(f)
                for c in part:    # собрано на сервере раньше — приводим к текущим правилам findings.py
                    defects = []
                    for d in c.get("defects", []):
                        d["recipient"] = recipient_of(d.get("recipient"))
                        if d.get("fallback") and recipient_of(d["fallback"]) == d["recipient"]:
                            d["fallback"] = None
                        defects.append(cap_yellow(d) if str(d.get("source", "")).startswith("model") else d)
                    c["defects"] = defects
                    if c["status"] != "unknown":
                        c["score"], c["status"] = score_and_status(defects)
                out += part
            else:
                print(f"нет {f.relative_to(ROOT)} — часть {n} пропущена")
    ids = [c["camera_id"] for c in out]
    assert len(ids) == len(set(ids)), "номера камер повторяются между частями"
    missing = [c["camera_id"] for c in out if c.get("evidence_frame") and not (DATA / c["evidence_frame"]).exists()]
    (DATA / "findings.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    parts = sorted({c.get("part", 4) for c in out})
    print(f"data/findings.json: {len(out)} камер, части {parts}; кадров не хватает: {len(missing)}")
    sys.path.insert(0, str(ROOT / "src"))
    import report
    report.main()


if __name__ == "__main__":
    main()
