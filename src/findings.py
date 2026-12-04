"""Сборка data/findings.json — единственный файл, который читает интерфейс.

Собираем по каждой камере:
  1) жёсткие правила слоя А (почти чёрный кадр, нет сигнала, зависание, днём в ИК, кадр не читается);
  2) тревоги модели (src/model.py): тип, сила, уверенность;
  3) мягкие флаги слоя А, не подтверждённые моделью -> «на проверку оператору» (низкая уверенность);
  4) обратная связь оператора (data/operator_feedback.csv): «это норма» -> мягкие флаги камеры больше не показываем.
Каждый дефект получает действие из словаря: удалённо (ONVIF) или выезд.

Запуск:
    python src/findings.py "<папка части>" --part 4            # + кадры-доказательства в data/frames/
Результат: data/findings.json
"""
import argparse
import json
from pathlib import Path

import sys

import cv2
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layer_a import crispness  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# тип дефекта -> (действие, можно ли удалённо, ONVIF-команда или None)
DEFECTS = {
    "no_signal": ("проверить питание и канал связи", False, None),
    "frozen": ("перезагрузить камеру", True, "SystemReboot"),
    "too_dark": ("проверить ИК-подсветку / освещение", False, None),
    "overexposed": ("настроить экспозицию / WDR", True, "SetImagingSettings: Exposure, WideDynamicRange"),
    "blur": ("запустить автофокус; не помогло — навести фокус на месте", True, "Imaging Move: AutoFocus"),
    "dirt": ("почистить объектив / купол", False, None),
    "droplets_frost": ("включить дворник / обогрев; не помогло — выезд", True, "SendAuxiliaryCommand: tt:Wiper|On"),
    "low_res_stream": ("переключить на основной поток", True, "Media: основной профиль потока"),
    "ir_stuck": ("вернуть ИК-фильтр в режим «авто»", True, "SetImagingSettings: IrCutFilter=AUTO"),
    "branches": ("обрезать ветки", False, None),
    "stripes": ("проверить питание, заземление и кабель камеры", False, None),
    "shift": ("вернуть ракурс / пресет", True, "PTZ GotoPreset / GotoHomePosition"),
    "check": ("посмотреть оператору: кадр подозрительный", False, None),
}
SOFT_FLAGS = ["f_too_dark", "f_low_contrast", "f_blur", "f_letterbox"]
REASONS = {"f_too_dark": "очень тёмный кадр", "f_low_contrast": "низкий контраст",
           "f_blur": "мало резкости", "f_letterbox": "чёрные поля по краям"}
SUSPECT_FROM = 0.7         # модель не уверена до тревоги, но выше этого — «на проверку»

# Дефекты, которые размывают картинку. Модель по одному кадру может занизить их силу и уверенность
# (так было: кадр в каплях почти пустой, а «видимость 93»). Поэтому проверяем вторым, независимым
# измерением — чёткостью краёв (layer_a.crispness). Совпали оба сигнала -> дефект подтверждён.
BLUR_LIKE = {"blur", "dirt", "droplets_frost", "low_res_stream"}
CRISP_MUDDY = 0.15         # ниже — края размыты по всему кадру (норма обычно 0.3-0.7)
CRISP_BLIND = 0.07         # ниже — почти ничего не видно


def defect(kind, severity, confidence, source, area_pct=100.0):
    action, remote, onvif = DEFECTS[kind]
    return {"type": kind, "severity": int(severity), "area_pct": area_pct, "action": action,
            "remote_fixable": remote, "onvif": onvif, "confidence": round(float(confidence), 2), "source": source}


# Проверка здравым смыслом для находок модели (по разбору «красных» камер части 4 глазами):
#  - ветки и капли на стекле не бывают у камеры в помещении -> такую находку выкидываем;
#  - если кадр резкий, это не расфокус, не грязь и не капли — модель увидела сцену (деревья, фары, мебель),
#    поэтому такую находку оставляем только «под вопросом», а не «не видит»;
#  - в помещении (ИК-коридоры, стеклянные двери) модель часто путает мягкую картинку с дефектом -> тоже «под вопросом».
OUTDOOR_ONLY = {"branches", "droplets_frost"}
BLURRY = {"blur", "dirt", "droplets_frost", "branches", "low_res_stream"}
SHARP = 150          # дисперсия лапласиана слоя А: у всех подтверждённых «мутных» дефектов она ниже 50
INDOOR = 0.15        # CLIP zero-shot: p_outdoor ниже — камера точно в помещении


def sanity(found, a, m):
    indoor = m is not None and float(m.p_outdoor) < INDOOR
    out = []
    for d in found:
        if d["source"].startswith("model"):
            if indoor and d["type"] in OUTDOOR_ONLY:
                continue
            if indoor or (float(a.sharpness) > SHARP and d["type"] in BLURRY):
                d = dict(d, severity=min(d["severity"], 2), confidence=min(d["confidence"], 0.79))
        out.append(d)
    return out


def camera_defects(a, m, rejected, crisp=None):
    """a — строка слоя А, m — строка модели (или None), rejected — оператор сказал «норма»,
    crisp — чёткость краёв кадра (None, если не посчитана)."""
    found = []
    # 1) жёсткие правила: такие кадры модель может не знать, а правило не ошибается
    if a.brightness < 8:
        found.append(defect("no_signal", 5, 0.9, "rule") if a.contrast < 5 else defect("too_dark", 5, 0.85, "rule"))
    if bool(a.get("frozen", False)):
        found.append(defect("frozen", 4, 0.9, "rule"))
    if a.light == "day" and bool(a.is_ir):
        found.append(defect("ir_stuck", 3, 0.6, "rule"))
    # 2) модель
    muddy = crisp is not None and crisp < CRISP_MUDDY
    if m is not None and m.p_defect > 0.5 and m.top_defect in BLUR_LIKE and muddy:
        # модель подозревает муть + края размыты по всему кадру -> подтверждённый дефект, а не «на проверку»
        sev = max(int(m.severity), 5 if crisp < CRISP_BLIND else 4)
        found.append(defect(m.top_defect, sev, max(float(m.p_defect), 0.8), "model+crisp"))
    elif m is not None:
        if m.alarm:
            found.append(defect(m.top_defect, m.severity, m.p_defect, "model"))
        elif m.p_defect > SUSPECT_FROM and not rejected:
            found.append(defect(m.top_defect, max(1, m.severity - 1), m.p_defect * 0.6, "model"))
    # 3) мягкие флаги слоя А -> одна запись «посмотреть оператору» с причинами (если оператор ещё не отклонил)
    reasons = [REASONS[f] for f in SOFT_FLAGS if bool(a.get(f, False))]
    if reasons and not rejected and not any(d["confidence"] >= 0.8 for d in found):
        d = defect("check", 2, 0.35, "rule")
        d["reasons"] = reasons
        found.append(d)
    found = sanity(found, a, m)
    # один тип — одна запись, с максимальной уверенностью
    best = {}
    for d in found:
        if d["type"] not in best or d["confidence"] > best[d["type"]]["confidence"]:
            best[d["type"]] = d
    return sorted(best.values(), key=lambda d: -d["confidence"])


def crisp_of(a, frame_path):
    """Чёткость краёв: из слоя А, а если там ещё нет колонки — по кадру-доказательству (та же ширина 960)."""
    if "crisp" in a and pd.notna(a.crisp):
        return float(a.crisp)
    bgr = cv2.imread(str(frame_path))
    return None if bgr is None else crispness(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))


def jpeg_complete(path):
    """Файл кадра дописан до конца (есть маркер конца JPEG FFD9)? Обрезанный файл даёт серое поле вместо картинки."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 256))
            tail = fh.read().rstrip(b"\x00")
        return tail.endswith(b"\xff\xd9")
    except OSError:
        return False


def score_and_status(defects):
    score = 100.0
    for d in defects:
        score *= max(0.0, 1 - 0.17 * d["severity"] * d["confidence"])
    if any(d["confidence"] >= 0.8 and d["severity"] >= 3 for d in defects):
        status = "red"
    elif defects:
        status = "yellow"
    else:
        status = "green"
    return int(round(score)), status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_dir")
    ap.add_argument("--part", type=int, required=True)
    ap.add_argument("--no-frames", action="store_true", help="не выгружать кадры-доказательства")
    args = ap.parse_args()

    la = pd.read_csv(DATA / f"layer_a_part{args.part}.csv").set_index("camera_id")
    mp = DATA / f"model_part{args.part}.csv"
    model = pd.read_csv(mp).set_index("camera_id") if mp.exists() else None
    sp = DATA / f"stripes_part{args.part}.csv"
    stripes = pd.read_csv(sp).set_index("camera_id") if sp.exists() else pd.DataFrame(columns=["stripes", "stripe_score"])
    fb = DATA / "operator_feedback.csv"
    rejected = set(pd.read_csv(fb).query("verdict == 'normal'").camera_id) if fb.exists() else set()
    frames = DATA / "frames"
    frames.mkdir(exist_ok=True)

    out = []
    for cam, a in la.iterrows():
        safe = cam.replace("#", "_")                 # «#» в адресе браузер считает якорем — в имени файла заменяем
        m = model.loc[cam] if model is not None and cam in model.index else None
        note = None
        if bool(a.unreadable) or not jpeg_complete(Path(args.raw_dir) / a.path):
            # не дефект камеры, а отсутствие данных: судить по такому кадру нельзя
            defects, score, status = [], 0, "unknown"
            note = "от камеры пришёл повреждённый кадр (файл обрезан), судить о камере нельзя: проверить канал связи"
        else:
            defects = camera_defects(a, m, cam in rejected, crisp_of(a, frames / f"{safe}.jpg"))
            if cam in stripes.index and bool(stripes.loc[cam, "stripes"]):
                # правило src/stripes.py: периодические горизонтальные полосы на тёмном кадре
                conf = min(0.95, 0.6 + float(stripes.loc[cam, "stripe_score"]))
                defects = [d for d in defects if d["type"] != "check"] + [defect("stripes", 3, conf, "rule")]
                defects.sort(key=lambda d: -d["confidence"])
            score, status = score_and_status(defects)
        if not args.no_frames and not (frames / f"{safe}.jpg").exists():
            bgr = cv2.imread(str(Path(args.raw_dir) / a.path))
            if bgr is not None:
                h, w = bgr.shape[:2]
                cv2.imwrite(str(frames / f"{safe}.jpg"), cv2.resize(bgr, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA),
                            [cv2.IMWRITE_JPEG_QUALITY, 82])
        out.append({
            "camera_id": cam, "group": a.group if "group" in a else cam.split("#")[0],
            "checked_at": a.mtime, "light": a.light,
            "is_outdoor": None if m is None else bool(m.p_outdoor > 0.5),
            "lat": None, "lon": None,                # координат в данных нет — заглушка до реестра камер
            "score": score, "status": status, "defects": defects,
            "operator_verdict": "normal" if cam in rejected else None,
            "note": note,
            "evidence_frame": f"frames/{safe}.jpg", "reference_frame": None,
        })

    order = {"red": 0, "yellow": 1, "unknown": 2, "green": 3}
    out.sort(key=lambda r: (order[r["status"]], r["score"]))
    (DATA / "findings.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    st = pd.Series([r["status"] for r in out]).value_counts().to_dict()
    print(f"data/findings.json: {len(out)} камер, статусы {st}")
    for r in out[:15]:
        print(f"  {r['status']:6s} {r['score']:3d} {r['camera_id']:20s} " +
              ", ".join(f"{d['type']}({d['severity']},{d['confidence']},{d['source']})" for d in r["defects"]))


if __name__ == "__main__":
    main()
