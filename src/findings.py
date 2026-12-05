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
# Кому уходит заявка. Всё, что касается камеры, сразу уходит подрядчику: у него свой доступ к камерам, и он сам решает,
# исправить удалённо через свою систему или выехать. vidit в заявке подсказывает, что попробовать сначала (шаг REMOTE —
# «удалённо, если у камеры есть такая функция»), и проверяет результат по новым снимкам. Ветки режет не подрядчик,
# а городская служба. Кому что уходит (или всё в единое окно) настраивает заказчик — см. app/server.py, SETTINGS.
CONTRACTOR = "подрядчик по обслуживанию камер"
CITY = "городская служба: обрезка деревьев"
REMOTE = "подрядчик, удалённо через свою систему (если у камеры есть такая функция)"
OPERATOR = "оператор"
WHO_SHORT = {REMOTE: "подрядчик по обслуживанию камер", CONTRACTOR: "подрядчик по обслуживанию камер",
             CITY: "городская служба", OPERATOR: "оператор"}            # кому уходит заявка
STEP_SHORT = {REMOTE: "подрядчик, удалённо", CONTRACTOR: "подрядчик, на месте", CITY: "городская служба", OPERATOR: "оператор"}


def recipient_of(who):
    """Кому уходит заявка по шагу: удалённый шаг делает тот же подрядчик, через свою систему."""
    return CONTRACTOR if who == REMOTE else who

# Неисправность, как её назовёт эксплуатация
FAULTS = {
    "no_signal": "Сигнал есть, изображения нет",
    "frozen": "Зависание видеопотока",
    "too_dark": "Не работает ИК-подсветка или закрыт объектив",
    "overexposed": "Засветка: сбита экспозиция или в объектив светит прожектор",
    "blur": "Сбит фокус",
    "dirt": "Грязный объектив или купол",
    "droplets_frost": "Капли или затуманенность купола (возможна разгерметизация)",
    "low_res_stream": "Камера отдаёт поток низкого качества",
    "ir_stuck": "Завис ИК-фильтр: днём включён ночной режим",
    "branches": "Препятствие в кадре: ветка или листва",
    "cobweb": "Грязный объектив: паутина",
    "stripes": "Помехи в видеосигнале (полосы, рябь)",
    "shift": "Сбит ракурс",
    "check": "Требует просмотра",
}

# Для перечня в интерфейсе (вкладка «Статистика») и README: группа, критичность, чем находим.
# Критично — камера не показывает то, ради чего стоит; некритично — показывает, но хуже.
# Погоду (дождь, снег, туман в кадре) дефектом камеры не считаем и не тревожим.
GROUP = {"no_signal": "Нет изображения", "frozen": "Нет изображения", "too_dark": "Нет изображения",
         "dirt": "Грязный объектив", "cobweb": "Грязный объектив",
         "droplets_frost": "Купол: капли, затуманенность", "branches": "Препятствие в кадре",
         "blur": "Настройки и ракурс", "overexposed": "Настройки и ракурс", "ir_stuck": "Настройки и ракурс", "shift": "Настройки и ракурс",
         "stripes": "Видеопоток и помехи", "low_res_stream": "Видеопоток и помехи", "check": "Требует просмотра"}
CRITICAL = {"no_signal", "frozen", "too_dark", "dirt", "droplets_frost", "branches", "blur", "shift"}
HOW = {"no_signal": "правила: кадр чёрный, хотя сигнал есть",
       "frozen": "правила: кадры серии не меняются",
       "too_dark": "правила + нейросеть: ночью почти чёрный кадр",
       "overexposed": "правила + нейросеть: пересвечена большая часть кадра",
       "blur": "нейросеть + проверка чёткости краёв",
       "dirt": "нейросеть + проверка контраста",
       "droplets_frost": "нейросеть + проверка чёткости",
       "low_res_stream": "нейросеть: мелкие детали теряются, поток низкого разрешения",
       "ir_stuck": "правила: цвет кадра днём",
       "branches": "нейросеть; ночью сначала исключаем конденсат",
       "cobweb": "нейросеть, только ночью в ИК",
       "stripes": "правила (полосы в кадре) + нейросеть",
       "shift": "сверка с эталоном камеры",
       "check": "правила заметили отклонение, нейросеть не подтвердила"}


def step(cause, who, do, check, onvif=None):
    """Шаг проверки: какую причину проверяем, кто делает, что делает, как система поймёт, что помогло."""
    return {"cause": cause, "who": who, "do": do, "check": check, "onvif": onvif}


AFTER = "кадр «после» от подрядчика: система сравнивает с порогами и эталоном, решает инженер"
SHARP = "новый снимок через 2 мин: чёткость краёв не ниже 0,3"

# Цепочка проверок: у одной картинки бывает несколько причин. Сначала то, что подрядчик может сделать удалённо через
# свою систему (если у камеры есть такая функция), и только если не помогло или функции нет — выезд. Результат vidit
# проверяет по новому снимку. Каждый следующий исполнитель видит, что уже пробовали. Поле onvif — справочно для
# подрядчика (какая функция камеры нужна), сам vidit камерам команд не шлёт.
PLANS = {
    "no_signal": [step("зависла камера или порт", REMOTE, "перезагрузить камеру / порт PoE", "через 3 мин от камеры снова идёт изображение", "SystemReboot"),
                  step("нет питания или обрыв линии", CONTRACTOR, "проверить питание и канал связи на месте", AFTER)],
    "frozen": [step("завис видеопоток", REMOTE, "перезагрузить камеру", "через 3 мин кадры снова меняются", "SystemReboot"),
               step("неисправна камера или канал", CONTRACTOR, "проверить камеру и канал связи на месте", AFTER)],
    "too_dark": [step("ИК-подсветка выключена в настройках", REMOTE, "включить ночной режим и ИК-подсветку",
                      "новый снимок: средняя яркость выше 40 из 255", "SetImagingSettings: IrCutFilter=OFF"),
                 step("неисправна ИК-подсветка, нет освещения или закрыт объектив", CONTRACTOR, "проверить ИК-подсветку, освещение и купол на месте", AFTER)],
    "overexposed": [step("сбита экспозиция", REMOTE, "настроить экспозицию / WDR", "новый снимок: пересвечено меньше 10% кадра",
                         "SetImagingSettings: Exposure, WideDynamicRange"),
                    step("в объектив светит прожектор или фонарь", CONTRACTOR, "изменить ракурс или закрыть источник света", AFTER)],
    "blur": [step("сбит фокус", REMOTE, "запустить автофокус", SHARP, "Imaging Move: AutoFocus"),
             step("механически сбит фокус или грязный купол", CONTRACTOR, "навести фокус на месте, при необходимости почистить купол", AFTER)],
    "dirt": [step("сбит фокус (по кадру не всегда отличить от грязи)", REMOTE, "запустить автофокус", SHARP, "Imaging Move: AutoFocus"),
             step("загрязнён купол", CONTRACTOR, "почистить купол / объектив", AFTER)],
    "droplets_frost": [step("капли или конденсат", REMOTE, "включить обогрев / дворник", "новый снимок через 30 мин: чёткость краёв не ниже 0,3",
                            "SendAuxiliaryCommand: tt:Wiper|On"),
                       step("нарушена герметичность или нет обогрева", CONTRACTOR, "протереть купол, проверить герметичность и обогрев", AFTER)],
    "low_res_stream": [step("выбран дополнительный поток", REMOTE, "переключить на основной поток", "новый снимок: полное разрешение, чёткость в норме",
                            "Media: основной профиль потока"),
                       step("сбиты настройки или прошивка", CONTRACTOR, "проверить настройки и прошивку камеры", AFTER)],
    "ir_stuck": [step("ИК-фильтр в ручном режиме", REMOTE, "вернуть ИК-фильтр в режим «авто»", "днём новый снимок снова цветной",
                      "SetImagingSettings: IrCutFilter=AUTO"),
                 step("заклинил механизм ИК-фильтра", CONTRACTOR, "почистить или заменить механизм ИК-фильтра", AFTER)],
    "branches": [step("ветка перед камерой", CITY, "обрезать ветки перед камерой", AFTER)],
    # ночью в ИК конденсат или наледь на части купола выглядят как светлые размытые ветки — сначала исключаем их удалённо
    "branches_night": [step("конденсат или наледь на куполе (ночью в ИК похожи на ветки)", REMOTE, "включить обогрев / дворник",
                            "новый снимок через 30 мин: чёткость краёв не ниже 0,3", "SendAuxiliaryCommand: tt:Wiper|On"),
                       step("ветка или листва перед камерой", CITY, "обрезать ветки перед камерой", AFTER)],
    "cobweb": [step("паутина на куполе", CONTRACTOR, "очистить купол от паутины", AFTER)],
    "stripes": [step("наводки по питанию или кабелю", CONTRACTOR, "проверить питание, заземление и кабель камеры", AFTER)],
    "shift": [step("PTZ-камера ушла с пресета", REMOTE, "вернуть камеру в пресет", "новый снимок совпадает с эталоном", "PTZ GotoPreset / GotoHomePosition"),
              step("сбито крепление", CONTRACTOR, "выставить ракурс на месте, проверить крепление", AFTER)],
    "check": [step("неясно", OPERATOR, "посмотреть кадр и решить, дефект это или норма", "решение оператора")],
}


def plan_summary(plan):
    return plan[0]["do"] + (f"; не помогло — {plan[1]['do']}" if len(plan) > 1 else "")


def catalog():
    """Перечень всего, что определяет vidit: для вкладки «Статистика» и README."""
    out = []
    for k in FAULTS:
        if k == "check":
            continue
        p = PLANS[k]
        out.append({"type": k, "fault": FAULTS[k], "group": GROUP[k], "critical": k in CRITICAL, "how": HOW[k],
                    "first": p[0]["do"], "first_who": STEP_SHORT[p[0]["who"]],
                    "then": p[1]["do"] if len(p) > 1 else None, "then_who": STEP_SHORT[p[1]["who"]] if len(p) > 1 else None})
    return out


# тип -> (неисправность; действие; первый шаг удалённый; команда ONVIF; кому первым) — собирается из FAULTS и PLANS,
# чтобы словарь был один
DEFECTS = {k: (FAULTS[k], plan_summary(PLANS[k]), PLANS[k][0]["who"] == REMOTE, PLANS[k][0]["onvif"], PLANS[k][0]["who"])
           for k in FAULTS}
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
DAY_CONTRAST = None        # обычный контраст дневных камер выгрузки (10-й и 90-й процентили), считается в main()


def defect(kind, severity, confidence, source, evidence="", area_pct=100.0):
    fault, action, remote, onvif, to = DEFECTS[kind]
    plan = PLANS[kind]
    return {"type": kind, "fault": fault, "severity": int(severity), "area_pct": area_pct, "action": action,
            "remote_fixable": remote, "onvif": onvif, "recipient": recipient_of(to),
            "fallback": recipient_of(plan[1]["who"]) if len(plan) > 1 and recipient_of(plan[1]["who"]) != recipient_of(to) else None,
            "plan": plan, "confidence": round(float(confidence), 2), "source": source, "evidence": evidence}


def persist(m, strict=True):
    """Основание от модели: на скольких кадрах серии и за какое время виден дефект.
    strict — считаем кадры выше порога тревоги; иначе — кадры, где модель считает дефект вероятнее нормы.
    Время — по времени файлов серии (метки в именах файлов — не время съёмки: яркость по ним не меняется день/ночь)."""
    if m is None or "n_frames" not in m or pd.isna(m.get("n_frames")):
        return "модель по ключевому кадру"
    hit = int(m.n_alarm) if strict else int(m.get("n_suspect", m.n_alarm))
    span = f"{m.span_min:.0f} мин" if m.span_min >= 1 else f"{m.span_min * 60:.0f} с"
    return f"держится на {hit} из {int(m.n_frames)} кадров серии, снятой за {span}"


# Проверка здравым смыслом для находок модели (по разбору «красных» камер части 4 глазами):
#  - ветки и капли на стекле не бывают у камеры в помещении -> такую находку выкидываем;
#  - если кадр резкий, это не расфокус, не грязь и не капли — модель увидела сцену (деревья, фары, мебель),
#    поэтому такую находку оставляем только «под вопросом», а не «не видит»;
#  - в помещении (ИК-коридоры, стеклянные двери) модель часто путает мягкую картинку с дефектом -> тоже «под вопросом».
OUTDOOR_ONLY = {"branches", "droplets_frost"}
BLURRY = {"blur", "dirt", "droplets_frost", "branches", "low_res_stream"}
SHARP = 150          # дисперсия лапласиана слоя А: у всех подтверждённых «мутных» дефектов она ниже 50
INDOOR = 0.15        # CLIP zero-shot: p_outdoor ниже — камера точно в помещении


# Паутина — новый класс, выучен только на синтетике. Глазами (04.12): днём модель путает её с тенью, забором,
# разметкой; настоящие случаи — ночью, когда ИК-подсветка отражается от нитей. Поэтому: только ночью, только если
# держится всю серию, и не выше «под вопросом» — решает оператор.
NIGHT_ONLY = {"cobweb"}
# «Поток низкого качества» — глазами (05.12, части 1–3): из 12 «не видит» 7 камер видят нормально, 3 сомнительные,
# у 2 другая поломка (битый поток, помеха у объектива). Как и паутина — не выше «под вопросом», решает оператор.
YELLOW_ONLY = {"cobweb", "low_res_stream"}


def cap_yellow(d):
    """Тип, которому система пока не доверяет «не видит»: сила не выше 2 — камера попадёт только «под вопрос»."""
    return dict(d, severity=min(d["severity"], 2), confidence=min(d["confidence"], 0.79)) if d["type"] in YELLOW_ONLY else d


def sanity(found, a, m):
    indoor = m is not None and float(m.p_outdoor) < INDOOR
    out = []
    for d in found:
        if d["source"].startswith("model"):
            if indoor and d["type"] in OUTDOOR_ONLY:
                continue
            if d["type"] in NIGHT_ONLY:
                if a.light == "day" or m is None or not bool(m.alarm):
                    continue
            d = cap_yellow(d)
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
        ev = f"средняя яркость кадра {a.brightness:.0f} из 255"
        found.append(defect("no_signal", 5, 0.9, "rule", ev) if a.contrast < 5 else defect("too_dark", 5, 0.85, "rule", ev))
    if bool(a.get("frozen", False)):
        found.append(defect("frozen", 4, 0.9, "rule", "первый и последний кадры серии совпадают"))
    if a.light == "day" and bool(a.is_ir):
        found.append(defect("ir_stuck", 3, 0.6, "rule", "днём кадр чёрно-белый, как в ИК-режиме"))
    # 2) модель
    muddy = crisp is not None and crisp < CRISP_MUDDY
    if m is not None and m.p_defect > 0.5 and m.top_defect in BLUR_LIKE and muddy:
        # модель подозревает муть + края размыты по всему кадру -> подтверждённый дефект, а не «на проверку»
        sev = max(int(m.severity), 5 if crisp < CRISP_BLIND else 4)
        ev = f"{persist(m, strict=False)}; края размыты по всему кадру (чёткость {crisp:.2f} при норме 0,3–0,7)"
        if DAY_CONTRAST and m.top_defect == "dirt" and a.light == "day" and a.contrast < 0.75 * DAY_CONTRAST[0]:
            # пелена: контраст ниже, чем у 90% дневных камер, — признак грязи/плёнки, а не чистого расфокуса
            ev += f"; контраст {a.contrast:.0f} при обычных для дня {DAY_CONTRAST[0]:.0f}–{DAY_CONTRAST[1]:.0f}"
        found.append(defect(m.top_defect, sev, max(float(m.p_defect), 0.8), "model+crisp", ev))
    elif m is not None:
        if m.alarm:
            found.append(defect(m.top_defect, m.severity, m.p_defect, "model", persist(m)))
        elif m.p_defect > SUSPECT_FROM and not rejected:
            found.append(defect(m.top_defect, max(1, m.severity - 1), m.p_defect * 0.6, "model",
                                f"модель не уверена: {persist(m, strict=False)}"))
    # 3) мягкие флаги слоя А -> одна запись «посмотреть оператору» с причинами (если оператор ещё не отклонил)
    reasons = [REASONS[f] for f in SOFT_FLAGS if bool(a.get(f, False))]
    if reasons and not rejected and not any(d["confidence"] >= 0.8 for d in found):
        d = defect("check", 2, 0.35, "rule", ", ".join(reasons))
        d["reasons"] = reasons
        found.append(d)
    found = sanity(found, a, m)
    for i, d in enumerate(found):
        if d["type"] == "branches" and a.light != "day":
            plan = PLANS["branches_night"]
            found[i] = dict(d, plan=plan, action=plan_summary(plan), remote_fixable=True, onvif=plan[0]["onvif"],
                            recipient=recipient_of(plan[0]["who"]), fallback=plan[1]["who"])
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

    la = pd.read_csv(DATA / f"layer_a_part{args.part}.csv", dtype={"camera_id": str}).set_index("camera_id")  # номера камер частей 1–3 — числа
    global DAY_CONTRAST
    DAY_CONTRAST = la[la.light == "day"].contrast.quantile([.1, .9]).tolist()
    mp = DATA / f"model_part{args.part}.csv"
    model = pd.read_csv(mp, dtype={"camera_id": str}).set_index("camera_id") if mp.exists() else None
    sp = DATA / f"stripes_part{args.part}.csv"
    stripes = pd.read_csv(sp, dtype={"camera_id": str}).set_index("camera_id") if sp.exists() else pd.DataFrame(columns=["stripes", "stripe_score"])
    fb = DATA / "operator_feedback.csv"
    rejected = set(pd.read_csv(fb, dtype={"camera_id": str}).query("verdict == 'normal'").camera_id) if fb.exists() else set()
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
                defects = [d for d in defects if d["type"] != "check"] + [defect("stripes", 3, conf, "rule",
                           "периодические горизонтальные полосы на кадрах серии")]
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
            # «в помещении» — только при уверенном CLIP (тот же порог, что в проверке здравым смыслом), иначе не пишем
            "is_outdoor": None if m is None else True if m.p_outdoor > 0.5 else False if m.p_outdoor < INDOOR else None,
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
