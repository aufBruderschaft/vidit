"""Веб-интерфейс vidit: очередь камер, карточка камеры, решение оператора, заявка подрядчику.

Запуск:   python app/server.py      ->  http://localhost:8000
Читает data/findings.json и кадры data/frames/ (их собирает src/findings.py).
Решения оператора пишет в data/verdicts.json; «это норма» ещё и в data/operator_feedback.csv,
чтобы следующая проверка больше не поднимала тревогу по этой камере.
"""
import csv
import datetime as dt
import gzip
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from findings import CITY, CONTRACTOR, DEFECTS, FAULTS, PLANS, REMOTE, WHO_SHORT, recipient_of  # noqa: E402  (словари неисправностей и цепочек — одни на весь проект)

DATA = ROOT / "data"
STATIC = Path(__file__).resolve().parent / "static"
VERDICTS = DATA / "verdicts.json"
KGD = dt.timezone(dt.timedelta(hours=2))

# названия неисправностей — из того же словаря, что и находки (как их назовёт эксплуатация)
TYPE_RU = {k: v[0] for k, v in DEFECTS.items()}
OUTBOX = DATA / "outbox"
CHANNEL = "папка outbox (заглушка: на её месте почта или API получателя)"

# Настройки заказчика: кому уходят заявки и как они закрываются. Меняются во вкладке «Статистика» → «Настройки».
SETTINGS = DATA / "settings.json"
SINGLE_WINDOW = "единое окно «Безопасного города» (дальше распределяют там)"
DEFAULT_SETTINGS = {"routing": "by_type", "close": "auto_confirm"}
SETTINGS_RU = {
    "routing": {"by_type": "По типу неисправности: камеры — подрядчику, ветки — городской службе",
                "single_window": "Всё в единое окно «Безопасного города», дальше распределяют там"},
    "close": {"auto": "Автоматически: пришёл кадр в норме — заявка закрыта",
              "auto_confirm": "Кадр в норме — заявка ждёт подтверждения человеком"},
}
OPEN = {"remote", "sent", "engineer", "verify"}       # заявка открыта: камера на контроле, повторно не отправляем

app = FastAPI(title="vidit")


def now():
    return dt.datetime.now(KGD).isoformat(timespec="seconds")


def load_findings():
    return json.loads((DATA / "findings.json").read_text(encoding="utf-8"))


def load_verdicts():
    return json.loads(VERDICTS.read_text(encoding="utf-8")) if VERDICTS.exists() else {}


def save_verdicts(v):
    VERDICTS.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")


def load_settings():
    s = json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.exists() else {}
    return {k: s.get(k, d) if s.get(k) in SETTINGS_RU[k] else d for k, d in DEFAULT_SETTINGS.items()}


def make_ticket(cam, number):
    """Заявка: что сломалось, на чём основан вывод, что сделать и кому. Поля приведём к форме из приложения к контракту."""
    main = cam["defects"][0] if cam["defects"] else None
    remote = bool(main and main["remote_fixable"])
    high = any(d["severity"] >= 4 for d in cam["defects"])
    obj, _, num = cam["camera_id"].partition("#")
    unknown = cam.get("status") == "unknown"
    return {
        "number": f"VID-{dt.date.today():%Y%m%d}-{number:04d}",
        "created_at": now(),
        "camera_id": cam["camera_id"],
        "object": f"{obj}, камера № {num}" if num else cam.get("group"),
        "address": "в выгрузке нет — подставляется из реестра камер «Безопасного города»",
        "fault": "; ".join(d.get("fault") or TYPE_RU.get(d["type"], d["type"]) for d in cam["defects"])
                 or ("нет данных с камеры" if unknown else "не указано"),
        "evidence": "; ".join(d["evidence"] for d in cam["defects"] if d.get("evidence"))
                    or (cam.get("note") or "кадр-доказательство приложен"),
        "work": main["action"] if main else ("проверить канал связи и питание камеры" if unknown else "осмотр"),
        "recipient": (main or {}).get("recipient") or DEFECTS["no_signal"][4],
        "fallback": (main or {}).get("fallback"),
        "method": "удалённо через систему подрядчика, без выезда" if remote else "выезд",
        "priority": "высокий" if high else "обычный",
        "frame": cam["evidence_frame"],
        "basis": "автоматическая проверка vidit, подтверждено оператором",
    }


def send_ticket(t):
    """«Отправка» заявки получателю. Сейчас — файл в outbox/<получатель>/; почта или API получателя — заменой этой функции."""
    folder = OUTBOX / re.sub(r"[^\w-]+", "_", t["recipient"]).strip("_")
    folder.mkdir(parents=True, exist_ok=True)
    t["sent_at"], t["channel"] = now(), CHANNEL
    (folder / f"{t['number']}.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    return t


def recall_ticket(t):
    """Отмена решения: заявку отзываем — переносим в outbox/_отозвано/, ничего не удаляя."""
    for f in OUTBOX.glob(f"*/{t['number']}.json"):
        if f.parent.name == "_отозвано":
            continue
        dst = OUTBOX / "_отозвано"
        dst.mkdir(parents=True, exist_ok=True)
        f.rename(dst / f"{f.parent.name}__{f.name}")


def plan_of(cam):
    """Цепочка проверок для главной находки камеры (для «нет данных» — как для «нет изображения»)."""
    main = cam["defects"][0] if cam["defects"] else None
    if main:
        return [dict(x) for x in (main.get("plan") or PLANS.get(main["type"], []))]
    return [dict(x) for x in PLANS["no_signal"]] if cam.get("status") == "unknown" else []


def start_case(cam, number, basis=None):
    """Оператор подтвердил: заявка сразу уходит исполнителю — подрядчику (ветки — городской службе). Подрядчик сам решает,
    исправить удалённо через свою систему или выехать; в заявке — что попробовать сначала и что потом.
    Камера встаёт на контроль: запоминаем снимок, по которому открыта заявка, — новые снимки сверяет reconcile()."""
    t = make_ticket(cam, number)
    if basis:
        t["basis"] = basis
    steps = [dict(x, status="pending") for x in plan_of(cam)]
    case = {"steps": steps, "history": [], "state": "sent", "active": None, "seen_at": cam.get("checked_at"), "repeats": 0}
    if steps:
        to = recipient_of(steps[0]["who"])
        todo = []
        for i, st in enumerate(steps):
            who = recipient_of(st["who"])
            how = ("удалённо, если у камеры есть такая функция: " if st["who"] == REMOTE
                   else "на месте: " if who == to else f"передать ({WHO_SHORT.get(who, who)}): ")
            todo.append(("" if i == 0 else "не поможет — ") + how + st["do"])
        single = load_settings()["routing"] == "single_window"
        t = dict(t, recipient=SINGLE_WINDOW if single else to, executor=to if single else None, fallback=None,
                 work="; ".join(todo), cause="; ".join(st["cause"] for st in steps),
                 check="vidit сверяет новые снимки камеры с порогами и эталоном; повторную заявку не отправляет",
                 method={CONTRACTOR: "подрядчик решает сам: удалённо через свою систему или выезд",
                         CITY: "выезд городской службы"}.get(to, "решение оператора"))
        t.pop("onvif", None)
    return case, send_ticket(t)


def activate(case, t, i):
    """Сделать активным шаг i и отправить заявку исполнителю шага. Удалённый шаг подрядчик делает через свою систему
    (если у камеры есть такая функция), vidit проверяет результат по новому снимку. В заявке — что уже пробовали.
    В режиме «единое окно» все заявки уходят туда, исполнитель шага остаётся подсказкой."""
    steps = case["steps"]
    if i >= len(steps):
        case["state"], case["active"] = "engineer", None       # все шаги не помогли — решает инженер
        return case, t
    st = steps[i]
    st["status"], st["at"] = "active", now()
    case["active"] = i
    remote = st["who"] == REMOTE
    case["state"] = "remote" if remote else "sent"
    single = load_settings()["routing"] == "single_window"
    t = dict(t, recipient=SINGLE_WINDOW if single else st["who"], executor=st["who"] if single else None,
             work=st["do"], cause=st["cause"], check=st["check"],
             method="удалённо через систему подрядчика, без выезда; нет такой функции у камеры — выезд" if remote else "выезд",
             fallback=steps[i + 1]["who"] if i + 1 < len(steps) else None, tried="; ".join(case["history"]) or None)
    t.pop("onvif", None)
    return case, send_ticket(t)


def reconcile(cams, v):
    """Контроль открытых заявок по новым снимкам (после пересборки findings.json).
    Камера снова в норме — заявка закрывается сама или ждёт подтверждения человеком (настройка заказчика).
    Камера всё ещё не видит — вторую заявку не шлём, отмечаем повтор в открытой."""
    close = load_settings()["close"]
    changed = False
    for cid, rec in v.items():
        case, cam = rec.get("case") or {}, cams.get(cid)
        if case and cam and "seen_at" not in case:      # заявки, открытые до появления контроля: начинаем с текущего снимка
            case["seen_at"], changed = cam.get("checked_at"), True
            continue
        if case.get("state") not in OPEN - {"verify"} or not cam or cam.get("checked_at") == case.get("seen_at"):
            continue
        case["seen_at"], changed = cam["checked_at"], True
        if cam["status"] == "green":
            note = f"новый снимок {cam['checked_at'][:16].replace('T', ' ')} — камера видит нормально"
            case["history"].append(note)
            if close == "auto":
                case["state"], case["active"] = "closed", None
                rec["ticket"] = dict(rec["ticket"], closed_at=now(), result=f"закрыто автоматически: {note}")
            else:
                case["state"] = "verify"
                rec["ticket"] = dict(rec["ticket"], result=f"{note}; ждёт подтверждения человеком")
        else:
            case["repeats"] = case.get("repeats", 0) + 1
            rec["ticket"] = dict(rec["ticket"], repeats=case["repeats"],
                                 still=f"снимок {cam['checked_at'][:16].replace('T', ' ')}: камера всё ещё не видит — повторную заявку не отправляем")
    return changed


FEEDBACK = DATA / "operator_feedback.csv"


def append_feedback(camera_id, verdict):
    """verdict: normal (ложная тревога) или defect:<тип> (оператор нашёл то, что пропустила система)."""
    new = not FEEDBACK.exists()
    with FEEDBACK.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["camera_id", "verdict", "by"])
        w.writerow([camera_id, verdict, f"оператор, {now()}"])


def drop_feedback(camera_id):
    """«Отменить решение» убирает и запись оператора из обратной связи (разметку, сделанную вручную заранее, не трогаем)."""
    if not FEEDBACK.exists():
        return
    with FEEDBACK.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    keep = [r for r in rows if not (len(r) >= 3 and r[0] == camera_id and r[2].startswith("оператор"))]
    with FEEDBACK.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(keep)


@app.get("/api/cameras")
def cameras():
    v = load_verdicts()
    out = load_findings()
    if reconcile({c["camera_id"]: c for c in out}, v):
        save_verdicts(v)
        refresh_report()
    ap = DATA / "assistant.json"
    helper = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {}
    refs = load_refs()
    for c in out:
        c["verdict"] = v.get(c["camera_id"])
        if refs.get(c["camera_id"]):
            c["reference"] = refs[c["camera_id"]]
        h = helper.get(c["camera_id"])
        # текст помощника показываем, только если он писался для тех же находок (после пересборки мог устареть)
        if h and h.get("text") and h.get("status") == c["status"] and h.get("defects") == [d["type"] for d in c["defects"]]:
            c["assistant"] = h["text"]
            c["assistant_model"] = h["model"]
    return out


import assistant as helper  # noqa: E402  (src/ уже в sys.path)
import report  # noqa: E402  (сводки для сайта считает src/report.py, сайт читает готовые app/static/report/*.json)


def refresh_report():
    """Пересобрать stats.json после изменений (решение оператора, настройки). Ошибка сводки не ломает работу."""
    try:
        report.write_stats()
    except Exception as e:  # noqa: BLE001
        print("report: не удалось пересобрать stats.json:", e)

LLM = {"model": None, "checked": 0.0}


def llm_model():
    """Какая модель доступна в Ollama; проверяем не чаще раза в 30 секунд."""
    if time.time() - LLM["checked"] > 30:
        LLM["checked"] = time.time()
        try:
            LLM["model"] = helper.pick_model("auto", timeout=2)
        except Exception:
            LLM["model"] = None
    return LLM["model"]


@app.get("/api/assistant")
def assistant_status():
    return {"model": llm_model()}


class Question(BaseModel):
    question: str


@app.post("/api/camera/{camera_id}/ask")
def ask_assistant(camera_id: str, body: Question):
    c = next((x for x in load_findings() if x["camera_id"] == camera_id), None)
    if c is None:
        raise HTTPException(404, "нет такой камеры")
    q = body.question.strip()[:300]
    if not q:
        raise HTTPException(400, "пустой вопрос")
    model = llm_model()
    if not model:
        raise HTTPException(503, "Помощник недоступен: запустите Ollama на этом компьютере")
    # модель видит только факты этой камеры и вопрос; кадр ей не передаём
    prompt = helper.facts(c) + f"\n\nВопрос оператора: {q}\nОтветь коротко, 1–3 предложения, только по фактам выше. Если в фактах ответа нет — так и скажи."
    try:
        return {"answer": helper.ask(model, prompt, timeout=40), "model": model}
    except Exception as e:
        raise HTTPException(504, f"Помощник не ответил: {e}")


class Verdict(BaseModel):
    verdict: str                      # confirm | reject | report | reset
    note: str = ""
    defect_type: Optional[str] = None  # для report: что увидел оператор


@app.post("/api/camera/{camera_id}/verdict")
def set_verdict(camera_id: str, body: Verdict):
    cams = {c["camera_id"]: c for c in load_findings()}
    if camera_id not in cams:
        raise HTTPException(404, f"камеры {camera_id} нет в findings.json")
    if body.verdict not in ("confirm", "reject", "report", "reset"):
        raise HTTPException(400, "verdict: confirm, reject, report или reset")
    if body.verdict == "report" and body.defect_type not in DEFECTS:
        raise HTTPException(400, f"неизвестный тип дефекта: {body.defect_type}")
    v = load_verdicts()
    old = v.get(camera_id) or {}
    if body.verdict in ("confirm", "report") and (old.get("case") or {}).get("state") in OPEN:
        # заявка по камере уже открыта: вторую не отправляем, отмечаем повтор
        old["case"]["repeats"] = old["case"].get("repeats", 0) + 1
        save_verdicts(v)
        return dict(old, duplicate=True)
    drop_feedback(camera_id)                         # новое решение заменяет прежнее
    if v.get(camera_id, {}).get("ticket"):
        recall_ticket(v[camera_id]["ticket"])       # прежнее решение с заявкой — заявку отзываем
    if body.verdict == "reset":
        v.pop(camera_id, None)
    else:
        rec = {"verdict": body.verdict, "note": body.note, "at": now()}
        number = sum(1 for x in v.values() if x.get("ticket")) + 1
        if body.verdict == "confirm":
            rec["case"], rec["ticket"] = start_case(cams[camera_id], number)
        elif body.verdict == "report":
            # оператор сам указал причину: система её пропустила или назвала неверно
            fault, action, remote, onvif, to = DEFECTS[body.defect_type]
            cam = dict(cams[camera_id], defects=[{"type": body.defect_type, "fault": fault, "severity": 3, "action": action,
                                                  "remote_fixable": remote, "onvif": onvif, "recipient": recipient_of(to),
                                                  "plan": PLANS[body.defect_type], "evidence": "оператор увидел на кадре"}])
            rec["defect_type"] = body.defect_type
            rec["case"], rec["ticket"] = start_case(cam, number, basis="отмечено оператором вручную")
            append_feedback(camera_id, f"defect:{body.defect_type}")
        else:
            append_feedback(camera_id, "normal")
        v[camera_id] = rec
    save_verdicts(v)
    refresh_report()
    return v.get(camera_id)


class StepResult(BaseModel):
    ok: bool


@app.post("/api/camera/{camera_id}/step")
def step_result(camera_id: str, body: StepResult):
    """Результат активного шага. В работе его даёт новый снимок камеры после команды (сравнение с порогом из шага);
    в прототипе камеры не подключены, поэтому результат передаёт интерфейс (кнопка помечена как симуляция)."""
    v = load_verdicts()
    rec = v.get(camera_id)
    if not rec or not rec.get("case") or rec["case"].get("active") is None:
        raise HTTPException(400, "у камеры нет активного шага")
    case = rec["case"]
    i = case["active"]
    st = case["steps"][i]
    st["status"], st["result_at"] = ("done" if body.ok else "failed"), now()
    case["history"].append(f"{st['do']} ({st['who']}) — {'помогло' if body.ok else 'не помогло'}")
    if body.ok:
        case["state"], case["active"], case["cause_found"] = "closed", None, st["cause"]
        rec["ticket"] = dict(rec["ticket"], closed_at=now(),
                             result=f"помогло: {st['do']}" + ("; выезд не понадобился" if st["who"] == REMOTE else ""))
    else:
        case, rec["ticket"] = activate(case, rec["ticket"], i + 1)
    v[camera_id] = rec
    save_verdicts(v)
    refresh_report()
    return rec


class Accept(BaseModel):
    ok: bool


@app.post("/api/camera/{camera_id}/accept")
def accept(camera_id: str, body: Accept):
    """Новый кадр в норме, заявка ждёт человека: принять работы или вернуть исполнителю."""
    v = load_verdicts()
    rec = v.get(camera_id)
    if not rec or (rec.get("case") or {}).get("state") != "verify":
        raise HTTPException(400, "заявка по камере не ждёт подтверждения")
    case = rec["case"]
    if body.ok:
        case["state"], case["active"] = "closed", None
        rec["ticket"] = dict(rec["ticket"], closed_at=now(), result="работы приняты: новый кадр в норме, подтвердил человек")
    else:
        case["state"] = "sent"
        case["history"].append("новый кадр показан человеку, работы не приняты — вернули исполнителю")
        rec["ticket"] = dict(rec["ticket"], result="работы не приняты — вернули исполнителю")
    save_verdicts(v)
    refresh_report()
    return rec


@app.get("/api/plans")
def plans():
    return {"plans": PLANS, "faults": FAULTS, "remote": REMOTE, "contractor": CONTRACTOR}


@app.get("/api/settings")
def get_settings():
    return {"value": load_settings(), "options": SETTINGS_RU}


class Settings(BaseModel):
    routing: Optional[str] = None
    close: Optional[str] = None


@app.post("/api/settings")
def set_settings(body: Settings):
    cur = load_settings()
    for k, val in body.model_dump().items():
        if val is None:
            continue
        if val not in SETTINGS_RU[k]:
            raise HTTPException(400, f"{k}: одно из {', '.join(SETTINGS_RU[k])}")
        cur[k] = val
    SETTINGS.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding="utf-8")
    refresh_report()
    return {"value": cur, "options": SETTINGS_RU}


# ---------------- Открытые камеры: дорожные камеры Финляндии (Fintraffic / digitraffic.fi) ----------------
# Открытые данные, лицензия CC 4.0 BY: можно использовать с указанием источника. Картинки обновляются ~раз в 10 минут.
# Берём только с этого сервера и только по id вида C0123456 — никаких произвольных адресов.
DT_HEADERS = {"Digitraffic-User": "vidit/kantcode-hackathon", "Accept": "application/json", "Accept-Encoding": "gzip"}
PRESET = re.compile(r"^C\d{7}$")
_open = {"cams": None, "checks": {}}


def _get(url, timeout=10):
    req = urllib.request.Request(url, headers=DT_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        return gzip.decompress(data) if r.headers.get("Content-Encoding") == "gzip" else data


@app.get("/api/open/cameras")
def open_cameras(n: int = 36):
    """Список открытых камер: по одному ракурсу с каждой N-й станции, чтобы покрыть всю страну."""
    if _open["cams"] is None:
        try:
            st = json.loads(_get("https://tie.digitraffic.fi/api/weathercam/v1/stations"))["features"]
        except Exception as e:  # нет сети — честно говорим об этом
            raise HTTPException(503, f"не удалось получить список камер Digitraffic: {e}")
        cams = []
        for f in sorted(st, key=lambda f: f["id"]):
            pr = [x["id"] for x in f["properties"].get("presets", []) if x.get("inCollection")]
            if f["properties"].get("collectionStatus") == "GATHERING" and pr:
                lon, lat = f["geometry"]["coordinates"][:2]
                cams.append({"id": pr[0], "name": f["properties"]["name"].replace("_", " "), "lat": lat, "lon": lon})
        _open["cams"] = cams
    cams = _open["cams"]
    step = max(1, len(cams) // n)
    return cams[::step][:n]


@app.get("/api/open/image/{preset}")
def open_image(preset: str, thumb: bool = False):
    if not PRESET.match(preset):
        raise HTTPException(400, "неверный id камеры")
    try:
        data = _get(f"https://weathercam.digitraffic.fi/{preset}.jpg" + ("?thumbnail=true" if thumb else ""))
    except Exception as e:
        raise HTTPException(502, f"камера не ответила: {e}")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/open/check/{preset}")
def open_check(preset: str):
    """Свежий кадр открытой камеры -> правила + модель. Результат держим 10 минут: чаще картинка и не обновляется."""
    if not PRESET.match(preset):
        raise HTTPException(400, "неверный id камеры")
    hit = _open["checks"].get(preset)
    if hit and time.time() - hit["t"] < 600:
        return hit["r"]
    try:
        data = _get(f"https://weathercam.digitraffic.fi/{preset}.jpg")
    except Exception as e:
        raise HTTPException(502, f"камера не ответила: {e}")
    from check import check_jpeg          # модель грузим только когда она нужна
    r = dict(check_jpeg(data), checked_at=now())
    _open["checks"][preset] = {"t": time.time(), "r": r}
    return r


app.mount("/frames", StaticFiles(directory=DATA / "frames"), name="frames")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


REFS = DATA / "references.json"     # эталон камеры: кадр, когда она точно видела нормально (из архива или назначен оператором)


def load_refs():
    return json.loads(REFS.read_text(encoding="utf-8")) if REFS.exists() else {}


@app.post("/api/camera/{camera_id}/reference")
def set_reference(camera_id: str):
    """«Сделать эталоном»: текущий кадр исправной камеры становится эталоном — с ним сравниваются будущие тревоги."""
    cams = {c["camera_id"]: c for c in load_findings()}
    cam = cams.get(camera_id)
    if not cam:
        raise HTTPException(404, f"камеры {camera_id} нет в findings.json")
    src = DATA / cam["evidence_frame"]
    name = "ref_" + re.sub(r"[^\w-]+", "_", camera_id) + src.suffix
    (DATA / "frames" / name).write_bytes(src.read_bytes())
    refs = load_refs()
    refs[camera_id] = {"frame": f"frames/{name}", "taken_at": cam.get("checked_at"), "set_at": now(), "by": "оператор"}
    REFS.write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    return refs[camera_id]


@app.get("/api/export.xlsx")
def export_xlsx():
    """Отчёт в Excel: сводка, проблемные камеры, заявки, претензии подрядчику, журнал, месяц (пример). Считает src/export.py."""
    import export                                    # noqa: PLC0415  (модуль из src/, путь добавлен выше)
    return Response(export.build(), media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": f'attachment; filename="{export.filename()}"'})


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


try:                                   # при старте сервера сводки пересобираются заново
    report.main()
except Exception as e:  # noqa: BLE001
    print("report: сводки не собраны:", e)

if __name__ == "__main__":
    print("vidit: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
