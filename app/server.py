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
from findings import DEFECTS  # noqa: E402  (словарь «дефект -> действие» — один на весь проект)

DATA = ROOT / "data"
STATIC = Path(__file__).resolve().parent / "static"
VERDICTS = DATA / "verdicts.json"
KGD = dt.timezone(dt.timedelta(hours=2))

# названия дефектов для людей (как в словаре README)
TYPE_RU = {
    "no_signal": "нет изображения", "frozen": "изображение зависло", "too_dark": "слишком темно",
    "overexposed": "засветка", "blur": "расфокус", "dirt": "загрязнение объектива",
    "droplets_frost": "капли / иней / запотевание", "low_res_stream": "поток низкого качества",
    "ir_stuck": "днём включён ночной режим", "branches": "ветки в кадре", "shift": "сдвиг ракурса", "stripes": "полосы-помехи",
    "check": "подозрительный кадр",
}

app = FastAPI(title="vidit")


def now():
    return dt.datetime.now(KGD).isoformat(timespec="seconds")


def load_findings():
    return json.loads((DATA / "findings.json").read_text(encoding="utf-8"))


def load_verdicts():
    return json.loads(VERDICTS.read_text(encoding="utf-8")) if VERDICTS.exists() else {}


def save_verdicts(v):
    VERDICTS.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")


def make_ticket(cam, number):
    """Черновик заявки подрядчику. Поля — пока наши; заменим на форму из приложения к контракту."""
    main = cam["defects"][0] if cam["defects"] else None
    remote = bool(main and main["remote_fixable"])
    high = any(d["severity"] >= 4 for d in cam["defects"])
    return {
        "number": f"VID-{dt.date.today():%Y%m%d}-{number:04d}",
        "created_at": now(),
        "object": cam.get("group"),
        "camera_id": cam["camera_id"],
        "fault": "; ".join(TYPE_RU.get(d["type"], d["type"]) for d in cam["defects"])
                 or ("нет данных с камеры" if cam.get("status") == "unknown" else "не указано"),
        "work": main["action"] if main else ("проверить канал связи и питание камеры" if cam.get("status") == "unknown" else "осмотр"),
        "method": "удалённо, без выезда" if remote else "выезд бригады",
        "onvif": main.get("onvif") if remote else None,
        "priority": "высокий" if high else "обычный",
        "evidence": cam["evidence_frame"],
        "basis": "автоматическая проверка vidit, подтверждено оператором",
    }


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
    ap = DATA / "assistant.json"
    helper = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {}
    for c in out:
        c["verdict"] = v.get(c["camera_id"])
        h = helper.get(c["camera_id"])
        # текст помощника показываем, только если он писался для тех же находок (после пересборки мог устареть)
        if h and h.get("status") == c["status"] and h.get("defects") == [d["type"] for d in c["defects"]]:
            c["assistant"] = h["text"]
            c["assistant_model"] = h["model"]
    return out


import assistant as helper  # noqa: E402  (src/ уже в sys.path)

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
    drop_feedback(camera_id)                         # новое решение заменяет прежнее
    if body.verdict == "reset":
        v.pop(camera_id, None)
    else:
        rec = {"verdict": body.verdict, "note": body.note, "at": now()}
        number = sum(1 for x in v.values() if x.get("ticket")) + 1
        if body.verdict == "confirm":
            rec["ticket"] = make_ticket(cams[camera_id], number)
        elif body.verdict == "report":
            # оператор сам указал причину: система её пропустила или назвала неверно
            action, remote, onvif = DEFECTS[body.defect_type]
            cam = dict(cams[camera_id], defects=[{"type": body.defect_type, "severity": 3, "action": action,
                                                  "remote_fixable": remote, "onvif": onvif}])
            rec["defect_type"] = body.defect_type
            rec["ticket"] = make_ticket(cam, number)
            rec["ticket"]["basis"] = "отмечено оператором вручную"
            append_feedback(camera_id, f"defect:{body.defect_type}")
        else:
            append_feedback(camera_id, "normal")
        v[camera_id] = rec
    save_verdicts(v)
    return v.get(camera_id)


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


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


if __name__ == "__main__":
    print("vidit: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
