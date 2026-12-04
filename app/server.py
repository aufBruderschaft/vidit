"""Веб-интерфейс vidit: очередь камер, карточка камеры, решение оператора, заявка подрядчику.

Запуск:   python app/server.py      ->  http://localhost:8000
Читает data/findings.json и кадры data/frames/ (их собирает src/findings.py).
Решения оператора пишет в data/verdicts.json; «это норма» ещё и в data/operator_feedback.csv,
чтобы следующая проверка больше не поднимала тревогу по этой камере.
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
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
    "ir_stuck": "днём включён ночной режим", "branches": "ветки в кадре", "shift": "сдвиг ракурса",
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
    for c in out:
        c["verdict"] = v.get(c["camera_id"])
    return out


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


app.mount("/frames", StaticFiles(directory=DATA / "frames"), name="frames")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


if __name__ == "__main__":
    print("vidit: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
