"""LLM-помощник оператора: заранее пишет пояснение по каждой камере из очереди.

Работает локально через Ollama (кадры и данные никуда не уходят). Модели даём только факты из
findings.json и прямо запрещаем выдумывать адреса, модели камер, сроки и нормы. Решение — за оператором.
Тексты кладём в data/assistant.json (отдельно от findings.json, чтобы пересборка находок их не стирала);
сервер подмешивает их в карточку камеры.

Запуск (на машине, где запущен `ollama serve`):
    python src/assistant.py                     # сам берёт установленную модель (сначала gemma)
    python src/assistant.py --model gemma3n:e2b # или указать точное имя из `ollama list`
    python src/assistant.py --dry-run          # показать запрос к модели и ничего не отправлять
"""
import argparse
import json
import time
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
OLLAMA = "http://localhost:11434"

TYPE_RU = {"no_signal": "нет изображения", "frozen": "изображение зависло", "too_dark": "слишком темно",
           "overexposed": "засветка", "blur": "расфокус", "dirt": "загрязнение объектива",
           "droplets_frost": "капли, иней или запотевание", "low_res_stream": "поток низкого качества",
           "ir_stuck": "днём включён ночной режим", "branches": "ветки в кадре", "shift": "сдвиг ракурса",
           "stripes": "полосы-помехи", "check": "подозрительный кадр"}
STATUS_RU = {"red": "не видит", "yellow": "под вопросом", "unknown": "нет данных"}
LIGHT_RU = {"day": "день", "twilight": "сумерки", "night": "ночь"}
SOURCE_RU = {"model": "модель по кадру", "model+crisp": "модель, подтверждено проверкой чёткости", "rule": "правило проверки"}

SYSTEM = ("Ты — помощник оператора ситуационного центра «Безопасный город». Объясняешь, почему камера попала "
          "в очередь проверки. Пиши по-русски, простыми словами, 2–3 коротких предложения, без списков и заголовков. "
          "Используй ТОЛЬКО факты из запроса. Не придумывай адрес, модель камеры, подрядчика, сроки, нормативы и цифры, "
          "которых нет в запросе. Если уверенность ниже 90%, прямо скажи, что оператору стоит посмотреть кадр самому. "
          "Решение принимает оператор — не пиши, что заявка уже отправлена.")


def facts(c):
    lines = [f"Камера: {c['camera_id']} (объект {c.get('group')})",
             f"Съёмка: {c['checked_at'][:16].replace('T', ' ')}, {LIGHT_RU.get(c.get('light'), '')}, "
             f"{'на улице' if c.get('is_outdoor') else 'в помещении' if c.get('is_outdoor') is False else 'место не определено'}",
             f"Статус системы: {STATUS_RU.get(c['status'], c['status'])}"]
    if c.get("note"):
        lines.append(f"Примечание: {c['note']}")
    for d in c["defects"]:
        s = (f"Найдено: {TYPE_RU.get(d['type'], d['type'])}; сила {d['severity']} из 5; уверенность {round(d['confidence'] * 100)}%; "
             f"кто нашёл: {SOURCE_RU.get(d['source'], d['source'])}; действие: {d['action']}; "
             + ("" if d["type"] == "check" else  # «проверить глазами» — не повод сразу ехать
                f"{'можно попробовать удалённо, команда ' + d['onvif'] if d['remote_fixable'] and d.get('onvif') else 'нужен выезд или осмотр'}"))
        s = s.rstrip("; ")
        if d.get("reasons"):
            s += f"; признаки: {', '.join(d['reasons'])}"
        lines.append(s)
    return "\n".join(lines)


TASK = ("\n\nНапиши ровно три коротких предложения: 1) что не так на кадре и насколько уверена система; "
        "2) что оператору проверить глазами на кадре; 3) что сделать — действие из фактов и нужен ли выезд. "
        "Не повторяй номер камеры, дату и время — они уже на экране.")


def pick_model(want="auto", timeout=5):
    """Имя модели в Ollama: заданное или первая установленная (сначала gemma, потом qwen)."""
    tags = json.loads(urllib.request.urlopen(f"{OLLAMA}/api/tags", timeout=timeout).read())
    have = [m["name"] for m in tags.get("models", [])]
    if not have:
        raise RuntimeError("в Ollama нет ни одной модели (например: ollama pull gemma3n:e2b)")
    if want != "auto":
        if want not in have:
            raise RuntimeError(f"модели {want} нет, есть: {have}")
        return want
    return ([m for m in have if m.startswith("gemma")] or [m for m in have if m.startswith("qwen")] or have)[0]


def ask(model, prompt, timeout=120):
    # keep_alive: модель остаётся в памяти 30 минут, чтобы живые вопросы на демо не ждали загрузки
    body = json.dumps({"model": model, "system": SYSTEM, "prompt": prompt, "stream": False, "keep_alive": "30m",
                       "options": {"temperature": 0.2, "num_predict": 300}}).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())["response"].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="auto")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cams = [c for c in json.loads((DATA / "findings.json").read_text(encoding="utf-8")) if c["status"] != "green"]
    if args.limit:
        cams = cams[:args.limit]
    if args.dry_run:
        print(SYSTEM, "\n---\n", facts(cams[0]) + TASK)
        return
    try:
        args.model = pick_model(args.model)
    except Exception as e:
        raise SystemExit(f"Ollama ({OLLAMA}): {e}. Запущена ли Ollama?")
    print("модель:", args.model)

    out_path = DATA / "assistant.json"
    out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    t0 = time.time()
    for i, c in enumerate(cams, 1):
        try:
            text = ask(args.model, facts(c) + TASK)
            out[c["camera_id"]] = {"text": text, "model": args.model, "status": c["status"],
                                   "defects": [d["type"] for d in c["defects"]]}
            out_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[{i}/{len(cams)}] {c['camera_id']}: {text[:90]}…  ({time.time() - t0:.0f} с)", flush=True)
        except Exception as e:
            print(f"[{i}/{len(cams)}] {c['camera_id']}: ошибка {e}", flush=True)
    print("сохранено:", out_path)


if __name__ == "__main__":
    main()
