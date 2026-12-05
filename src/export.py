"""Выгрузка отчёта в Excel (.xlsx) — для начальства, претензий подрядчику и отчёта за месяц.

Без сторонних библиотек: .xlsx — это zip с XML, пишем его сами (openpyxl в проекте не нужен).
    python src/export.py            # -> data/exports/vidit-otchet-ГГГГ-ММ-ДД.xlsx
Сервер отдаёт тот же файл по адресу /api/export.xlsx (кнопка «Выгрузить в Excel» на сайте).

Листы: Сводка, Проблемные камеры, Заявки, Претензии подрядчику, Журнал событий, За месяц (пример — подписан как примерные данные).
"""
import datetime as dt
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT / "src"))
import report  # noqa: E402
from findings import FAULTS, OPERATOR, WHO_SHORT, recipient_of  # noqa: E402

OVERDUE_DAYS = 5            # срок устранения по заявке; заменить на срок из контракта
OPEN_STATES = {"sent", "remote", "engineer"}
STATE_RU = {"sent": "в работе у исполнителя", "remote": "в работе у исполнителя", "engineer": "в работе у исполнителя",
            "verify": "ждёт подтверждения работ", "closed": "закрыта"}
STATUS_RU = {"red": "не видит", "yellow": "под вопросом", "green": "видит", "unknown": "нет данных"}
VERDICT_RU = {"confirm": "подтвердил неисправность", "reject": "это норма (ложная тревога)", "report": "указал причину сам"}
KGD = dt.timezone(dt.timedelta(hours=2))


# ---------- минимальный писатель xlsx ----------
def _col(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def _cell(ref, v, style):
    if v is None or v == "":
        return f'<c r="{ref}" s="{style}"/>'
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return f'<c r="{ref}" s="{style}"><v>{v}</v></c>'
    txt = escape(re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(v)))
    return f'<c r="{ref}" t="inlineStr" s="{style}"><is><t xml:space="preserve">{txt}</t></is></c>'


STYLE = {"": 0, "h": 1, "n": 2, "t": 3}       # обычный (перенос строк), шапка таблицы, примечание, заголовок


def _sheet(rows, widths):
    cols = "".join(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths))
    body = []
    for r, (kind, cells) in enumerate(rows, start=1):
        body.append(f'<row r="{r}">' + "".join(_cell(f"{_col(c)}{r}", v, STYLE[kind]) for c, v in enumerate(cells)) + "</row>")
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<cols>{cols}</cols><sheetData>{"".join(body)}</sheetData></worksheet>')


STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
          '<fonts count="4"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font>'
          '<font><i/><sz val="11"/><color rgb="FF666666"/><name val="Calibri"/></font><font><b/><sz val="13"/><name val="Calibri"/></font></fonts>'
          '<fills count="3"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>'
          '<fill><patternFill patternType="solid"><fgColor rgb="FFEDEDED"/><bgColor indexed="64"/></patternFill></fill></fills>'
          '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
          '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
          '<cellXfs count="4">'
          '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>'
          '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>'
          '<xf numFmtId="0" fontId="2" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
          '<xf numFmtId="0" fontId="3" fillId="0" borderId="0" xfId="0" applyFont="1"/>'
          '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')


def workbook(sheets):
    """sheets: [(имя листа, строки [(вид, [ячейки])], ширины колонок)] -> байты .xlsx"""
    n = len(sheets)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                   '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   '<Default Extension="xml" ContentType="application/xml"/>'
                   '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
                   + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(n))
                   + '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/></Types>')
        z.writestr("_rels/.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                   + "".join(f'<sheet name="{escape(name[:31])}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, (name, _, _) in enumerate(sheets))
                   + "</sheets></workbook>")
        z.writestr("xl/_rels/workbook.xml.rels",
                   '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   + "".join(f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(n))
                   + f'<Relationship Id="rId{n + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')
        z.writestr("xl/styles.xml", STYLES)
        for i, (_, rows, widths) in enumerate(sheets):
            z.writestr(f"xl/worksheets/sheet{i + 1}.xml", _sheet(rows, widths))
    return buf.getvalue()


# ---------- данные ----------
def t(iso):
    return iso[:16].replace("T", " ") if iso else ""


def days_since(iso):
    if not iso:
        return ""
    return max(0, (dt.datetime.now(KGD) - dt.datetime.fromisoformat(iso)).days)


def who_short(w):
    return WHO_SHORT.get(recipient_of(w), w) if w else ""


def load():
    cams = report.read_json(DATA / "findings.json", [])
    v = report.read_json(DATA / "verdicts.json", {})
    return cams, v


def events(cams, v):
    ev = []
    for c in cams:
        main = c["defects"][0]["type"] if c.get("defects") else None
        if c["status"] in ("red", "yellow"):
            ev.append((c["checked_at"], c["camera_id"], "тревога", f"{STATUS_RU[c['status']]}: {FAULTS.get(main, 'требует просмотра') if main else 'требует просмотра'}"))
        elif c["status"] == "unknown":
            ev.append((c["checked_at"], c["camera_id"], "тревога", "нет данных с камеры"))
        r = v.get(c["camera_id"])
        if not r:
            continue
        ev.append((r.get("at"), c["camera_id"], "оператор", VERDICT_RU.get(r["verdict"], r["verdict"])))
        tk, cs = r.get("ticket"), r.get("case") or {}
        if tk:
            ev.append((tk.get("sent_at") or tk.get("created_at"), c["camera_id"], "заявка", f"заявка {tk['number']} отправлена: {who_short(tk.get('recipient'))}"))
            for s in cs.get("steps", []):
                if s.get("result_at"):
                    ev.append((s["result_at"], c["camera_id"], "заявка", f"{s['do']} — {'помогло' if s['status'] == 'done' else 'не помогло'}"))
            if cs.get("repeats"):
                ev.append((cs.get("seen_at") or tk.get("sent_at"), c["camera_id"], "заявка", f"камера всё ещё не видит ({cs['repeats']}) — повторную заявку не отправляли"))
            if tk.get("closed_at"):
                ev.append((tk["closed_at"], c["camera_id"], "заявка", f"заявка {tk['number']} закрыта: {tk.get('result', '')}"))
    return sorted((e for e in ev if e[0]), key=lambda e: e[0], reverse=True)


def build():
    cams, v = load()
    st = report.build_stats()
    m = report.build_month_sample(st["total"], {c["camera_id"] for c in cams})
    byid = {c["camera_id"]: c for c in cams}
    made = dt.datetime.now(KGD).strftime("%d.%m.%Y %H:%M")
    per = f"{t(st['period'][0])} — {t(st['period'][1])}" if st.get("period") else ""
    s = st["status"]
    total = st["total"]
    tk = st["tickets"]

    summary = [("t", ["vidit — камеры «Безопасного города», которые в сети, но не видят"]),
               ("n", [f"Сформирован {made}. Снимки камер: {per}."]), ("", []),
               ("h", ["Показатель", "Значение"]),
               ("", ["Камер проверено", total]), ("", ["Не видят", s.get("red", 0)]), ("", ["Под вопросом", s.get("yellow", 0)]),
               ("", ["Видят нормально", s.get("green", 0)]), ("", ["Нет данных", s.get("unknown", 0)]),
               ("", ["Исправны, %", round(s.get("green", 0) * 100 / total, 1) if total else 0]),
               ("", ["Критичных неисправностей (не показывают нужное)", st.get("critical", "")]),
               ("", ["Некритичных (показывают хуже)", st.get("noncritical", "")]), ("", []),
               ("h", ["Заявки", "Количество"]),
               ("", ["Отправлено", tk["sent"]]), ("", ["В работе", tk["open"]]), ("", ["Ждут подтверждения работ", tk["verify"]]),
               ("", ["Закрыто", tk["closed"]]), ("", ["Отмечено нормой (ложные тревоги, ушли в дообучение)", tk["normal"]]),
               ("", ["Повторов не отправлено (камера всё ещё не видит)", tk["repeats"]]), ("", []),
               ("h", ["Неисправность", "Не видит", "Под вопросом", "Всего"])]
    summary += [("", [x["fault"], x["red"], x["yellow"], x["red"] + x["yellow"]]) for x in st["by_type"]]
    summary += [("", []), ("h", ["Кому уходят заявки", "Камер"])] + [("", [x["who"], x["n"]]) for x in st["who"]]

    prob = [("h", ["Камера", "Объект", "Статус", "Неисправность", "Критично", "Основание", "Что сделать", "Кому", "Снято", "Часть выгрузки", "Решение оператора", "Заявка"])]
    for c in sorted(cams, key=lambda c: ({"red": 0, "unknown": 1, "yellow": 2}.get(c["status"], 3), -(c.get("score") or 0))):
        r = v.get(c["camera_id"]) or {}
        if c["status"] == "green" or r.get("verdict") == "reject":
            continue
        d = (c.get("defects") or [{}])[0]
        plan = d.get("plan") or []
        prob.append(("", [c["camera_id"], c.get("group", ""), STATUS_RU[c["status"]], d.get("fault") or FAULTS.get(d.get("type"), ""),
                          "да" if c.get("defects") and d.get("type") in report.CRITICAL else "нет", d.get("evidence", c.get("note") or ""),
                          d.get("action", ""), who_short(plan[0]["who"]) if plan else WHO_SHORT.get(OPERATOR, "оператор"),
                          t(c["checked_at"]), c.get("part", ""), VERDICT_RU.get(r.get("verdict"), ""),
                          (r.get("ticket") or {}).get("number", "")]))

    tickets = [("h", ["Номер", "Камера", "Объект", "Неисправность", "Кому", "Создана", "Отправлена", "Состояние", "Дней в работе", "Повторов", "Результат"])]
    claims = [("t", [f"Заявки, не устранённые дольше {OVERDUE_DAYS} дней — основание для претензии подрядчику"]),
              ("n", [f"Срок устранения {OVERDUE_DAYS} дней — заменить на срок из контракта. Сформирован {made}."]), ("", []),
              ("h", ["Номер", "Камера", "Неисправность", "Кому", "Отправлена", "Дней без устранения", "Повторных тревог (камера всё ещё не видит)", "Кадр-доказательство"])]
    n_claims = 0
    for cid, r in v.items():
        k, cs = r.get("ticket"), r.get("case") or {}
        if not k:
            continue
        state = cs.get("state")
        open_days = days_since(k.get("sent_at") or k.get("created_at")) if state != "closed" else ""
        tickets.append(("", [k["number"], cid, k.get("object", ""), k.get("fault", ""), who_short(k.get("recipient")), t(k.get("created_at")),
                             t(k.get("sent_at")), STATE_RU.get(state, state or ""), open_days, cs.get("repeats", 0), k.get("result", "")]))
        if state in OPEN_STATES and open_days != "" and open_days > OVERDUE_DAYS:
            n_claims += 1
            claims.append(("", [k["number"], cid, k.get("fault", ""), who_short(k.get("recipient")), t(k.get("sent_at")), open_days,
                                cs.get("repeats", 0), k.get("frame", "")]))
    if len(tickets) == 1:
        tickets.append(("n", ["Заявок пока нет."]))
    if not n_claims:
        claims.append(("n", ["Просроченных заявок нет."]))

    log = [("h", ["Время", "Камера", "Тип", "Событие"])] + [("", [t(a), cid, kind, text]) for a, cid, kind, text in events(cams, v)]

    mt = m["tickets"]
    month = [("t", [f"За месяц: {m['month']}"]),
             ("n", ["ПРИМЕРНЫЕ ДАННЫЕ: цифры придуманы, чтобы показать формат отчёта. Настоящие появятся, когда снимки будут приходить каждый день."]), ("", []),
             ("h", ["Показатель", "Значение"]), ("", ["Заявок отправлено", mt["sent"]]), ("", ["Устранено", mt["closed"]]),
             ("", ["В работе на конец месяца", mt["open"]]), ("", ["Среднее время до устранения, дней", mt["avg_days"]]),
             ("", [f"Заявок дольше {OVERDUE_DAYS} дней", mt["overdue"]]), ("", ["Камер ломались 3 раза и чаще", mt["repeat_cams"]]),
             ("", ["Суммарный простой камер, дней", mt["downtime_cam_days"]]), ("", []),
             ("h", ["Неисправность", "Заявок", "Дней до устранения (среднее)", "Кто устраняет"])]
    month += [("", [x["fault"], x["tickets"], x["days"], "городская служба" if x["who"] == "city" else "подрядчик"]) for x in m["by_type"]]
    month += [("", []), ("h", ["Камера", "Объект", "Что повторяется", "Раз за месяц", "Дней без картинки", "Что предлагает vidit"])]
    month += [("", [x["camera_id"], x["group"] or "", x["fault"], x["times"], x["down_days"], x["advice"]]) for x in m["problem_cams"]]
    month += [("", []), ("h", ["День", "Не видят, камер", "Под вопросом, камер"])] + [("", [d["day"], d["red"], d["yellow"]]) for d in m["days"]]

    return workbook([("Сводка", summary, [52, 14, 14, 10]),
                     ("Проблемные камеры", prob, [18, 16, 13, 34, 9, 44, 40, 22, 17, 9, 24, 20]),
                     ("Заявки", tickets, [20, 16, 22, 34, 22, 17, 17, 24, 10, 9, 44]),
                     ("Претензии подрядчику", claims, [20, 16, 34, 22, 17, 12, 18, 26]),
                     ("Журнал событий", log, [17, 18, 11, 80]),
                     ("За месяц (пример)", month, [40, 14, 22, 24, 14, 60])])


def filename():
    return f"vidit-otchet-{dt.date.today():%Y-%m-%d}.xlsx"


if __name__ == "__main__":
    out = DATA / "exports"
    out.mkdir(exist_ok=True)
    p = out / filename()
    p.write_bytes(build())
    print(f"{p.relative_to(ROOT)} — готово")
