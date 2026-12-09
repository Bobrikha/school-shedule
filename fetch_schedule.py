#!/usr/bin/env python3
"""Забирает листы «Изменение на ДД.ММ.ГГ» с sch78kras.ru, находит колонку 9Б
и пишет schedule.json для виджета KWGT. Листы на сайте — PNG, поэтому OCR."""
import json, os, re, sys, datetime as dt
import cv2, numpy as np, pytesseract, requests

SITE = "https://stime78.ru"
CLASS_RE = re.compile(os.environ.get("CLASS_RE", r"^9[Бб6]$"))
LANG = os.environ.get("OCR_LANG", "rus+eng")
OUT = os.environ.get("OUT", "schedule.json")
DEBUG = os.environ.get("DEBUG") == "1"
TITLE_RE = re.compile(r"(?:Расписание|Изменение)\s+(?:на\s+)?(\d{2})\.(\d{2})\.(\d{2,4})", re.I)
ROOM_RE = re.compile(r"\d-\d{2}")

# Звонки взяты с листа "Расписание 01.12.26" (колонка слева). Нулевой урок только по понедельникам: 08:00-08:20 (со слов пользователя).
# ВАЖНО: сверить со страницей "Расписание звонков" на stime78.ru (там картинка) и с другими днями недели.
BELLS = {0: ("08:00", "08:20"), 1: ("08:30", "09:10"), 2: ("09:20", "10:00"),
         3: ("10:20", "11:00"), 4: ("11:10", "11:50"), 5: ("12:00", "12:40"),
         6: ("12:50", "13:30"), 7: ("13:50", "14:30"), 8: ("14:40", "15:20"),
         9: ("15:30", "16:10"), 10: ("16:15", "16:55"), 11: ("17:00", "17:40"),
         12: ("17:45", "18:25")}


def log(*a):
    print(*a, file=sys.stderr)


def _groups(idx):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= 3:
            out[-1].append(i)
        else:
            out.append([i])
    return [int(np.mean(o)) for o in out]


def grid(gray):
    """Координаты вертикальных и горизонтальных линий таблицы."""
    h, w = gray.shape
    b = (gray < 128).astype(np.uint8)
    v = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 4)))
    z = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 6, 1)))
    return _groups(np.where(v.sum(axis=0) > 0)[0]), _groups(np.where(z.sum(axis=1) > 0)[0])


def up(img, k=4):
    return cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)


def _norm(t):
    return re.sub(r"[^0-9A-Za-zА-Яа-я]", "", t)


def find_column(gray, xs, ys):
    texts = []
    for c in range(len(xs) - 1):
        cell = gray[ys[0] + 4:ys[1] - 4, xs[c] + 4:xs[c + 1] - 4]
        t = pytesseract.image_to_string(up(cell, 2), lang=LANG, config="--psm 7").strip()
        t = _norm(t.replace("\n", " "))
        texts.append(t)
    if DEBUG:
        log("  headers", texts)
    for c, t in enumerate(texts):
        if CLASS_RE.match(t):
            return c
    # запасной вариант: Б не распозналась, но соседи 9А и 9В прочитаны
    for c in range(1, len(texts) - 1):
        if re.match(r"^9[Аа]$", texts[c - 1]) and re.match(r"^9[ВвB]$", texts[c + 1]):
            log("  9Б определена по соседям 9А и 9В, колонка", c)
            return c
    return None


def read_cell(gray, x0, x1, y0, y1):
    cell = gray[y0 + 3:y1 - 3, x0 + 3:x1 - 3]
    if (cell < 128).mean() < 0.01:          # пустая клетка
        return None
    big = up(cell)
    H = big.shape[0]
    top = pytesseract.image_to_string(
        big[:int(H * .42)], lang="eng",
        config="--psm 7 -c tessedit_char_whitelist=0123456789-.").strip()
    m = ROOM_RE.search(top)
    room = m.group(0) if m else None
    if not room:  # «каб.12», «Спорт зал (Д)» и т.п. — берём текст как есть
        room = pytesseract.image_to_string(big[:int(H * .42)], lang=LANG, config="--psm 7").strip() or None
    mid = big[int(H * .35):int(H * .75)]
    subj = pytesseract.image_to_string(mid, lang=LANG, config="--psm 7").strip()
    subj = ROOM_RE.sub("", subj).strip(" |.\n")
    return {"subject": subj, "room": room}


def process_image(img_bytes, force_col=None):
    gray = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    xs, ys = grid(gray)
    if len(xs) < 3 or len(ys) < 3:
        return None
    c = force_col if force_col is not None else find_column(gray, xs, ys)
    if c is None:
        return None
    lessons = []
    prev = None
    for r in range(1, len(ys) - 1):
        res = read_cell(gray, xs[c], xs[c + 1], ys[r], ys[r + 1])
        n = lesson_number(gray, xs[0], xs[1], ys[r], ys[r + 1])
        if n is None:                       # не прочитали номер: следующий после предыдущего
            n = 1 if prev is None else prev + 1
        prev = n
        if res and n in BELLS:
            lessons.append({"n": n, **res, "start": BELLS[n][0], "end": BELLS[n][1]})
    return lessons


def lesson_number(gray, x0, x1, y0, y1):
    """Номер урока из левой колонки (на понедельник там может быть строка 0)."""
    cell = gray[y0 + 3:y1 - 3, x0 + 3:x1 - 3]
    rows = np.where((cell < 128).sum(axis=1) > 0)[0]
    if len(rows) == 0:
        return None
    end = rows[0]                           # первая полоса текста = крупная цифра
    for v in rows[1:]:
        if v - end > 2:
            break
        end = v
    band = cell[max(rows[0] - 2, 0):end + 3]
    band = cv2.copyMakeBorder(up(band, 3), 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
    t = pytesseract.image_to_string(
        band, lang="eng", config="--psm 7 -c tessedit_char_whitelist=0123456789").strip()
    return int(t) if t.isdigit() and int(t) <= 12 else None


def index(found):
    """Подсказки для KWGT: byn — урок по номеру, nx[k] — ближайший урок с номером >= k (99 — нет)."""
    byn = {str(l["n"]): dict(l, sm=int(l["start"][:2]) * 60 + int(l["start"][3:]),
                             em=int(l["end"][:2]) * 60 + int(l["end"][3:])) for l in found}
    byn["99"] = {"n": 99, "subject": "", "room": "", "start": "", "end": "", "sm": 0, "em": 0}  # пустой урок: KWGT считает обе ветки if
    nums = sorted(l["n"] for l in found)
    nx = [next((n for n in nums if n >= k), 99) for k in range(14)]
    return {"byn": byn, "nx": nx, "last": nums[-1] if nums else 0}


def get_posts():
    r = requests.get(f"{SITE}/wp-json/wp/v2/posts",
                     params={"per_page": 20, "orderby": "date", "order": "desc",
                             "_fields": "link,title,content,date", "_": int(dt.datetime.now().timestamp())},
                     headers={"Cache-Control": "no-cache", "User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    return r.json()


def main():
    old = {}
    if os.path.exists(OUT):
        old = json.load(open(OUT, encoding="utf-8"))
    days = old.get("days", {})
    seen = set(old.get("seen", []))
    posts = get_posts()
    log("записей получено:", len(posts))
    for p in posts:
        title = re.sub(r"<[^>]+>", "", p["title"]["rendered"])
        m = TITLE_RE.search(title)
        log("запись:", p.get("date"), repr(title), "->", "дата найдена" if m else "НЕ расписание")
        if not m:
            continue
        d, mo, y = m.groups()
        y = "20" + y if len(y) == 2 else y
        key = f"{y}-{mo}-{d}"
        if key in days and p["link"] in seen and "99" in days[key].get("byn", {}):
            log("  пропуск (уже обработана):", key)
            continue
        found = None
        for src in re.findall(r'<img[^>]+src="([^"]+)"', p["content"]["rendered"]):
            src = re.sub(r"-\d+x\d+(\.\w+)$", r"\1", src)   # полный размер вместо превью
            data = requests.get(src, timeout=60).content
            found = process_image(data)
            if found:
                log("9Б найден:", key, src)
                break
        if found is not None:
            days[key] = {"source": p["link"], "lessons": found, **index(found)}
            seen.add(p["link"])
        else:
            log("9Б НЕ найден в", p["link"])
    cutoff = (dt.date.today() - dt.timedelta(days=10)).isoformat()
    days = {k: v for k, v in days.items() if k >= cutoff}
    json.dump({"class": "9Б", "updated": dt.datetime.now(dt.timezone.utc).isoformat(),
               "bells": {str(k): v for k, v in BELLS.items()},
               "days": dict(sorted(days.items())), "seen": sorted(seen)[-30:]},
              open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
         
