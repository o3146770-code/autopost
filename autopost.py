"""
Telegram kanal uchun avtomatik post pipeline.
Kalitsiz ishlaydi (faqat Telegram bot tokeni kerak).

1-agent: rubrika bo'yicha internetdan mavzu topadi (Google News RSS)
2-agent: post yozadi (style.md dagi uslubda)
3-agent: rasm yaratadi (Pollinations.ai, kalitsiz)
4-agent: audio qiladi (edge-tts, o'zbekcha ovoz, kalitsiz)
5-agent: sifat nazorati
6-agent: kanalga chiqaradi (Telegram bot)

Ixtiyoriy: GEMINI_API_KEY berilsa, matn uchun Gemini ishlatiladi.
"""
import asyncio
import datetime
import html
import json
import os
import random
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET

import requests

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "out")
HISTORY_FILE = os.path.join(BASE, "history.json")
os.makedirs(OUT, exist_ok=True)

TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
CHANNEL = os.environ.get("CHANNEL_ID", "")
RUBRIC = os.environ.get("RUBRIC", "Claude maslahatlar")
SEARCH_QUERIES = os.environ.get(
    "SEARCH_QUERIES", "Claude AI tips;Anthropic Claude;Claude prompt engineering"
).split(";")
TTS_VOICE = os.environ.get("TTS_VOICE", "uz-UZ-MadinaNeural")  # yoki uz-UZ-SardorNeural
GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODELS = [m for m in [os.environ.get("GEMINI_MODEL", ""), "gemini-flash-latest",
                              "gemini-flash-lite-latest", "gemini-2.5-flash",
                              "gemini-2.5-flash-lite"] if m]
_DISCOVERED = []


def gemini_models():
    """Mavjud Gemini 'flash' modellarini Google'dan so'rab, ro'yxatga qo'shadi."""
    if not _DISCOVERED:
        found = []
        try:
            r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                             params={"key": GEMINI_KEY, "pageSize": 200}, timeout=30)
            for m in r.json().get("models", []):
                name = m.get("name", "").replace("models/", "")
                if ("flash" in name and "generateContent" in m.get("supportedGenerationMethods", [])
                        and not any(x in name for x in ("image", "tts", "audio", "live", "exp", "preview"))):
                    found.append(name)
        except Exception as e:
            print(f"  Modellar ro'yxatini olib bo'lmadi: {e}")
        found.sort(reverse=True)  # yangiroq versiyalar oldinda
        _DISCOVERED.extend(dict.fromkeys(GEMINI_MODELS + found))
        print("  Gemini modellari:", ", ".join(_DISCOVERED[:6]))
    return _DISCOVERED
DRY_RUN = os.environ.get("DRY_RUN") == "1"  # 1 bo'lsa kanalga yubormaydi
ADMIN = os.environ.get("ADMIN_CHAT_ID", "").strip()  # tasdiqlash uchun sizning ID
WAIT_MIN = float(os.environ.get("APPROVE_WAIT_MIN", "1") or 1)  # javob kutish (daqiqa)
MAX_REDO = int(os.environ.get("MAX_REDO", "5") or 5)
ENABLE_AUDIO = os.environ.get("ENABLE_AUDIO", "0") == "1"  # ovozli xabar (hozir o'chiq)
MODE = (os.environ.get("MODE", "") or "claude").strip()  # claude | hourly | cycle | poll | auction
STATE_FILE = os.path.join(BASE, "state.json")


def read_file(name):
    with open(os.path.join(BASE, name), encoding="utf-8") as f:
        return f.read()


STYLE = read_file("style.md")
STYLE_KIND = "claude"

# Soatlik postlar uchun sohalar (navbat bilan almashadi)
CATEGORIES = [
    {"name": "Mashinalar", "queries": ["new supercar", "BMW M", "Porsche", "electric car"]},
    {"name": "Futbol va sport", "queries": ["football transfer", "Champions League", "Messi Ronaldo"]},
    {"name": "Texnologiya va AI", "queries": ["AI news", "smartphone launch", "new gadget"]},
    {"name": "Qiziqarli faktlar", "queries": ["amazing science facts", "space discovery", "history facts"]},
    {"name": "Claude maslahatlar", "claude": True},
]


# ---------------- Yordamchi funksiyalar ----------------
def llm(prompt, system="", retries=3, search=False):
    """Matn modeli. Gemini kaliti bo'lsa Gemini, bo'lmasa kalitsiz Pollinations."""
    for i in range(retries):
        try:
            if GEMINI_KEY:
                body = {"contents": [{"parts": [{"text": prompt}]}]}
                if system:
                    body["systemInstruction"] = {"parts": [{"text": system}]}
                if search:
                    body["tools"] = [{"google_search": {}}]
                last_err = ""
                for model in gemini_models():
                    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
                           f"{model}:generateContent?key={GEMINI_KEY}")
                    r = requests.post(url, json=body, timeout=120)
                    if r.status_code in (404, 429, 500, 503):
                        why = {404: "topilmadi", 429: "limiti tugagan"}.get(r.status_code, "band")
                        print(f"  Gemini {model} {why} ({r.status_code}), keyingi modelni sinayman")
                        last_err = f"{model}: {r.status_code}"
                        continue
                    if r.status_code != 200 and search:
                        print(f"  Google qidiruvi ishlamadi ({r.status_code}), qidiruvsiz davom etaman")
                        search = False
                        body.pop("tools", None)
                        r = requests.post(url, json=body, timeout=120)
                    if r.status_code != 200:
                        raise RuntimeError(f"Gemini {r.status_code}: {r.text[:300]}")
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    return "".join(p.get("text", "") for p in parts).strip()
                raise RuntimeError(f"Birorta Gemini modeli ishlamadi ({last_err})")
            r = requests.post(
                "https://text.pollinations.ai/openai",
                json={"model": "openai", "messages": [
                    {"role": "system", "content": system or "You are a helpful assistant."},
                    {"role": "user", "content": prompt}]},
                timeout=120,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"  LLM xato ({i + 1}/{retries}): {e}")
            time.sleep(15 * (i + 1))
    raise RuntimeError("Matn modeli javob bermadi")


def llm_json(prompt, system="", search=False):
    for _ in range(3):
        text = llm(prompt + "\n\nFaqat toza JSON qaytar, boshqa hech narsa yozma.", system,
                   search=search)
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        print("  JSON o'qilmadi, qayta so'rayapman...")
    raise RuntimeError("Model JSON qaytarmadi")


def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    return []


def save_history(history):
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history[-600:], f, ensure_ascii=False, indent=2)


def to_telegram_html(text):
    """**qalin** va __kursiv__ ni Telegram HTML ga o'giradi, qolganini xavfsiz qiladi."""
    t = html.escape(text, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t, flags=re.S)
    t = re.sub(r"__(.+?)__", r"<i>\1</i>", t, flags=re.S)
    return t


CYR2LAT = str.maketrans("аеосрхуткмнвАЕОСРХУТКМНВ", "aeosrxutkmnvAEOSRXUTKMNV")


def fix_cyrillic(text):
    """Lotin so'z ichiga adashib tushgan kirill harflarini lotinga almashtiradi."""
    return re.sub(r"\w+", lambda m: m.group(0).translate(CYR2LAT)
                  if re.search(r"[a-zA-Z]", m.group(0)) else m.group(0), text)


def plain(text):
    return re.sub(r"\*\*|__", "", text)


# ---------------- 1-agent: mavzu izlash ----------------
def fetch_news(query, n=10):
    url = "https://news.google.com/rss/search?" + urllib.parse.urlencode(
        {"q": query + " when:14d", "hl": "en-US", "gl": "US", "ceid": "US:en"})
    r = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    return [{"title": it.findtext("title"), "link": it.findtext("link")}
            for it in root.iter("item")][:n]


def agent1_topic(history):
    print("1-agent: mavzu izlayapman...")
    news = []
    for q in SEARCH_QUERIES:
        try:
            news += fetch_news(q.strip())
        except Exception as e:
            print(f"  RSS xato ({q}): {e}")
    headlines = "\n".join(f"- {n['title']}" for n in news[:30]) or "(yangilik topilmadi)"
    past = "\n".join(f"- {h['topic']}" for h in history[-40:]) or "(hali yo'q)"
    data = llm_json(f"""Rubrika: "{RUBRIC}".

Internetdagi so'nggi yangiliklar sarlavhalari:
{headlines}

Oldin yozilgan mavzular (bularni TAKRORLAMA):
{past}

Shu rubrika uchun o'quvchiga amaliy foyda beradigan BITTA aniq mavzu tanla.
Yangiliklardan ilhom ol, lekin mavzu "qanday qilib yaxshiroq foydalanish" haqida bo'lsin.
JSON: {{"topic": "mavzu o'zbekcha", "angle": "qaysi jihatdan yoritish", "headline_used": "foydalanilgan sarlavha yoki bo'sh"}}""")
    print(f"  Mavzu: {data['topic']}")
    return data


def agent1_category_topic(history, category):
    print(f"1-agent: '{category['name']}' bo'yicha mavzu izlayapman...")
    news = []
    for q in category["queries"]:
        try:
            news += fetch_news(q, n=6)
        except Exception as e:
            print(f"  RSS xato ({q}): {e}")
    headlines = "\n".join(f"- {n['title']}" for n in news[:25]) or "(yangilik topilmadi)"
    past = "\n".join(f"- {h['topic']}" for h in history[-80:]) or "(hali yo'q)"
    data = llm_json(f"""Telegram kanal uchun "{category['name']}" sohasida BITTA qiziqarli post mavzusini tanla.

So'nggi yangiliklar (ilhom uchun):
{headlines}

Oldin yozilgan mavzular (TAKRORLAMA):
{past}

Mavzu aniq va jozibali bo'lsin (masalan: "BMW M4 CSL G82", "Lionel Messi rekordlari").
JSON: {{"topic": "mavzu o'zbekcha", "angle": "post nimani yoritadi"}}""")
    print(f"  Mavzu: {data['topic']}")
    return data


# ---------------- 2-agent: post yozish ----------------
def agent2_write(topic, feedback=""):
    print("2-agent: post yozayapman...")
    extra = f"\n\nOldingi variantdagi kamchiliklar, ularni tuzat:\n{feedback}" if feedback else ""
    data = llm_json(f"""Mavzu: {topic['topic']}
Yoritish jihati: {topic['angle']}

Quyidagi USLUB va FORMAT talablariga qat'iy amal qilib Telegram post yoz:
{STYLE}{extra}

JSON:
{{"post": "tayyor post matni",
  "audio_text": "post asosida ovoz bilan o'qish uchun matn: emoji, heshteg, havolasiz, tabiiy gapiriladigan tilda",
  "image_prompt": "post uchun rasm tavsifi INGLIZ tilida, matnsiz, 1-2 jumla. Haqiqiy odamlarning yuzini tasvirlama: odam haqida bo'lsa, ramziy sahna chiz (stadion, to'p, forma, kubok va h.k.)"}}""",
        system="Sen tajribali o'zbek tilidagi Telegram kanal muallifisan. Faqat to'g'ri, tekshirilgan ma'lumot yozasan.",
        search=(STYLE_KIND == "general"))
    return data


# ---------------- 3-agent: rasm ----------------
IMAGE_STYLE = os.environ.get("IMAGE_STYLE") or (
    "cinematic realistic photo, dramatic lighting, high detail, no text, no letters, no faces of real people"
    if MODE in ("auction", "cycle", "hourly") else
    "modern minimalist flat illustration, warm orange and beige palette, clean, no text, no letters")


def agent3_image(image_prompt):
    print("3-agent: rasm yaratayapman...")
    prompt = f"{image_prompt}, {IMAGE_STYLE}"
    path = os.path.join(OUT, "image.jpg")
    for i in range(3):
        try:
            url = ("https://image.pollinations.ai/prompt/" + urllib.parse.quote(prompt)
                   + f"?width=1280&height=720&nologo=true&seed={random.randint(1, 999999)}")
            r = requests.get(url, timeout=180)
            r.raise_for_status()
            if r.headers.get("content-type", "").startswith("image") and len(r.content) > 10_000:
                with open(path, "wb") as f:
                    f.write(r.content)
                return path
            print("  Rasm o'rniga boshqa javob keldi")
        except Exception as e:
            print(f"  Rasm xato ({i + 1}/3): {e}")
        time.sleep(20)
    return None  # rasmsiz ham post chiqadi


# ---------------- 4-agent: audio ----------------
def agent4_audio(text):
    if not ENABLE_AUDIO:
        return None
    print("4-agent: audio yaratayapman...")
    try:
        import edge_tts
        mp3 = os.path.join(OUT, "audio.mp3")
        asyncio.run(edge_tts.Communicate(text, TTS_VOICE).save(mp3))
        ogg = os.path.join(OUT, "audio.ogg")
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp3,
                            "-c:a", "libopus", "-b:a", "48k", ogg], check=True)
            return ogg
        except Exception:
            return mp3
    except Exception as e:
        print(f"  Audio xato: {e}")
        return None


# ---------------- 5-agent: sifat nazorati ----------------
MAX_LEN = int(os.environ.get("MAX_LEN", "1024"))  # rasm ostiga sig'ishi uchun (limit 1024)


def rule_check(post):
    issues = []
    n = len(plain(post))
    if n > MAX_LEN:
        issues.append(f"Post juda uzun: {n} belgi, ko'pi bilan {MAX_LEN} bo'lsin.")
    if n < 300:
        issues.append(f"Post juda qisqa: {n} belgi.")
    if re.search(r"[а-яА-Я]", post):
        issues.append("Kirill harflari bor, faqat lotin yozuvida yoz.")
    if "#" not in post:
        issues.append("Heshteg yo'q.")
    return issues


def agent5_qc(topic, draft):
    print("5-agent: sifat nazorati...")
    for attempt in range(2):
        draft["post"] = fix_cyrillic(draft["post"])
        issues = rule_check(draft["post"])
        review = llm_json(f"""Quyidagi Telegram postni muharrir sifatida tekshir.
Mavzu: {topic['topic']}

POST:
{draft['post']}

USLUB TALABLARI:
{STYLE}

Tekshir: imlo va grammatika (o'zbek lotin), faktlar to'g'riligi (noto'g'ri yoki to'qilgan
ma'lumot, raqam, sana yo'qmi), foydaliligi, uslubga mosligi.
"issues" ga FAQAT tuzatilishi shart bo'lgan jiddiy kamchiliklarni yoz, maqtov yoki
"mos" degan izohlarni yozma. Belgilar sonini sanama, uni dastur o'zi tekshiradi.
JSON: {{"score": 1-10, "issues": ["jiddiy kamchiliklar"]}}""",
            system="Sen adolatli muharrirsan. Kichik uslubiy didga oid narsalarni kamchilik deb hisoblama.")
        score = int(review.get("score", 0) or 0)
        if score < 7:
            issues += review.get("issues", [])
        print(f"  Urinish {attempt + 1}: ball {score}, kamchiliklar: {len(issues)}")
        for i in issues:
            print(f"    - {i}")
        if not issues:
            return draft, True
        if attempt < 1:
            draft = agent2_write(topic, feedback="\n".join(f"- {i}" for i in issues))
    print("  Sifat nazoratidan to'liq o'tmadi.")
    return draft, False


# ---------------- 6-agent: kanalga chiqarish ----------------
def tg(method, data=None, files=None):
    r = requests.post(f"https://api.telegram.org/bot{TOKEN}/{method}",
                      data=data, files=files, timeout=120)
    res = r.json()
    if not res.get("ok"):
        raise RuntimeError(f"Telegram xato ({method}): {res}")
    return res


def send_text_with_fallback(method, data, files, text_key, raw_text):
    try:
        return tg(method, {**data, text_key: to_telegram_html(raw_text), "parse_mode": "HTML"}, files)
    except RuntimeError as e:
        if "parse" not in str(e).lower():
            raise
        if files:
            for f in files.values():
                f.seek(0)
        return tg(method, {**data, text_key: plain(raw_text)}, files)


def agent6_publish(post, image, audio, chat=None):
    chat = chat or CHANNEL
    print(f"6-agent: yuborayapman -> {chat}")
    if DRY_RUN:
        print("  DRY_RUN: yuborilmadi.\n" + post)
        return
    base = {"chat_id": chat}
    if image and len(plain(post)) <= 1024:
        with open(image, "rb") as f:
            send_text_with_fallback("sendPhoto", base, {"photo": f}, "caption", post)
    else:
        if image:
            with open(image, "rb") as f:
                tg("sendPhoto", base, {"photo": f})
        send_text_with_fallback("sendMessage", {**base, "disable_web_page_preview": True},
                                None, "text", post)
    if audio:
        with open(audio, "rb") as f:
            if audio.endswith(".ogg"):
                tg("sendVoice", base, {"voice": f})
            else:
                tg("sendAudio", {**base, "title": RUBRIC}, {"audio": f})
    print("  Yuborildi ✅")


# ---------------- Admin tasdiqlashi ----------------
def keyboard():
    return json.dumps({"inline_keyboard": [[
        {"text": "🔄 Qayta qilish", "callback_data": "redo"},
        {"text": "🚀 Hozir joylash", "callback_data": "now"}]]})


def updates_offset():
    res = tg("getUpdates", {"offset": -1, "timeout": 0})["result"]
    return res[-1]["update_id"] + 1 if res else 0


def set_status(msg_id, text):
    try:
        tg("editMessageText", {"chat_id": ADMIN, "message_id": msg_id, "text": text})
    except Exception as e:
        print(f"  Holatni yangilab bo'lmadi: {e}")


def wait_decision(msg_id, offset, minutes):
    """Admin tugma bosishini kutadi. 'now', 'redo' yoki 'timeout' qaytaradi."""
    deadline = time.time() + minutes * 60
    while True:
        left = int(deadline - time.time())
        if left <= 0:
            return "timeout"
        res = tg("getUpdates", {"offset": offset, "timeout": min(left, 25),
                                "allowed_updates": json.dumps(["callback_query"])})["result"]
        for u in res:
            offset = u["update_id"] + 1
            cq = u.get("callback_query")
            if not cq:
                continue
            fresh = (str(cq["from"]["id"]) == ADMIN
                     and cq.get("message", {}).get("message_id") == msg_id)
            tg("answerCallbackQuery", {"callback_query_id": cq["id"],
                                       "text": "Qabul qilindi" if fresh else "Bu post eskirgan"})
            if fresh and cq.get("data") in ("now", "redo"):
                tg("getUpdates", {"offset": offset, "timeout": 0})  # bosilganini tasdiqlash
                return cq["data"]


# ---------------- Auksion (so'rovnoma) ----------------
POLL_QUERIES = os.environ.get(
    "POLL_QUERIES",
    "new supercar;BMW M;football transfer;Champions League;Messi;Ronaldo;"
    "AI news;smartphone launch;space discovery;amazing science facts").split(";")


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def run_poll(history):
    """12:00 — kanalga 5 ta mavzudan iborat so'rovnoma qo'yadi."""
    print("Auksion: 5 ta mavzu tanlayapman...")
    news = []
    for q in random.sample(POLL_QUERIES, min(6, len(POLL_QUERIES))):
        try:
            news += fetch_news(q.strip(), n=5)
        except Exception as e:
            print(f"  RSS xato ({q}): {e}")
    headlines = "\n".join(f"- {n['title']}" for n in news) or "(yangilik topilmadi)"
    past = "\n".join(f"- {h['topic']}" for h in history[-60:]) or "(hali yo'q)"
    data = llm_json(f"""Telegram kanal uchun kunlik "auksion" so'rovnomasiga 5 ta mavzu tanla.
Obunachilar ovoz beradi, g'olib mavzu bo'yicha post yoziladi.

Sohalar: mashinalar, futbol va sport, texnologiya va AI, qiziqarli faktlar va boshqa
qiziqarli mavzular. 5 ta mavzu HAR XIL sohadan bo'lsin.
Masalan: "Lionel Messi", "BMW M4 CSL G82" kabi aniq va jozibali mavzular.

So'nggi yangiliklar (ilhom uchun):
{headlines}

Oldin bo'lgan mavzular (TAKRORLAMA):
{past}

Har bir mavzu nomi o'zbekcha (lotin), boshida bitta mos emoji, 60 belgidan qisqa.
JSON: {{"topics": [{{"title": "🏎 BMW M4 CSL G82", "angle": "post nimani yoritadi"}}, ...5 ta]}}""",
        system="Sen kanal muharririsan va auditoriyani qiziqtiradigan mavzularni yaxshi bilasan.")
    topics = [t for t in data["topics"] if t.get("title")][:5]
    if len(topics) < 2:
        raise SystemExit("Mavzular yetarli emas")
    for t in topics:
        t["title"] = fix_cyrillic(t["title"])[:100]
        print(f"  - {t['title']}")
    if DRY_RUN:
        return
    res = tg("sendPoll", {
        "chat_id": CHANNEL,
        "question": "🗳 Auksion! Qaysi mavzuda post chiqsin?\nNatija 12 soatdan keyin — g'olib mavzu e'lon qilinadi 🏆",
        "options": json.dumps([{"text": t["title"]} for t in topics], ensure_ascii=False),
        "is_anonymous": "true",
    })
    save_state({"poll_message_id": res["result"]["message_id"], "topics": topics,
                "date": datetime.date.today().isoformat()})
    print("  So'rovnoma kanalga qo'yildi ✅")


def close_poll():
    """00:00 — so'rovnomani yopadi va g'olib mavzuni qaytaradi."""
    state = load_state()
    if not state.get("poll_message_id"):
        raise SystemExit("Ochiq so'rovnoma topilmadi (state.json bo'sh).")
    print("Auksion: so'rovnomani yopayapman...")
    poll = tg("stopPoll", {"chat_id": CHANNEL,
                           "message_id": state["poll_message_id"]})["result"]
    votes = [o["voter_count"] for o in poll["options"]]
    print("  Ovozlar:", votes)
    best = max(votes)
    winner_i = random.choice([i for i, v in enumerate(votes) if v == best])
    topic = state["topics"][winner_i]
    save_state({})
    print(f"  G'olib: {topic['title']} ({best} ovoz)")
    return {"topic": topic["title"], "angle": topic.get("angle", "")}, best


# ---------------- Asosiy jarayon ----------------
def build(topic):
    draft = agent2_write(topic)
    image = agent3_image(draft["image_prompt"])
    draft, passed = agent5_qc(topic, draft)
    audio = agent4_audio(draft["audio_text"])
    return draft, passed, image, audio


def produce_and_publish(topic, header=""):
    """Post tayyorlaydi, admin tasdig'iga yuboradi va kanalga chiqaradi. True = chiqdi."""
    strict = os.environ.get("STRICT_QC", "1") == "1"
    redo = 0
    while True:
        draft, passed, image, audio = build(topic)
        post = header + draft["post"]

        if not ADMIN or DRY_RUN:  # tasdiqlashsiz rejim
            if not passed and strict:
                raise SystemExit("Post sifat nazoratidan o'tmadi, chiqarilmadi.")
            agent6_publish(post, image, audio)
            return True

        offset = updates_offset()
        agent6_publish(post, image, audio, chat=ADMIN)
        if passed or not strict:
            note = f"👆 Post tayyor. {WAIT_MIN:g} daqiqadan keyin kanalga avtomatik joylanadi."
        else:
            note = ("⚠️ Post sifat nazoratidan to'liq o'tmadi, shuning uchun avtomatik joylanmaydi.\n"
                    "Baribir chiqarish uchun «Hozir joylash» ni bosing.")
        msg_id = tg("sendMessage", {"chat_id": ADMIN, "text": note,
                                    "reply_markup": keyboard()})["result"]["message_id"]
        print("  Admin javobini kutayapman...")
        decision = wait_decision(msg_id, offset, WAIT_MIN)
        print(f"  Javob: {decision}")

        if decision == "redo":
            if redo >= MAX_REDO:
                set_status(msg_id, f"⛔ {MAX_REDO} martadan ko'p qayta qilib bo'lmaydi. Post bekor qilindi.")
                return False
            redo += 1
            set_status(msg_id, "🔄 Qayta tayyorlanmoqda...")
            continue
        if decision == "now" or (decision == "timeout" and (passed or not strict)):
            agent6_publish(post, image, audio)
            set_status(msg_id, "✅ Kanalga joylandi")
            return True
        set_status(msg_id, "⛔ Javob bo'lmadi va post sifat nazoratidan o'tmagani uchun joylanmadi.")
        return False


def tashkent_now():
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None) + datetime.timedelta(hours=5)


def remember(history, topic, kind):
    history.append({"date": tashkent_now().strftime("%Y-%m-%d %H:%M"),
                    "topic": topic["topic"], "kind": kind})
    save_history(history)


def main():
    global STYLE, STYLE_KIND
    if not DRY_RUN and (not TOKEN or not CHANNEL):
        raise SystemExit("TELEGRAM_BOT_TOKEN va CHANNEL_ID berilmagan")
    print("Rejim:", MODE)
    print("Matn modeli:", "Gemini ✅" if GEMINI_KEY else "Pollinations (GEMINI_API_KEY topilmadi!)")
    print("Tasdiqlash:", f"bor, {WAIT_MIN:g} daqiqa kutiladi" if ADMIN else "yo'q (ADMIN_CHAT_ID berilmagan)")
    history = load_history()

    if MODE == "poll":
        run_poll(history)
        return

    if MODE in ("auction", "cycle"):
        # 1) ochiq so'rovnomani yopib, g'olib postni chiqarish
        if load_state().get("poll_message_id"):
            STYLE, STYLE_KIND = read_file("style_auksion.md"), "general"
            topic, votes = close_poll()
            header = f"🏆 **Auksion g'olibi** — {votes} ta ovoz\n\n"
            if produce_and_publish(topic, header):
                remember(history, topic, "auction")
        elif MODE == "auction":
            raise SystemExit("Ochiq so'rovnoma topilmadi.")
        # 2) cycle rejimida darhol yangi so'rovnoma ochish
        if MODE == "cycle":
            run_poll(history)
        return

    if MODE == "hourly":
        hour = tashkent_now().hour
        category = CATEGORIES[hour % len(CATEGORIES)]
        print(f"Soat {hour}:00 — soha: {category['name']}")
        if category.get("claude"):
            topic = agent1_topic(history)
        else:
            STYLE, STYLE_KIND = read_file("style_auksion.md"), "general"
            topic = agent1_category_topic(history, category)
    else:  # claude
        topic = agent1_topic(history)

    if produce_and_publish(topic):
        remember(history, topic, MODE)


if __name__ == "__main__":
    main()
