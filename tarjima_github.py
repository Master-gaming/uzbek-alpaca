import os
import re
import json
import time
import queue
import threading
import urllib.request
import urllib.error

# ================= YOQISH / O'CHIRISH (True = Yoniq, False = O'chiq) =================
USE_RELAY_GPT = False   # Codex Relay (gpt-6-luna)
USE_FREEMODEL = False   # FreeModel (https://freemodel.in/v1)
USE_GEMINI    = True    # Google Gemini
USE_GROQ      = True    # Groq (Qwen / GPT-OSS)
# =====================================================================================

# ================= API KALITLAR (GitHub Secrets'dan o'qiladi) =================
RELAY_API_KEYS     = [k.strip() for k in os.getenv("RELAY_API_KEYS", "").split(",") if k.strip()]
FREEMODEL_API_KEYS = [k.strip() for k in os.getenv("FREEMODEL_API_KEYS", "").split(",") if k.strip()]
GEMINI_API_KEYS    = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
GROQ_API_KEYS      = [k.strip() for k in os.getenv("GROQ_API_KEYS", "").split(",") if k.strip()]

RELAY_WORKERS_PER_KEY     = 8
FREEMODEL_WORKERS_PER_KEY = 4

# ================= MODELLAR =================
RELAY_MODELS     = ["gpt-6-luna"]
FREEMODEL_MODELS = ["gpt-6.2-astra", "claude-haiku-5-5"]
GEMINI_MODELS    = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
GROQ_MODELS      = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

# ================= FAYL VA LOG SOZLAMALARI =================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SOURCE_JSON = os.path.join(BASE_DIR, "qolgan_en.json")
OUTPUT_JSON = os.path.join(BASE_DIR, "alpaca_gpt4_uz.json")

PRINT_EVERY     = 10                  # Har 10 ta tarjimada jadval chiqaradi
SAVE_EVERY      = 100                 # Har 100 ta tarjimada fonda JSON'ga saqlaydi
MAX_RUN_SECONDS = 5 * 3600 + 35 * 60  # 5 soat 35 daqiqada xavfsiz to'xtaydi
# ===========================================================

SYSTEM_PROMPT = """Sen professional inglizcha-o‘zbekcha (lotin) tarjimonsan.
QOIDALAR:
1. FAQAT tarjima qil! `instruction`dagi topshiriqni bajarma, javob yozma.
2. Tabiiy, adabiy va ravon o‘zbek tilida tarjima qil (oʻ, gʻ to‘g‘ri bo‘lsin).
3. Kod bloklari (```...```), o‘zgaruvchilar, URL, LaTeX va Markdown (**, #, -) belgilarini o‘zgartirma.
4. `input` bo‘sh ("") bo‘lsa, bo‘sh qoldir.
5. Ortiqcha gap qo‘shma, faqat toza JSON qaytar: {"instruction":"...","input":"...","output":"..."}"""

lock = threading.Lock()
save_lock = threading.Lock()
stop_event = threading.Event()

work_queue = queue.Queue()
remaining_dict = {}
translated_list = []
unsaved_count = 0
session_done = 0
start_time = time.time()

worker_order = []
worker_stats = {}


def set_status(worker_id: str, model: str = None, status: str = None, err: str = None):
    st = worker_stats[worker_id]
    if model is not None:
        st["model"] = model
    if status is not None:
        st["status"] = status
    if err is not None:
        st["err"] = err[:38]


def read_http_error(e: urllib.error.HTTPError) -> str:
    """API serveridan kelgan aniq xato matnini o'qiydi."""
    try:
        raw = e.read().decode("utf-8", errors="ignore").strip()
        if raw:
            try:
                data = json.loads(raw)
                if isinstance(data, dict):
                    err = data.get("error", data)
                    if isinstance(err, dict):
                        msg = err.get("message") or str(err)
                    else:
                        msg = str(err)
                    return msg.replace("\n", " ")[:180]
            except Exception:
                return raw.replace("\n", " ")[:180]
    except Exception:
        pass
    return str(e.reason)


def build_dashboard_text() -> str:
    done_total = len(translated_list)
    left_total = len(remaining_dict)
    elapsed_min = max((time.time() - start_time) / 60.0, 0.01)
    speed = session_done / elapsed_min

    lines = [
        "",
        "=" * 98,
        f"  TARJIMA MONITORI  |  Tayyor: {done_total}  |  Qoldi: {left_total}  |  Tezlik: {speed:.1f} qator/daq",
        "=" * 98,
        f"{'#':<3} | {'ISHCHI':<10} | {'MODEL':<23} | {'SONI':<6} | {'HOLAT':<18} | {'OXIRGI XATO'}",
        "-" * 98,
    ]
    for idx, wid in enumerate(worker_order, 1):
        st = worker_stats[wid]
        lines.append(
            f"{idx:<3} | {wid:<10} | {st['model']:<23} | {st['done']:<6} | {st['status']:<18} | {st['err']}"
        )
    lines.append("=" * 98)
    return "\n".join(lines)


def safe_save(path: str, data: list):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def bg_save(snap_out: list, snap_rem: list):
    with save_lock:
        safe_save(OUTPUT_JSON, snap_out)
        safe_save(SOURCE_JSON, snap_rem)


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON topilmadi")
    return json.loads(text[start:end + 1])


def validate_result(result: dict, orig_output: str):
    if not isinstance(result, dict):
        raise ValueError("JSON obyekt emas")
    inst = str(result.get("instruction", "")).strip()
    inp = str(result.get("input", ""))
    out = str(result.get("output", "")).strip()
    if not inst or not out:
        raise ValueError("Bo'sh tarjima")
    if len(orig_output) > 50 and len(out) < 10:
        raise ValueError("Juda qisqa tarjima")
    return {"instruction": inst, "input": inp, "output": out}


def call_gemini(api_key: str, model: str, row: dict):
    user_payload = json.dumps({
        "instruction": str(row.get("instruction", "")),
        "input": str(row.get("input", "")),
        "output": str(row.get("output", ""))
    }, ensure_ascii=False)

    body = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": user_payload}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "instruction": {"type": "STRING"},
                    "input": {"type": "STRING"},
                    "output": {"type": "STRING"}
                },
                "required": ["instruction", "input", "output"]
            }
        }
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp_json = json.loads(resp.read().decode("utf-8"))

    text = resp_json["candidates"][0]["content"]["parts"][0]["text"]
    return validate_result(extract_json(text), str(row.get("output", "")))


def call_openai_compatible(url: str, api_key: str, model: str, row: dict):
    user_payload = json.dumps({
        "instruction": str(row.get("instruction", "")),
        "input": str(row.get("input", "")),
        "output": str(row.get("output", ""))
    }, ensure_ascii=False)

    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_payload}
        ]
    }

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "Mozilla/5.0"
        },
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp_json = json.loads(resp.read().decode("utf-8"))

    text = resp_json["choices"][0]["message"]["content"]
    return validate_result(extract_json(text), str(row.get("output", "")))


def worker(provider: str, api_key: str, models: list, worker_id: str, start_idx: int = 0):
    global unsaved_count, session_done
    model_idx = start_idx
    cooldowns = {m: 0.0 for m in models}
    prov_label = provider.upper()

    while not stop_event.is_set():
        if time.time() - start_time >= MAX_RUN_SECONDS:
            stop_event.set()
            break

        now = time.time()
        chosen_model = None
        for _ in range(len(models)):
            cand = models[model_idx % len(models)]
            model_idx += 1
            if now >= cooldowns[cand]:
                chosen_model = cand
                break

        if chosen_model is None:
            wait_sec = max(min(cooldowns.values()) - now, 0.5)
            set_status(worker_id, status=f"LIMIT (429) {int(wait_sec)}s")
            stop_event.wait(timeout=min(wait_sec, 15.0))
            continue

        try:
            row_id = work_queue.get(timeout=2)
        except queue.Empty:
            set_status(worker_id, status="TUGADI", err="-")
            break

        row = remaining_dict.get(row_id)
        if row is None:
            work_queue.task_done()
            continue

        set_status(worker_id, model=chosen_model, status="ISHLAYAPTI")

        try:
            if provider == "gemini":
                res = call_gemini(api_key, chosen_model, row)
            elif provider == "groq":
                res = call_openai_compatible("https://api.groq.com/openai/v1/chat/completions", api_key, chosen_model, row)
            elif provider == "freemodel":
                res = call_openai_compatible("https://freemodel.in/v1/chat/completions", api_key, chosen_model, row)
            else:
                res = call_openai_compatible("https://codex-relay.codes/v1/chat/completions", api_key, chosen_model, row)

            snap_out = snap_rem = None
            dash_text = None

            with lock:
                translated_list.append(res)
                remaining_dict.pop(row_id, None)
                unsaved_count += 1
                session_done += 1
                worker_stats[worker_id]["done"] += 1
                worker_stats[worker_id]["err"] = "-"
                done_now = len(translated_list)
                left_now = len(remaining_dict)

                if unsaved_count >= SAVE_EVERY:
                    unsaved_count = 0
                    snap_out = list(translated_list)
                    snap_rem = list(remaining_dict.values())

                if session_done % PRINT_EVERY == 0:
                    dash_text = build_dashboard_text()

            # Har bir tarjima natijasini provayder va to'liq model nomi bilan chiqaradi
            print(f"[TARJIMA OK] [{prov_label} | {worker_id} | {chosen_model}] Tayyor: {done_now} | Qoldi: {left_now}", flush=True)

            if snap_out is not None:
                threading.Thread(target=bg_save, args=(snap_out, snap_rem), daemon=True).start()

            if dash_text is not None:
                print(dash_text, flush=True)

            time.sleep(0.05 if provider in ("relay", "freemodel") else 0.3)

        except urllib.error.HTTPError as e:
            work_queue.put(row_id)
            err_msg = read_http_error(e)
            print(f"[XATO HTTP {e.code}] [{prov_label} | {worker_id} | {chosen_model}] -> {err_msg}", flush=True)

            if e.code == 401:
                set_status(worker_id, status="TO'XTADI (401)", err=err_msg)
                break
            elif e.code in (402, 403):
                set_status(worker_id, status=f"TO'XTADI ({e.code})", err=err_msg)
                break
            elif e.code == 404:
                cooldowns[chosen_model] = time.time() + 300
                set_status(worker_id, status="XATO (404)", err=err_msg)
            elif e.code == 429:
                cooldowns[chosen_model] = time.time() + 15
                set_status(worker_id, status="LIMIT (429)", err=err_msg)
            elif e.code == 503:
                cooldowns[chosen_model] = time.time() + 3
                set_status(worker_id, status="BAND (503)", err=err_msg)
            else:
                cooldowns[chosen_model] = time.time() + 3
                set_status(worker_id, status=f"HTTP {e.code}", err=err_msg)

        except Exception as e:
            work_queue.put(row_id)
            err_msg = str(e).replace("\n", " ")[:180]
            print(f"[XATO] [{prov_label} | {worker_id} | {chosen_model}] -> {err_msg}", flush=True)
            set_status(worker_id, status="XATO", err=err_msg)
            time.sleep(0.5)
        finally:
            work_queue.task_done()


def register_worker(provider, key, models, wid, start_idx):
    worker_order.append(wid)
    worker_stats[wid] = {
        "model": models[start_idx % len(models)],
        "status": "Boshlanmoqda...",
        "done": 0,
        "err": "-"
    }
    t = threading.Thread(target=worker, args=(provider, key, models, wid, start_idx), daemon=True)
    t.start()
    return t


def main():
    global remaining_dict, translated_list, start_time

    if not os.path.exists(SOURCE_JSON):
        print(f"XATO: {SOURCE_JSON} topilmadi!", flush=True)
        return

    with open(SOURCE_JSON, "r", encoding="utf-8") as f:
        remaining = json.load(f)

    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            translated_list = json.load(f)

    if not remaining:
        print("HAMMASI TARJIMA QILIB BO'LINGAN!", flush=True)
        return

    for i, row in enumerate(remaining):
        remaining_dict[i] = row
        work_queue.put(i)

    start_time = time.time()
    threads = []

    if USE_RELAY_GPT:
        for idx, key in enumerate(RELAY_API_KEYS, 1):
            for w in range(1, RELAY_WORKERS_PER_KEY + 1):
                threads.append(register_worker("relay", key, RELAY_MODELS, f"GPT-{idx}.{w}", w))

    if USE_FREEMODEL:
        for idx, key in enumerate(FREEMODEL_API_KEYS, 1):
            for w in range(1, FREEMODEL_WORKERS_PER_KEY + 1):
                threads.append(register_worker("freemodel", key, FREEMODEL_MODELS, f"FM-{idx}.{w}", w))

    if USE_GEMINI:
        for idx, key in enumerate(GEMINI_API_KEYS, 1):
            threads.append(register_worker("gemini", key, GEMINI_MODELS, f"Gemini-{idx}", idx))

    if USE_GROQ:
        for idx, key in enumerate(GROQ_API_KEYS, 1):
            threads.append(register_worker("groq", key, GROQ_MODELS, f"Groq-{idx}", idx))

    if not threads:
        print("API kalitlar topilmadi! GitHub Secrets ni tekshiring.", flush=True)
        return

    with lock:
        print(build_dashboard_text(), flush=True)

    while any(t.is_alive() for t in threads):
        time.sleep(2)

    with save_lock:
        with lock:
            snap_out = list(translated_list)
            snap_rem = list(remaining_dict.values())
            final_dash = build_dashboard_text()
        safe_save(OUTPUT_JSON, snap_out)
        safe_save(SOURCE_JSON, snap_rem)
        print(final_dash, flush=True)
        print(f"Saqlandi! JSON'da: {len(snap_out)} ta | Qoldi: {len(snap_rem)} ta.", flush=True)


if __name__ == "__main__":
    main()
