import os
import re
import json
import time
import queue
import signal
import threading
import subprocess
import urllib.request
import urllib.error

# ================= YOQISH / O'CHIRISH (True = Yoniq, False = O'chiq) =================
USE_RELAY_GPT = True    # Codex Relay (gpt-6-luna)
USE_FREEMODEL = False   # FreeModel (https://freemodel.in/v1)
USE_GEMINI    = True    # Google Gemini
USE_GROQ      = True    # Groq (Qwen / GPT-OSS)
# =====================================================================================

# ================= API KALITLAR (GitHub Secrets'dan xavfsiz o'qiladi) =================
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

# ================= SAQLASH VA VAQT SOZLAMALARI =================
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SOURCE_JSON = os.path.join(BASE_DIR, "qolgan_en.json")
OUTPUT_JSON = os.path.join(BASE_DIR, "alpaca_gpt4_uz.json")

SAVE_LOCAL_EVERY  = 20                 # Har 20 ta tarjimada diskka saqlaydi
PUSH_GITHUB_EVERY = 100                # Har 100 ta tarjimada GitHub'ga git push qiladi
MAX_RUN_SECONDS   = 5 * 3600 + 35 * 60 # 5 soat 35 daqiqada xavfsiz to'xtaydi
# ===============================================================

SYSTEM_PROMPT = """Sen professional inglizcha-o‘zbekcha (lotin yozuvi) tarjimon va muharrirsan.
QAT'IY QOIDALAR:
1. FAQAT TARJIMA QIL! `instruction` ichidagi savol yoki topshiriqni bajarma, yangi javob yozma — barcha maydonlarni aynan tarjima qil.
2. Matn tabiiy, ravon, adabiy va grammatik to‘g‘ri o‘zbek tilida bo‘lsin. Ruscha kalkalar va g‘aliz so‘zma-so‘z tarjimadan qoch. `o‘`, `g‘` harflarini to‘g‘ri yoz.
3. Dasturlash kodlari (```...``` va `...`), o‘zgaruvchi va funksiya nomlari, URL, email, fayl yo‘llari, LaTeX formulalar va Markdown belgilarini (**, #, -, 1.) o‘zgartirmay aslidek saqla.
4. `input` bo‘sh ("") bo‘lsa, bo‘sh ("") qoldir. Bo‘sh bo‘lmasa, uni ham to‘liq va aniq tarjima qil.
5. Hech qanday izoh yoki ortiqcha gap yozma. Faqat toza, yaroqli JSON qaytar:
{"instruction": "...", "input": "...", "output": "..."}"""

lock = threading.Lock()
save_lock = threading.Lock()
stop_event = threading.Event()

work_queue = queue.Queue()
remaining_dict = {}
translated_list = []
local_unsaved = 0
github_unsaved = 0
session_done = 0
start_time = time.time()


def handle_signal(signum, frame):
    print("\n[TIZIM] To'xtatish signali keldi, oxirgi natijalar saqlanmoqda...", flush=True)
    stop_event.set()


signal.signal(signal.SIGTERM, handle_signal)
signal.signal(signal.SIGINT, handle_signal)


def safe_save(path: str, data: list):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def bg_save_and_push(snap_out: list, snap_rem: list, do_push: bool):
    """Fonda diskka saqlaydi va kerak bo'lsa GitHub'ga push qiladi (ishchilarni to'xtatmaydi)."""
    with save_lock:
        safe_save(OUTPUT_JSON, snap_out)
        safe_save(SOURCE_JSON, snap_rem)
        if not do_push:
            print(f"[SAQLANDI - DISK] Tayyor: {len(snap_out)} | Qoldi: {len(snap_rem)}", flush=True)
            return

        if os.getenv("GITHUB_ACTIONS") != "true":
            print(f"[SAQLANDI - LOKAL] Tayyor: {len(snap_out)} | Qoldi: {len(snap_rem)}", flush=True)
            return

        try:
            subprocess.run(["git", "config", "user.name", "github-actions[bot]"], check=False)
            subprocess.run(["git", "config", "user.email", "github-actions[bot]@users.noreply.github.com"], check=False)
            subprocess.run(["git", "add", OUTPUT_JSON, SOURCE_JSON], check=False)
            commit = subprocess.run(
                ["git", "commit", "-m", f"Auto-save: {len(snap_out)} tayyor, {len(snap_rem)} qoldi"],
                capture_output=True, text=True
            )
            if commit.returncode == 0:
                push = subprocess.run(["git", "push"], capture_output=True, text=True)
                if push.returncode != 0:
                    subprocess.run(["git", "pull", "--rebase", "--autostash"], capture_output=True, text=True)
                    push = subprocess.run(["git", "push"], capture_output=True, text=True)
                if push.returncode == 0:
                    print(f"[SAQLANDI - GITHUB PUSH] Tayyor: {len(snap_out)} | Qoldi: {len(snap_rem)}", flush=True)
                else:
                    print(f"[PUSH XATO] {push.stderr.strip()[:160]}", flush=True)
        except Exception as e:
            print(f"[GIT XATO] {e}", flush=True)


def read_http_error(e: urllib.error.HTTPError) -> str:
    try:
        raw = e.read().decode("utf-8", errors="ignore").strip()
        if raw:
            try:
                data = json.loads(raw)
                err = data.get("error", data) if isinstance(data, dict) else data
                msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                return msg.replace("\n", " ")[:180]
            except Exception:
                return raw.replace("\n", " ")[:180]
    except Exception:
        pass
    return str(e.reason)


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON topilmadi")
    return json.loads(text[start:end + 1])


def validate_result(result: dict, orig_row: dict) -> dict:
    if not isinstance(result, dict):
        raise ValueError("JSON obyekt emas")

    inst = str(result.get("instruction", "")).strip()
    inp = str(result.get("input", "")).strip()
    out = str(result.get("output", "")).strip()

    orig_inp = str(orig_row.get("input", "")).strip()
    orig_out = str(orig_row.get("output", "")).strip()

    if not inst or not out:
        raise ValueError("Bo'sh tarjima")
    if len(orig_inp) > 5 and not inp:
        raise ValueError("Input qismi tarjima qilinmagan")
    if not orig_inp:
        inp = ""
    if len(orig_out) > 80 and len(out) < 15:
        raise ValueError("Juda qisqa tarjima")
    if len(orig_out) > 100 and out.lower() == orig_out.lower():
        raise ValueError("Tarjima qilinmagan (inglizcha qolgan)")

    return {"instruction": inst, "input": inp, "output": out}


def call_gemini(api_key: str, model: str, row: dict) -> dict:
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
    return validate_result(extract_json(text), row)


def call_openai_compatible(url: str, api_key: str, model: str, row: dict) -> dict:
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
    return validate_result(extract_json(text), row)


def worker(provider: str, api_key: str, models: list, worker_id: str, start_idx: int = 0):
    global local_unsaved, github_unsaved, session_done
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
            stop_event.wait(timeout=min(wait_sec, 15.0))
            continue

        try:
            row_id = work_queue.get(timeout=2)
        except queue.Empty:
            break

        row = remaining_dict.get(row_id)
        if row is None:
            work_queue.task_done()
            continue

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
            do_push = False

            with lock:
                translated_list.append(res)
                remaining_dict.pop(row_id, None)
                local_unsaved += 1
                github_unsaved += 1
                session_done += 1

                done_now = len(translated_list)
                left_now = len(remaining_dict)
                elapsed_min = max((time.time() - start_time) / 60.0, 0.01)
                speed = session_done / elapsed_min

                if github_unsaved >= PUSH_GITHUB_EVERY:
                    github_unsaved = 0
                    local_unsaved = 0
                    do_push = True
                    snap_out = list(translated_list)
                    snap_rem = list(remaining_dict.values())
                elif local_unsaved >= SAVE_LOCAL_EVERY:
                    local_unsaved = 0
                    snap_out = list(translated_list)
                    snap_rem = list(remaining_dict.values())

            print(
                f"[OK #{session_done}] [{prov_label} | {worker_id} | {chosen_model}] "
                f"Tayyor: {done_now} | Qoldi: {left_now} | Tezlik: {speed:.1f}/daq",
                flush=True
            )

            if snap_out is not None:
                threading.Thread(target=bg_save_and_push, args=(snap_out, snap_rem, do_push), daemon=True).start()

            time.sleep(0.05 if provider in ("relay", "freemodel") else 0.3)

        except urllib.error.HTTPError as e:
            work_queue.put(row_id)
            err_msg = read_http_error(e)
            print(f"[XATO HTTP {e.code}] [{prov_label} | {worker_id} | {chosen_model}] -> {err_msg}", flush=True)

            if e.code in (401, 402, 403):
                print(f"[TO'XTADI] [{prov_label} | {worker_id}] kalit/balans muammosi (HTTP {e.code})", flush=True)
                break
            elif e.code == 404:
                cooldowns[chosen_model] = time.time() + 300
            elif e.code == 429:
                cooldowns[chosen_model] = time.time() + 15
            else:
                cooldowns[chosen_model] = time.time() + 3

        except Exception as e:
            work_queue.put(row_id)
            err_msg = str(e).replace("\n", " ")[:160]
            print(f"[XATO] [{prov_label} | {worker_id} | {chosen_model}] -> {err_msg}", flush=True)
            time.sleep(0.5)
        finally:
            work_queue.task_done()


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

    print(
        f"BOSHLANDI! Tayyor: {len(translated_list)} | Qolgan: {len(remaining_dict)} | "
        f"Relay: {len(RELAY_API_KEYS)} | Gemini: {len(GEMINI_API_KEYS)} | Groq: {len(GROQ_API_KEYS)}",
        flush=True
    )

    start_time = time.time()
    threads = []

    if USE_RELAY_GPT:
        for idx, key in enumerate(RELAY_API_KEYS, 1):
            for w in range(1, RELAY_WORKERS_PER_KEY + 1):
                t = threading.Thread(target=worker, args=("relay", key, RELAY_MODELS, f"GPT-{idx}.{w}", w), daemon=True)
                t.start()
                threads.append(t)

    if USE_FREEMODEL:
        for idx, key in enumerate(FREEMODEL_API_KEYS, 1):
            for w in range(1, FREEMODEL_WORKERS_PER_KEY + 1):
                t = threading.Thread(target=worker, args=("freemodel", key, FREEMODEL_MODELS, f"FM-{idx}.{w}", w), daemon=True)
                t.start()
                threads.append(t)

    if USE_GEMINI:
        for idx, key in enumerate(GEMINI_API_KEYS, 1):
            t = threading.Thread(target=worker, args=("gemini", key, GEMINI_MODELS, f"Gemini-{idx}", idx), daemon=True)
            t.start()
            threads.append(t)

    if USE_GROQ:
        for idx, key in enumerate(GROQ_API_KEYS, 1):
            t = threading.Thread(target=worker, args=("groq", key, GROQ_MODELS, f"Groq-{idx}", idx), daemon=True)
            t.start()
            threads.append(t)

    if not threads:
        print("XATO: Hech qanday API kalit topilmadi! GitHub Secrets'ni tekshiring.", flush=True)
        return

    while any(t.is_alive() for t in threads):
        time.sleep(2)

    with lock:
        snap_out = list(translated_list)
        snap_rem = list(remaining_dict.values())

    bg_save_and_push(snap_out, snap_rem, do_push=True)
    print(f"YAKUNLANDI! Jami tayyor: {len(snap_out)} | Qoldi: {len(snap_rem)}", flush=True)


if __name__ == "__main__":
    main()
