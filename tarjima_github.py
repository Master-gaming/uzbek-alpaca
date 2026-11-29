import os
import re
import json
import time
import queue
import threading
import urllib.request
import urllib.error

# ================= YOQISH / O'CHIRISH =================
USE_RELAY_GPT = True
USE_FREEMODEL = False
USE_GEMINI    = True
USE_GROQ      = False

# GitHub Secrets'dan kalitlarni xavfsiz o'qiydi
RELAY_API_KEYS     = [k.strip() for k in os.getenv("RELAY_API_KEYS", "").split(",") if k.strip()]
FREEMODEL_API_KEYS = [k.strip() for k in os.getenv("FREEMODEL_API_KEYS", "").split(",") if k.strip()]
GEMINI_API_KEYS    = [k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()]
GROQ_API_KEYS      = [k.strip() for k in os.getenv("GROQ_API_KEYS", "").split(",") if k.strip()]

RELAY_WORKERS_PER_KEY     = 12
FREEMODEL_WORKERS_PER_KEY = 4

RELAY_MODELS     = ["gpt-6-luna"]
FREEMODEL_MODELS = ["claude-haiku-5-5", "gpt-6.2-astra"]
GEMINI_MODELS    = ["gemini-3.5-flash-lite", "gemini-4-hydrogen"]
GROQ_MODELS      = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b"]

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
SOURCE_JSON = os.path.join(BASE_DIR, "qolgan_en.json")
OUTPUT_JSON = os.path.join(BASE_DIR, "alpaca_gpt4_uz.json")

SAVE_EVERY      = 100
MAX_RUN_SECONDS = 5 * 3600 + 35 * 60  # 5 soat 35 daqiqada xavfsiz to'xtaydi
# ======================================================

SYSTEM_PROMPT = """Sen professional inglizcha-o‘zbekcha (lotin) tarjimonsan.
QOIDALAR:
1. FAQAT tarjima qil! `instruction`dagi topshiriqni bajarma, javob yozma.
2. Tabiiy, adabiy va ravon o‘zbek tilida tarjima qil (oʻ, gʻ to‘g‘ri bo‘lsin).
3. Kod bloklari (```...```), o‘zgaruvchilar, URL, LaTeX va Markdown (**, #, -) belgilarini o‘zgartirma.
4. `input` bo‘sh ("") bo‘lsa, bo‘sh qoldir.
5. Ortiqcha gap qo‘shma, faqat toza JSON qaytar: {"instruction":"...","input":"...","output":"..."}"""

lock = threading.Lock()
stop_event = threading.Event()
work_queue = queue.Queue()
remaining_dict = {}
translated_list = []
unsaved_count = 0
session_done = 0
start_time = time.time()


def safe_save(path: str, data: list):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def extract_json(text: str) -> dict:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    start, end = text.find("{"), text.rfind("}")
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
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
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
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}", "User-Agent": "Mozilla/5.0"},
        method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        resp_json = json.loads(resp.read().decode("utf-8"))
    text = resp_json["choices"][0]["message"]["content"]
    return validate_result(extract_json(text), str(row.get("output", "")))


def worker(provider: str, api_key: str, models: list, worker_id: str, start_idx: int = 0):
    global unsaved_count, session_done
    model_idx = start_idx
    consecutive_429 = 0

    while not stop_event.is_set():
        if time.time() - start_time >= MAX_RUN_SECONDS:
            stop_event.set()
            break

        try:
            row_id = work_queue.get(timeout=2)
        except queue.Empty:
            break

        with lock:
            row = remaining_dict.get(row_id)

        if row is None:
            work_queue.task_done()
            continue

        model = models[model_idx % len(models)]
        model_idx += 1

        try:
            if provider == "gemini":
                res = call_gemini(api_key, model, row)
            elif provider == "groq":
                res = call_openai_compatible("https://api.groq.com/openai/v1/chat/completions", api_key, model, row)
            elif provider == "freemodel":
                res = call_openai_compatible("https://freemodel.in/v1/chat/completions", api_key, model, row)
            else:
                res = call_openai_compatible("https://codex-relay.codes/v1/chat/completions", api_key, model, row)

            consecutive_429 = 0
            with lock:
                translated_list.append(res)
                remaining_dict.pop(row_id, None)
                unsaved_count += 1
                session_done += 1

                if unsaved_count >= SAVE_EVERY:
                    safe_save(OUTPUT_JSON, translated_list)
                    safe_save(SOURCE_JSON, list(remaining_dict.values()))
                    unsaved_count = 0
                    elapsed = max((time.time() - start_time) / 60.0, 0.01)
                    print(f"[SAQLANDI] Tayyor: {len(translated_list)} | Qoldi: {len(remaining_dict)} | Tezlik: {session_done/elapsed:.1f}/daq", flush=True)

            time.sleep(0.05 if provider in ("relay", "freemodel") else 1.5)

        except urllib.error.HTTPError as e:
            work_queue.put(row_id)
            if e.code in (401, 402, 403):
                print(f"[{worker_id}] To'xtatildi (HTTP {e.code})", flush=True)
                break
            elif e.code == 429:
                consecutive_429 += 1
                time.sleep(15 if consecutive_429 >= len(models) else 2)
                if consecutive_429 >= len(models):
                    consecutive_429 = 0
            else:
                time.sleep(2)
        except Exception:
            work_queue.put(row_id)
            time.sleep(1.5)
        finally:
            work_queue.task_done()


def main():
    global remaining_dict, translated_list, start_time

    if not os.path.exists(SOURCE_JSON):
        print("qolgan_en.json topilmadi!")
        return

    with open(SOURCE_JSON, "r", encoding="utf-8") as f:
        remaining = json.load(f)

    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            translated_list = json.load(f)

    if not remaining:
        print("HAMMASI TARJIMA QILIB BO'LINGAN!")
        return

    for i, row in enumerate(remaining):
        remaining_dict[i] = row
        work_queue.put(i)

    print(f"Boshlandi! Tayyor: {len(translated_list)} | Qolgan: {len(remaining_dict)}", flush=True)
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
        print("API kalitlar topilmadi! GitHub Secrets ni tekshiring.")
        return

    while any(t.is_alive() for t in threads):
        time.sleep(2)

    with lock:
        safe_save(OUTPUT_JSON, translated_list)
        safe_save(SOURCE_JSON, list(remaining_dict.values()))
        print(f"Sessiya tugadi! Tayyor: {len(translated_list)} | Qoldi: {len(remaining_dict)}", flush=True)


if __name__ == "__main__":
    main()
