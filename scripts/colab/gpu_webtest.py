# The web server on a clean Linux machine, with the real models and Gemini:  %run -i ".../gpu_webtest.py"
# Starts uvicorn as the Docker image does, uploads a PDF, asks two questions through the HTTP API (about 4 Gemini calls).
import json, os, subprocess, sys, time
import requests
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "fastapi", "uvicorn", "python-multipart", "pymupdf"], check=True)
subprocess.run("git fetch -q origin v2-full-system && git checkout -q -f FETCH_HEAD && git log -1 --format='code: v2-full-system at %h'", shell=True, check=True)
subprocess.run("pkill -f 'uvicorn api.main' ; sleep 1", shell=True)
server = subprocess.Popen("exec python -m uvicorn api.main:app --host 127.0.0.1 --port 7860 > /content/server.log 2>&1",
                          shell=True, env={**os.environ, "NEXGEN_AGENT": "2"})
B = "http://127.0.0.1:7860"
t0 = time.time()
while True:
    try:
        h = requests.get(f"{B}/api/health", timeout=5).json()
        if h["status"] != "loading":
            break
    except requests.ConnectionError:
        pass
    time.sleep(3)
print(f"server {h['status']} after {time.time() - t0:.0f} s:", h)

import pymupdf                                            # a two-page paper made on the spot, so nothing is downloaded
doc = pymupdf.open()
text = {"Abstract": "We present TinyQA, a question answering model for clinical notes. TinyQA reaches 81.2 F1 on the "
                    "MedNotes benchmark while using 40 million parameters.",
        "1 Introduction": "Clinical notes are long and noisy. Large models answer questions about them well but are slow. "
                          "We ask whether a small model can do the same.",
        "2 Data": "We train on MedNotes, a dataset of 12,000 de-identified discharge summaries with 48,000 questions. "
                  "We evaluate on the official MedNotes test split and on emrQA.",
        "3 Results": "TinyQA scores 81.2 F1 on MedNotes and 74.5 F1 on emrQA, against 83.0 and 76.1 for BioBERT-large, "
                     "which is ten times larger. TinyQA answers a question in 9 milliseconds on one CPU core.",
        "4 Conclusion": "A small model trained on in-domain notes comes close to a large one at a fraction of the cost. "
                        "We release the code and the model weights."}
page, y = doc.new_page(), 60
page.insert_textbox(pymupdf.Rect(60, 30, 550, 60), "TinyQA: Small Models for Clinical Question Answering", fontsize=16, fontname="hebo")
for head, body in text.items():
    page.insert_textbox(pymupdf.Rect(60, y + 20, 550, y + 40), head, fontsize=12, fontname="hebo")
    page.insert_textbox(pymupdf.Rect(60, y + 42, 550, y + 120), body * 2, fontsize=10)
    y += 130
pdf = doc.tobytes()
t0 = time.time()
up = requests.post(f"{B}/api/upload", files={"file": ("tinyqa.pdf", pdf, "application/pdf")}, timeout=300).json()
print(f"\nupload: {time.time() - t0:.1f} s ->", {k: up[k] for k in ("paper_id", "title", "paragraphs")})
paper = requests.get(f"{B}/api/papers/{up['paper_id']}", timeout=60).json()
print("sections:", list(dict.fromkeys(p["section"] for p in paper["paragraphs"])))
for q in ["Which datasets do they evaluate on?", "How many GPUs did they train on?"]:
    r = requests.post(f"{B}/api/ask", json={"paper_id": up["paper_id"], "question": q}, timeout=300).json()
    print(f"\nQ: {q}\nA: {r['answer']} | abstained={r['abstained']} supported={r['supported']} | {r['seconds']} s")
    print("  " + "\n  ".join(r["trace"]))
qasper = requests.get(f"{B}/api/papers?q=named entity recognition&limit=1", timeout=60).json()[0]
r = requests.post(f"{B}/api/ask", json={"paper_id": qasper["paper_id"], "question": "Which datasets do they use?"}, timeout=300).json()
print(f"\nQASPER paper: {qasper['title']}\nA: {r['answer']} | cited {len(r['evidence'])} | {r['seconds']} s")
steps = requests.post(f"{B}/api/ask/stream", json={"paper_id": qasper["paper_id"], "question": "What baseline do they compare to?"},
                      timeout=300, stream=True)
events = [l for l in steps.iter_lines(decode_unicode=True) if l.startswith("event:")]
print("streamed events:", events)
print("\nGA5 endpoints:", requests.get(f"{B}/health").json()["status"], len(requests.get(f"{B}/papers?split=test&limit=3").json()), "test papers listed")
print("web page:", requests.get(B).status_code, requests.get(B).text[:60].replace("\n", " "))
server.terminate()
