# One-step demo server on a fresh Colab GPU runtime (no Drive needed; uses the pretrained reranker if
# checkpoints/reranker-final is absent). In a cell:
#   !wget -q https://raw.githubusercontent.com/lujainmurad/nexgen/v2-full-system/scripts/colab/serve_from_github.py -O /content/s.py
#   %run -i /content/s.py
import os, subprocess, time, requests
from google.colab import userdata
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
os.chdir("/content")
if not os.path.isdir("nexgen"):
    subprocess.run("git clone -q -b v2-full-system https://github.com/lujainmurad/nexgen.git", shell=True, check=True)
os.chdir("/content/nexgen")
subprocess.run("pip install -q -r requirements-web.txt", shell=True, check=True)
if os.path.isdir("/content/drive/MyDrive/NexGen_Group9/07_Models/reranker-final") and not os.path.isdir("checkpoints/reranker-final"):
    subprocess.run('mkdir -p checkpoints && cp -r "/content/drive/MyDrive/NexGen_Group9/07_Models/reranker-final" checkpoints/', shell=True)
subprocess.run("python scripts/prepare.py", shell=True, check=True)
subprocess.run("pkill -f 'uvicorn api.main'", shell=True)
subprocess.Popen("exec python -m uvicorn api.main:app --host 0.0.0.0 --port 7860 > /content/server.log 2>&1",
                 shell=True, env={**os.environ, "NEXGEN_AGENT": "2"})
t0 = time.time()
while True:
    try:
        h = requests.get("http://127.0.0.1:7860/api/health", timeout=5).json()
        if h["status"] != "loading":
            break
    except requests.ConnectionError:
        pass
    time.sleep(3)
print(f"server {h['status']} after {time.time() - t0:.0f} s")
from google.colab.output import eval_js
print("Open the app:", eval_js("google.colab.kernel.proxyPort(7860, {'cache': false})"))
