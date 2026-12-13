# Serve the web app from this Colab runtime; prints a link that opens it in your browser.
#   %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_serve.py"
import os, subprocess, time, requests
subprocess.run("pkill -f 'uvicorn api.main' ; sleep 1", shell=True)
server = subprocess.Popen("exec python -m uvicorn api.main:app --host 0.0.0.0 --port 7860 > /content/server.log 2>&1",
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
