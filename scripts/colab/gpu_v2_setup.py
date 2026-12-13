# Before gpu_v2.py, after the notebook's first two cells:  %run -i "/content/drive/MyDrive/Colab Notebooks/gpu_v2_setup.py"
import os, subprocess, sys
D = "/content/drive/MyDrive/NexGen_Group9"
subprocess.run(f"mkdir -p checkpoints results && cp -r '{D}/07_Models/reranker-final' checkpoints/ && "
               f"cp '{D}/06_Results/dev_v1_rescue_agent.jsonl' results/", shell=True, check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "langgraph", "openai"], check=True)
from google.colab import userdata
os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")       # from Secrets; never written anywhere
print("ready:", os.listdir("checkpoints"), [f for f in os.listdir("results") if "rescue" in f])
