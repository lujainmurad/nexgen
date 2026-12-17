"""Runs the task notebooks one after another in this Colab session, so each one is saved with its outputs.

    !python scripts/colab/run_task_notebooks.py            # from a Colab notebook with Drive mounted

Each notebook runs in its own kernel (papermill) and is written back in place with its outputs; the executed
copies and every new result go to the group Drive (04_Notebooks, 06_Results) and to Cloud Storage, from where
they are committed. GEMINI_API_KEY is passed on from the calling notebook's environment, never written down.
A failing notebook is reported and the next one still runs."""
import os
import subprocess
import sys
import time

ROOT, DRIVE = "/content/nexgen", "/content/drive/MyDrive/NexGen_Group9"
BUCKET = "gs://gen-lang-client-0348036966_cloudbuild/nexgen-final/run3"
NOTEBOOKS = [
    "notebooks/08_LH8_integration_dev_run.ipynb",
    "notebooks/09_LH9_MW10_test_run.ipynb",
    "notebooks/10_LH10_error_analysis.ipynb",
    "notebooks/11_LH12_mcp_tools.ipynb",
    "notebooks/12_v2_agent_fewer_refusals.ipynb",
    "notebooks/17_AA1_embedding_models.ipynb",
    "notebooks/18_AA2_dense_finetuning.ipynb",
    "notebooks/19_TQ1_TQ2_bm25_fusion_rerankers.ipynb",
    "notebooks/20_RT2_RT3_question_type_classifier.ipynb",
    "notebooks/21_MW1_evaluation_package.ipynb",
    "notebooks/22_MW4_ablation.ipynb",
    "notebooks/23_AA5_TQ5_TQ6_test_retrieval.ipynb",
    "notebooks/24_RT5_results_by_type.ipynb",
    "notebooks/25_MW2_MW5_MW7_final_results.ipynb",
    "notebooks/26_MW6_MW8_integration_tests.ipynb",
    "notebooks/16_LH6_qlora.ipynb",           # last: it installs newer transformers, TRL and PEFT (about 70 min)
]
LH6_PACKAGES = ["transformers==5.26.0", "trl==1.19.0", "peft==0.22.0", "accelerate>=1.12", "datasets>=4.7",
                "bitsandbytes", "rank_bm25"]


def sh(*args, check=True):
    return subprocess.run(args, check=check, cwd=ROOT)


def main(only=None):
    sh("git", "pull", "-q")
    # a RAGAS run (requirements-rt.txt) pins older LangChain, Streamlit and OpenAI versions: bring back the current ones
    sh(sys.executable, "-m", "pip", "install", "-q", "-U", "langgraph", "langchain-core", "langchain-mcp-adapters",
       "openai", "streamlit", "papermill")
    os.makedirs(f"{DRIVE}/04_Notebooks", exist_ok=True)
    status = []
    for nb in NOTEBOOKS:
        if only and not any(o in nb for o in only):
            continue
        started = time.time()
        if "16_LH6" in nb and not os.path.exists("/content/.lh6_packages"):
            sh(sys.executable, "-m", "pip", "install", "-q", "-U", *LH6_PACKAGES)
            open("/content/.lh6_packages", "w").write("installed")     # the notebook's first cell then skips its restart
        r = sh(sys.executable, "-m", "papermill", nb, nb, "-k", "python3", "--cwd", ROOT, check=False)
        status.append((nb, "ok" if r.returncode == 0 else "FAILED", round((time.time() - started) / 60, 1)))
        print(*status[-1], flush=True)
        sh("cp", nb, f"{DRIVE}/04_Notebooks/", check=False)
        sh("gcloud", "storage", "cp", "-q", nb, f"{BUCKET}/notebooks/", check=False)
    new = subprocess.check_output(["git", "ls-files", "--others", "--modified", "--exclude-standard",
                                   "results", "figures"], text=True, cwd=ROOT).split()
    os.makedirs(f"{DRIVE}/06_Results", exist_ok=True)
    for f in new:
        sh("cp", f, f"{DRIVE}/06_Results/", check=False)
    if new:
        sh("gcloud", "storage", "cp", "-q", *new, f"{BUCKET}/results/", check=False)
    print("\n".join(f"{s:7s} {m:5.1f} min  {nb}" for nb, s, m in status))
    print(len(new), "result files copied to Drive 06_Results and Cloud Storage")


if __name__ == "__main__":
    main(sys.argv[1:] or None)
