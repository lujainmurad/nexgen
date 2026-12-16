"""Every setting in one place. Change values here, never inside the modules."""
import os
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # AA1 picks the final one
QUERY_PREFIX, PASSAGE_PREFIX = "", ""                    # e.g. "query: " / "passage: " for e5
BM25_K1, BM25_B = 1.5, 0.75                              # TQ1 tunes these
BM25_STEM = False                                        # TQ1: Porter stemming on or off
RRF_K = 60
RRF_WEIGHTS = None                                       # TQ1: e.g. (0.4, 0.6) for (BM25, dense); None = equal
DENSE_INDEX = f"data/processed/dense_devtest_{DENSE_MODEL.split('/')[-1]}"  # AA4: saved index; a new model gets a new file
RETRIEVE_K = 20                                          # candidates passed to the reranker
RERANKER = "checkpoints/reranker-final"                  # LH13 fine-tuned MiniLM, kept at TQ4; copy it from Drive 07_Models/reranker-final
if not os.path.isdir(RERANKER):                          # a server without the checkpoint uses the model it was tuned from
    RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"    # (TQ4: MRR 0.50 instead of 0.53)
TOP_N = 5                                                # passages shown to the LLM
ABSTAIN_THRESHOLD = None                                 # LH5 step 3: the LLM judge alone scores best (results/lh5_rules_dev_mini.csv); 0.047 is the fine-tuned reranker cut if rule 1 is wanted
MAX_RETRIES = 2
LLM_JUDGE = True                                         # rule 2 of the sufficiency check (LH5 compares)
GIVE_UP = "abstain"                                      # after MAX_RETRIES rewrites the judge still says no: "abstain" or "generate"
AGENT_VERSION = int(os.environ.get("NEXGEN_AGENT", 1))   # 1: judge + writer (frozen v1); 2: one "read" call answers or asks for a new search
RESCUE = True                                            # v1: re-ask the writer with the judge's reason when it declines evidence the judge accepted
READ_PAPER = True                                        # v2: read the whole paper once before abstaining (agent.PAPER_READ_PROMPT)
LLM_PROVIDER, LLM_MODEL = "gemini", "gemini-3.5-flash-lite"  # the model of the plain RAG baseline (B8)
OPEN_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
VERIFY_MODEL = "cross-encoder/nli-deberta-v3-base"        # RT8
VERIFY_THRESHOLD = 0.5                                   # RT8 tunes it on dev_mini
SEED = 42
USE_STUBS = ("classify",)                                 # not on main yet, so served by stubs.py; remove each name when its module lands
