"""Normal RAG (baseline): MiniLM retriever + FAISS top-20, the top 5 passages go to Qwen (greedy).
Also holds the parts both systems share: embedding, retrieval and the LLM prompt."""
import os, re, time, warnings
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")      # hide library warnings / download bars
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
warnings.filterwarnings("ignore")
import numpy as np, faiss, torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM

LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct"   # 1.5B did not fit: 3.3 GB free disk, slow CPU
TOPK, KEEP = 20, 5

emb_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
tok = AutoTokenizer.from_pretrained(LLM_NAME)
llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=torch.float32).eval()


def split_sents(t):
    return [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9"\'(])', t) if s]


def embed(texts, progress=False):
    """Normalized MiniLM vectors, so dot product = cosine similarity."""
    return emb_model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=progress)


def build_index(E):
    idx = faiss.IndexFlatIP(E.shape[1])
    idx.add(E)
    return idx


def retrieve(index, ids, question, k=TOPK):
    """Top-k passage ids for a question, best first."""
    _, I = index.search(embed([question]), k)
    return [int(ids[j]) for j in I[0] if j >= 0]


def normal_rag(top, k=KEEP):
    """Baseline: just take the top k retrieved passages (k = 5 by default)."""
    return top[:k]


_gen_cache = {}
def generate(question, texts):
    """Same prompt for both systems. Cached when the passages are identical (greedy = deterministic).
    Returns (answer, generation seconds)."""
    key = (question, tuple(texts))
    if key not in _gen_cache:
        t = time.time()
        ctx = "\n\n".join(f"[{i+1}] {texts[i]}" for i in range(len(texts)))
        msgs = [{"role": "system", "content": "Answer the question using only the passages. Reply with the short answer only."},
                {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"}]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with torch.no_grad():
            out = llm.generate(**inp, max_new_tokens=16, do_sample=False, temperature=None, top_p=None, top_k=None)
        ans = tok.decode(out[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip().split("\n")[0]
        _gen_cache[key] = (ans, time.time() - t)
    return _gen_cache[key]
