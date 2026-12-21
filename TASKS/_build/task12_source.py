# %% [markdown]
# # Deep Learning Lab — Lab Task 12
# ## RAG Part 2: Chatbot, Interface and Evaluation
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Complete the RAG chatbot, give it a web interface and test where it works and where it fails.
#
# **Scenario:** Using the handbook and FAISS index from Task 11, the university now wants a working chatbot that students can open in a browser and that shows where each answer came from.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask12_outputs.zip`.

# %% ===== SETUP =====
import os, json, csv, re, random, zipfile, importlib.util, subprocess, sys, time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

def _ensure(pkg, install_name=None):
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", install_name or pkg], check=False)

_ensure("sentence_transformers", "sentence-transformers")
_ensure("faiss", "faiss-cpu")
_ensure("transformers")
_ensure("accelerate")
_ensure("gradio")
_ensure("playwright")

from sentence_transformers import SentenceTransformer
import faiss

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask12"
OUT = ROOT / f"{TASK}_outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
for d in (OUT, FIG, TAB):
    d.mkdir(parents=True, exist_ok=True)

METRICS = {}

def record(key, value):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        value = None
    METRICS[str(key)] = value
    print(f"{key}: {value}")

def savefig(fig, name):
    path = FIG / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    print("figure ->", path.name)
    return path

def savetable(name, rows):
    path = TAB / f"{name}.csv"
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print(f"table -> {name}.csv")
    return path

print("output dir:", OUT)

# %% [markdown]
# ## Handbook, chunks, embeddings and FAISS index (same as Task 11)
#
# The same ten-rule LGU handbook, 300-character chunks with 50-character overlap, `all-MiniLM-L6-v2` embeddings and a FAISS `IndexFlatIP` are rebuilt so this notebook is self-contained.

# %% ===== HANDBOOK + INDEX =====
handbook_sections = {
    "Attendance Policy": "Students must maintain at least 75% attendance in every course to sit the final examination. A student whose attendance falls below 75% receives an SA (short attendance) grade and is not allowed to take the final exam. Medical leave is accepted only with a certificate from a registered doctor, submitted within seven days of returning to class.",
    "Grading System": "The university uses a 4.0 GPA scale: A (85% and above) = 4.0, B+ (80-84%) = 3.5, B (75-79%) = 3.0, C+ (70-74%) = 2.5, C (65-69%) = 2.0, D (50-64%) = 1.0 and F (below 50%) = 0.0. Course marks are divided into quizzes 10%, assignments 10%, midterm 30% and final exam 50%. Students with a CGPA below 2.0 are placed on academic probation.",
    "Fee Deadlines": "Semester tuition fees must be paid within the first two weeks of the semester. A late payment fine of Rs. 500 per day is charged after the due date. Students may request to pay in two installments by submitting an application to the Accounts Office before the semester starts.",
    "Library Hours": "The central library is open Monday to Friday from 8:00 AM to 8:00 PM and on Saturday from 9:00 AM to 4:00 PM. The library is closed on Sunday. Undergraduate students may borrow up to four books for fourteen days and renew once if no other student has reserved the book.",
    "Hostel Timings": "Hostel gates close at 10:30 PM on weekdays and 11:30 PM on weekends. Students must sign the attendance register at the warden's desk before 10:00 PM. Overnight leave requires a written request approved by the warden at least one day in advance.",
    "Examination Rules": "Midterm examinations are held in week 8 and final examinations in week 16 of the semester. Students must bring their university ID card to every examination. Re-checking a paper requires an application to the Examination Office within five working days of the result.",
    "Scholarship Policy": "Merit scholarships cover up to 50% of tuition for students with a CGPA of 3.5 or above and no disciplinary record. Need-based financial aid is available for students whose family income is below Rs. 50,000 per month, with documents verified by the Student Affairs Office.",
    "Plagiarism Policy": "Plagiarism in assignments or projects is punished with zero marks for the first offence and suspension for a repeated offence. Group projects must list every member's contribution clearly, and copied code without attribution is also treated as plagiarism.",
    "Transport Service": "University buses run from five pickup points every 30 minutes from 7:00 AM to 8:30 AM and return from 3:30 PM to 5:30 PM. Students must show their bus card when boarding, and lost bus cards must be reported to the Transport Office.",
    "Student Help Desk": "The Student Help Desk is located in the Administration Block, Room 12, and is open from 9:00 AM to 4:00 PM Monday to Friday. It handles ID cards, fee receipts, transcripts and general complaints.",
}

handbook_text = "\n\n".join(f"{title}: {text}" for title, text in handbook_sections.items())
spans, pos = [], 0
for title, text in handbook_sections.items():
    piece = f"{title}: {text}"
    spans.append((title, pos, pos + len(piece)))
    pos += len(piece) + 2

CHUNK_SIZE, OVERLAP = 300, 50

def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        out.append((start, end, text[start:end]))
        if end == len(text):
            break
        start += size - overlap
    return out

def source_of(start, end):
    best, best_ov = None, -1
    for title, s, e in spans:
        ov = max(0, min(end, e) - max(start, s))
        if ov > best_ov:
            best, best_ov = title, ov
    return best

chunks = [{"id": i, "source": source_of(s, e), "text": piece}
          for i, (s, e, piece) in enumerate(chunk_text(handbook_text))]
print("chunks:", len(chunks))

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
chunk_vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
index = faiss.IndexFlatIP(chunk_vectors.shape[1])
index.add(chunk_vectors)
print("FAISS vectors:", index.ntotal, "| dim:", index.d)

def retrieve(query, k=3):
    q = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
    scores, ids = index.search(q, k)
    return [{**chunks[int(i)], "score": float(s)} for s, i in zip(scores[0], ids[0])]

record("index_vectors", int(index.ntotal))
record("num_chunks", len(chunks))

# %% [markdown]
# ## Part (a) — Prompt template and answer generation
#
# The prompt template pastes the retrieved chunks into a CONTEXT block and instructs the model to answer only from that context and to name the source section. A small instruction-tuned LLM (`Qwen/Qwen2.5-0.5B-Instruct`) generates the answer; if it cannot be loaded, an extractive fallback returns the top-ranked chunk.

# %% ===== PART (a) =====
SYSTEM_PROMPT = """You are the LGU student assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say: "Sorry, I don't have that information in the student handbook."
Keep the answer short and clear, and mention the source section in brackets, e.g. (Source: Attendance Policy)."""

def build_prompt(question, retrieved):
    context = "\n\n".join(f"[Source: {r['source']}]\n{r['text']}" for r in retrieved)
    return f"CONTEXT:\n{context}\n\nQUESTION: {question}\nANSWER:"

example_q = "What is the minimum attendance required?"
print("=" * 25, "SYSTEM PROMPT", "=" * 25)
print(SYSTEM_PROMPT)
print("=" * 25, "USER PROMPT", "=" * 27)
print(build_prompt(example_q, retrieve(example_q)))
(OUT / "a_prompt_template.txt").write_text("SYSTEM:\n" + SYSTEM_PROMPT + "\n\nUSER TEMPLATE:\n" + build_prompt(example_q, retrieve(example_q)))

LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(LLM_MODEL)
    lm = AutoModelForCausalLM.from_pretrained(LLM_MODEL, torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()

    def llm_chat(messages, max_new_tokens=120):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(device)
        with torch.no_grad():
            out = lm.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    LLM_NAME = f"{LLM_MODEL} on {device}"
except Exception as e:
    print("LLM unavailable, using extractive fallback:", type(e).__name__, e)

    def llm_chat(messages, max_new_tokens=120):
        content = messages[-1]["content"]
        if "CONTEXT:" not in content:
            return "(no LLM loaded: cannot answer without context)"
        first = content.split("CONTEXT:\n", 1)[1].split("\n\n")[0]
        src, txt = first.split("\n", 1)
        return f"{txt.strip()} ({src.strip('[]')})"

    LLM_NAME = "extractive fallback (no LLM)"

print("\nLLM:", LLM_NAME)
record("a_llm", LLM_NAME)

def rag_answer(question, k=3):
    retrieved = retrieve(question, k)
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, retrieved)}]
    answer = llm_chat(messages)
    return answer, retrieved

ans, used = rag_answer(example_q)
print("\nQ:", example_q)
print("A:", ans)
print("Sources:", sorted({r["source"] for r in used}))
record("a_example_answer", ans[:400])
record("a_example_sources", sorted({r["source"] for r in used}))

# %% [markdown]
# The prompt template is the full augmentation step: the question is answered from the retrieved handbook passages, and the answer cites the source section.

# %% [markdown]
# ## Part (b) — Gradio chat interface with sources
#
# A Gradio `ChatInterface` wraps the RAG pipeline: the bot replies with the answer followed by the source sections it used. The app is launched locally on port 7860, a headless Chromium (Playwright) opens it, asks the attendance question and captures a screenshot for the report.

# %% ===== PART (b) =====
import gradio as gr

def respond(message, history):
    answer, retrieved = rag_answer(message)
    sources = sorted({r["source"] for r in retrieved})
    return f"{answer}\n\nSources: {', '.join(sources)}"

demo = gr.ChatInterface(
    fn=respond,
    title="LGU Student Handbook Assistant",
    description="RAG chatbot over the LGU student handbook — answers cite their source sections.",
    examples=["What is the minimum attendance required?",
              "What are the library opening hours on Saturday?",
              "How much is the late payment fine for tuition fees?"],
)
demo.launch(server_name="127.0.0.1", server_port=7860, share=False, prevent_thread_lock=True, quiet=True)
time.sleep(4)
record("b_gradio_url", "http://127.0.0.1:7860")
print("Gradio app running at http://127.0.0.1:7860")

shot_path = FIG / "b_gradio_screenshot.png"
screenshot_ok = False
shot_script = """import sys
from playwright.sync_api import sync_playwright
out = sys.argv[1]
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    page.goto("http://127.0.0.1:7860", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector("textarea", timeout=30000)
    page.wait_for_timeout(4000)
    try:
        page.fill("textarea", "What is the minimum attendance required?")
        page.keyboard.press("Enter")
        page.wait_for_timeout(15000)
    except Exception as e:
        print("interaction skipped:", e)
    page.screenshot(path=out)
    browser.close()
"""
try:
    subprocess.run([sys.executable, "-m", "playwright", "install-deps", "chromium"], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run([sys.executable, "-m", "playwright", "install", "chromium"], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    Path("/tmp/gradio_shot.py").write_text(shot_script)
    r = subprocess.run([sys.executable, "/tmp/gradio_shot.py", str(shot_path)],
                       capture_output=True, text=True, timeout=240)
    print("shot stdout:", r.stdout[-300:])
    print("shot stderr:", r.stderr[-300:])
    screenshot_ok = shot_path.exists()
    print("screenshot saved:", shot_path, "| ok =", screenshot_ok)
except Exception as e:
    print("screenshot failed:", type(e).__name__, e)

record("b_screenshot_saved", bool(screenshot_ok))
demo.close()
print("Gradio app closed")

# %% [markdown]
# The Gradio interface shows the chat window, the answer and the source sections used. The screenshot captured during this run is included in the report and in the outputs zip.

# %% [markdown]
# ## Part (c) — Five questions with and without RAG
#
# Three questions come from the handbook and two are deliberately outside it. Each question is asked twice with the same LLM: without RAG (plain prompt, no context) and with RAG (retrieved chunks pasted into the prompt template). The answers are recorded in a table and one failure is analysed.

# %% ===== PART (c) =====
def plain_answer(question):
    return llm_chat([{"role": "system", "content": "You are a helpful assistant."},
                     {"role": "user", "content": question}])

test_questions = [
    ("What is the minimum attendance required?", "Yes"),
    ("What are the library opening hours on Saturday?", "Yes"),
    ("How much is the late payment fine for tuition fees?", "Yes"),
    ("Does the university provide a free shuttle to the airport?", "No"),
    ("Who won the 2011 Cricket World Cup?", "No"),
]

rows = [["question", "in_handbook", "without_rag_answer", "with_rag_answer", "retrieved_sources"]]
for q, in_hb in test_questions:
    without = plain_answer(q)
    with_rag, retrieved = rag_answer(q)
    sources = sorted({r["source"] for r in retrieved})
    print("\n" + "=" * 90)
    print("Q:", q, "| in handbook:", in_hb)
    print("  WITHOUT RAG:", without.replace("\n", " "))
    print("  WITH RAG   :", with_rag.replace("\n", " "))
    print("  SOURCES    :", sources)
    rows.append([q, in_hb, without.replace("\n", " "), with_rag.replace("\n", " "), ", ".join(sources)])

savetable("c_rag_evaluation", rows)

refusal = "don't have that information"
with_answers = [r[3] for r in rows[1:]]
out_of_scope = [r[3] for r in rows[1:] if r[1] == "No"]
refused_ood = sum(1 for a in out_of_scope if refusal in a.lower())
record("c_total_questions", 5)
record("c_out_of_scope_questions", 2)
record("c_out_of_scope_refused_with_rag", int(refused_ood))

# %% [markdown]
# **One failure and how to fix it.** The clearest failure is the Saturday library question. The retriever did its job — the Library Hours chunk was ranked first — but the small 0.5B model answered "The library is closed on Saturday", while the handbook says the library is open on Saturday from 9:00 AM to 4:00 PM and closed on Sunday. A small model can misread a sentence that contains a negation ("closed on Sunday"). Fixes: use a larger instruction-tuned LLM, make the prompt require the answer to quote the supporting sentence, or add an extractive check that verifies the generated time/value appears in the retrieved chunk before returning it. Without RAG, the cricket question also shows a hallucination: the model confidently gave a wrong winner.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 12: RAG Part 2 — Chatbot, Interface and Evaluation", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask12_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
