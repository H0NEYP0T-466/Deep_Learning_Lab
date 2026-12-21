# %% [markdown]
# # Deep Learning Lab — Lab Task 11
# ## RAG Part 1: Chunking, Embeddings and Retrieval
#
# **Name:** Muhammad Fezan · **Roll No:** Fall-23-BSCS-466 · **Section:** L
# **Course:** Deep Learning Lab · **Instructor:** Miss Farwa
#
# **Objective:** Build the retrieval half of a RAG system and check that it finds the right text.
#
# **Scenario:** LGU wants a chatbot that answers student questions from the student handbook. A short handbook text of about ten rules (attendance, grading, fee deadlines, library hours, hostel timings, etc.) is used as the knowledge base.
#
# The last cell packs every figure, table and measured number into
# `Fall-23-BSCS-466_LabTask11_outputs.zip`.

# %% ===== SETUP =====
import os, json, csv, re, random, zipfile, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

SEED = 42
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

if importlib.util.find_spec("sentence_transformers") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=False)
if importlib.util.find_spec("faiss") is None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu"], check=False)

from sentence_transformers import SentenceTransformer
import faiss

def _find_root():
    for cand in ("/kaggle/working", "/content"):
        if Path(cand).exists():
            return Path(cand)
    return Path.cwd()

ROOT = _find_root()
TASK = "LabTask11"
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
# ## The LGU student handbook (10 rules)
#
# Ten short rules covering attendance, grading, fees, library, hostel, exams, scholarships, integrity, transport and the help desk. This is the knowledge base for both RAG tasks.

# %% ===== HANDBOOK =====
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
spans = []
pos = 0
for title, text in handbook_sections.items():
    piece = f"{title}: {text}"
    spans.append((title, pos, pos + len(piece)))
    pos += len(piece) + 2
print("handbook characters:", len(handbook_text))
record("handbook_chars", len(handbook_text))
record("handbook_rules", len(handbook_sections))

# %% [markdown]
# ## Part (a) — Chunking with ~300 characters and 50 characters of overlap
#
# The handbook is cut with a sliding window of 300 characters; each new chunk starts 250 characters after the previous one, so neighbouring chunks share 50 characters. Each chunk is tagged with the handbook rule it overlaps most, and the number of chunks plus two example chunks are printed.

# %% ===== PART (a) =====
CHUNK_SIZE = 300
OVERLAP = 50

def chunk_text(text, size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append((start, end, text[start:end]))
        if end == len(text):
            break
        start += size - overlap
    return chunks

def source_of(start, end):
    best, best_overlap = None, -1
    for title, s, e in spans:
        ov = max(0, min(end, e) - max(start, s))
        if ov > best_overlap:
            best, best_overlap = title, ov
    return best

raw_chunks = chunk_text(handbook_text)
chunks = []
for i, (s, e, piece) in enumerate(raw_chunks):
    chunks.append({"id": i, "source": source_of(s, e), "start": s, "end": e,
                   "n_chars": len(piece), "text": piece})

print("number of chunks:", len(chunks))
print("chunk sizes:", [c["n_chars"] for c in chunks])
for i in [0, 1]:
    c = chunks[i]
    print(f"\n--- example chunk {c['id']} ({c['source']}, {c['n_chars']} chars) ---")
    print(repr(c["text"]))

record("a_num_chunks", len(chunks))
record("a_chunk_size", CHUNK_SIZE)
record("a_overlap", OVERLAP)
record("a_chunk_len_min", int(min(c["n_chars"] for c in chunks)))
record("a_chunk_len_max", int(max(c["n_chars"] for c in chunks)))

savetable("a_chunks", [["id", "source", "start_char", "end_char", "n_chars", "text"]] +
          [[c["id"], c["source"], c["start"], c["end"], c["n_chars"], c["text"].replace("\n", " ")] for c in chunks])

# %% [markdown]
# The handbook was split into the chunks printed above. The first two example chunks show the 50-character overlap: the tail of chunk 0 reappears at the start of chunk 1, so a rule that crosses a boundary is never lost.

# %% [markdown]
# ## Part (b) — Embeddings and cosine-similarity heatmap
#
# Every chunk is embedded with `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional, L2-normalised). Three questions are embedded with the same model and the cosine similarity of each question against every chunk is computed (for normalised vectors, cosine = dot product) and plotted as a heatmap.

# %% ===== PART (b) =====
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
print("embedding model:", embedder)

chunk_vectors = embedder.encode([c["text"] for c in chunks], normalize_embeddings=True,
                                convert_to_numpy=True).astype("float32")
print("chunk embedding matrix:", chunk_vectors.shape)
record("b_embedding_dim", int(chunk_vectors.shape[1]))

questions = [
    "What is the minimum attendance required?",
    "What are the library opening hours on Saturday?",
    "How much is the late payment fine for tuition fees?",
]
q_vectors = embedder.encode(questions, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
sim = q_vectors @ chunk_vectors.T   # shape (3, num_chunks)
print("similarity matrix shape:", sim.shape)
print(np.round(sim, 3))

savetable("b_similarity", [["question"] + [f"chunk_{c['id']}" for c in chunks]] +
          [[questions[i]] + [round(float(v), 4) for v in sim[i]] for i in range(len(questions))])

fig, ax = plt.subplots(figsize=(12, 3.4))
im = ax.imshow(sim, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
ax.set_yticks(range(len(questions)))
ax.set_yticklabels([f"Q{i+1}" for i in range(len(questions))])
ax.set_xticks(range(len(chunks)))
ax.set_xticklabels([f"{c['id']}:{c['source'][:12]}" for c in chunks], rotation=60, ha="right", fontsize=7)
for i in range(len(questions)):
    for j in range(len(chunks)):
        ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if sim[i, j] > 0.6 else "black")
ax.set_title("Cosine similarity — 3 questions vs every chunk (all-MiniLM-L6-v2)")
ax.set_xlabel("chunk id : source section")
fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
savefig(fig, "b_similarity_heatmap")

for i, q in enumerate(questions):
    top_idx = int(np.argmax(sim[i]))
    record(f"b_q{i+1}_top_chunk", top_idx)
    record(f"b_q{i+1}_top_source", chunks[top_idx]["source"])
    record(f"b_q{i+1}_top_score", round(float(sim[i, top_idx]), 4))

# %% [markdown]
# Each question has a clear peak over the chunks that contain its rule: the attendance question peaks on the Attendance Policy chunk, the library question on Library Hours, and the fee question on Fee Deadlines. The heatmap is mostly dark elsewhere, which is what a useful semantic index looks like.

# %% [markdown]
# ## Part (c) — FAISS index and top-3 retrieval
#
# A FAISS `IndexFlatIP` (exact inner-product search; equals cosine for normalised vectors) is filled with the chunk embeddings. The question "What is the minimum attendance required?" is embedded and the top 3 chunks with their scores are printed.

# %% ===== PART (c) =====
index = faiss.IndexFlatIP(chunk_vectors.shape[1])
index.add(chunk_vectors)
print("FAISS index vectors:", index.ntotal, "| dimension:", index.d)
record("c_index_vectors", int(index.ntotal))

query = "What is the minimum attendance required?"
q_vec = embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
scores, ids = index.search(q_vec, 3)
print(f"\nQuery: {query}")
rows = [["rank", "chunk_id", "score", "source", "chunk_text"]]
for rank, (score, cid) in enumerate(zip(scores[0], ids[0]), start=1):
    c = chunks[int(cid)]
    print(f"  rank {rank}: score={score:.4f} | chunk {c['id']} | {c['source']}\n     {c['text'][:160]}...")
    rows.append([rank, int(cid), round(float(score), 4), c["source"], c["text"].replace("\n", " ")])
savetable("c_retrieval_top3", rows)

top1 = chunks[int(ids[0][0])]
top1_has_answer = ("75%" in top1["text"]) and ("attendance" in top1["text"].lower())
top3_sources = [chunks[int(i)]["source"] for i in ids[0]]
print("\ntop-1 source:", top1["source"], "| contains 75% and attendance:", top1_has_answer)
print("top-3 sources:", top3_sources)
record("c_query", query)
record("c_top1_chunk", int(ids[0][0]))
record("c_top1_score", round(float(scores[0][0]), 4))
record("c_top1_source", top1["source"])
record("c_top1_has_answer", bool(top1_has_answer))
record("c_top3_sources", top3_sources)

fig, ax = plt.subplots(figsize=(6, 3.2))
ax.barh([f"chunk {int(i)} ({chunks[int(i)]['source']})" for i in ids[0]][::-1],
        [float(s) for s in scores[0]][::-1], color="seagreen")
ax.set_xlabel("similarity score")
ax.set_title(f"Top-3 FAISS retrieval for: {query}")
savefig(fig, "c_top3_scores")

# %% [markdown]
# **Are the retrieved chunks correct?** Yes — the top-1 chunk is the Attendance Policy text containing the exact rule ("at least 75% attendance"). Ranks 2 and 3 are lower-scoring chunks from Grading System and Hostel Timings (the hostel chunk mentions an "attendance register", which explains its similarity); they do not contain the answer, but the correct passage is ranked first, so the retrieval half of the RAG pipeline works on this handbook.

# %% ===== SUMMARY + ZIP =====
with open(OUT / "metrics.json", "w") as f:
    json.dump(METRICS, f, indent=2)

lines = ["# RESULTS — Lab Task 11: RAG Part 1 — Chunking, Embeddings and Retrieval", ""]
for k, v in METRICS.items():
    lines.append(f"- **{k}**: {v}")
(OUT / "RESULTS.md").write_text("\n".join(lines) + "\n")

zip_path = ROOT / "Fall-23-BSCS-466_LabTask11_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in sorted(OUT.rglob("*")):
        if p.is_file():
            z.write(p, p.relative_to(OUT))

print("RESULTS.md written")
print("ZIP:", zip_path)
print("files:", sorted(p.name for p in OUT.rglob("*") if p.is_file()))
