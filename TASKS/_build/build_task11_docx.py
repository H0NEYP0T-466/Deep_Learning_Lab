#!/usr/bin/env python3
"""Build Fall-23-BSCS-466_LabTask11.docx from the run outputs."""
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import docx_kit as K

out_dir = Path(sys.argv[1])
out_docx = Path(sys.argv[2])
M = json.loads((out_dir / "metrics.json").read_text())
FIG, TAB = out_dir / "figures", out_dir / "tables"

HANDBOOK = [
    ("Attendance Policy", "Students must maintain at least 75% attendance in every course to sit the final examination. A student whose attendance falls below 75% receives an SA (short attendance) grade and is not allowed to take the final exam. Medical leave is accepted only with a certificate from a registered doctor, submitted within seven days of returning to class."),
    ("Grading System", "The university uses a 4.0 GPA scale: A (85% and above) = 4.0, B+ (80-84%) = 3.5, B (75-79%) = 3.0, C+ (70-74%) = 2.5, C (65-69%) = 2.0, D (50-64%) = 1.0 and F (below 50%) = 0.0. Course marks are divided into quizzes 10%, assignments 10%, midterm 30% and final exam 50%. Students with a CGPA below 2.0 are placed on academic probation."),
    ("Fee Deadlines", "Semester tuition fees must be paid within the first two weeks of the semester. A late payment fine of Rs. 500 per day is charged after the due date. Students may request to pay in two installments by submitting an application to the Accounts Office before the semester starts."),
    ("Library Hours", "The central library is open Monday to Friday from 8:00 AM to 8:00 PM and on Saturday from 9:00 AM to 4:00 PM. The library is closed on Sunday. Undergraduate students may borrow up to four books for fourteen days and renew once if no other student has reserved the book."),
    ("Hostel Timings", "Hostel gates close at 10:30 PM on weekdays and 11:30 PM on weekends. Students must sign the attendance register at the warden's desk before 10:00 PM. Overnight leave requires a written request approved by the warden at least one day in advance."),
    ("Examination Rules", "Midterm examinations are held in week 8 and final examinations in week 16 of the semester. Students must bring their university ID card to every examination. Re-checking a paper requires an application to the Examination Office within five working days of the result."),
    ("Scholarship Policy", "Merit scholarships cover up to 50% of tuition for students with a CGPA of 3.5 or above and no disciplinary record. Need-based financial aid is available for students whose family income is below Rs. 50,000 per month, with documents verified by the Student Affairs Office."),
    ("Plagiarism Policy", "Plagiarism in assignments or projects is punished with zero marks for the first offence and suspension for a repeated offence. Group projects must list every member's contribution clearly, and copied code without attribution is also treated as plagiarism."),
    ("Transport Service", "University buses run from five pickup points every 30 minutes from 7:00 AM to 8:30 AM and return from 3:30 PM to 5:30 PM. Students must show their bus card when boarding, and lost bus cards must be reported to the Transport Office."),
    ("Student Help Desk", "The Student Help Desk is located in the Administration Block, Room 12, and is open from 9:00 AM to 4:00 PM Monday to Friday. It handles ID cards, fee receipts, transcripts and general complaints."),
]

doc = K.new_document()
K.header_footer(doc, "11", "RAG Part 1: Chunking, Embeddings and Retrieval")
K.cover(doc, "11", "RAG Part 1: Chunking, Embeddings and Retrieval")

K.heading(doc, "Objective")
K.para(doc, "Build the retrieval half of a RAG system and check that it finds the right text.", align="justify")
K.para(doc, "**Scenario.** LGU wants a chatbot that answers student questions from the student handbook. A short handbook text of about ten rules (attendance, grading, fee deadlines, library hours, hostel timings, etc.) is used as the knowledge base.", align="justify")
K.para(doc, "The notebook was executed end-to-end; the outputs quoted below were read from the run's outputs zip.", size=10, italic=True)

# ---------------------------------------------------------------- handbook
K.heading(doc, "The LGU student handbook (10 rules)")
for title, text in HANDBOOK:
    K.para(doc, f"**{title}.** {text}", size=10, align="justify", space_after=3)
K.para(doc, f"The complete handbook text is {M['handbook_chars']} characters long across {M['handbook_rules']} rules.", size=10, italic=True)

# ---------------------------------------------------------------- part a
K.heading(doc, "Part (a) — Chunking with ~300 characters and 50 characters of overlap")
K.para(doc, f"The handbook was cut with a sliding window of {M['a_chunk_size']} characters and {M['a_overlap']} characters of overlap, producing **{M['a_num_chunks']} chunks** (lengths between {M['a_chunk_len_min']} and {M['a_chunk_len_max']} characters). Each chunk is tagged with the handbook rule it overlaps most.", align="justify")
K.code_block(doc, '''def chunk_text(text, size=300, overlap=50):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start += size - overlap
    return chunks''')
with open(TAB / "a_chunks.csv", newline="") as f:
    chunk_rows = list(csv.reader(f))[1:]
K.para(doc, "**Two example chunks**", space_after=2)
for r in chunk_rows[:2]:
    K.para(doc, f"Chunk {r[0]} — source: {r[1]} — {r[4]} characters:", size=10, space_after=1)
    K.code_block(doc, r[5], size=8)
K.para(doc, "The tail of chunk 0 reappears at the start of chunk 1 — the 50-character overlap keeps rules that cross a chunk boundary intact.", align="justify")

K.para(doc, "**All chunks**", space_after=2)
short = [["id", "source", "chars", "text (first 70 chars)"]]
for r in chunk_rows:
    short.append([r[0], r[1], r[4], r[5][:70] + ("..." if len(r[5]) > 70 else "")])
K.table(doc, short, font_size=8, col_widths=[1.0, 3.4, 1.2, 10.4])

# ---------------------------------------------------------------- part b
K.heading(doc, "Part (b) — Embeddings and cosine-similarity heatmap")
K.para(doc, f"Every chunk was embedded with `sentence-transformers/all-MiniLM-L6-v2` ({M['b_embedding_dim']}-dimensional, L2-normalised). Three questions were embedded with the same model and their cosine similarity against every chunk was computed and plotted as a heatmap.", align="justify")
with open(TAB / "b_similarity.csv", newline="") as f:
    sim_rows = list(csv.reader(f))
# transpose so chunks are rows and questions are columns
header, body = sim_rows[0], sim_rows[1:]
trans = [["chunk", "source", "Q1 attendance", "Q2 library", "Q3 late fee"]]
for j in range(1, len(header)):
    cid = header[j].replace("chunk_", "")
    src = next((r[1] for r in chunk_rows if r[0] == cid), "")
    trans.append([cid, src, body[0][j], body[1][j], body[2][j]])
K.para(doc, "**Cosine similarity — questions vs chunks**", space_after=2)
K.table(doc, trans, font_size=8.2, col_widths=[1.2, 4.2, 2.7, 2.7, 2.7])
K.figure(doc, FIG / "b_similarity_heatmap.png", "Figure 1 — Heatmap of cosine similarity for the three questions against every chunk.")
K.para(doc, f"Each question peaks on the chunk that contains its rule: Q1 on chunk {M['b_q1_top_chunk']} ({M['b_q1_top_source']}, score {M['b_q1_top_score']:.4f}), Q2 on chunk {M['b_q2_top_chunk']} ({M['b_q2_top_source']}, score {M['b_q2_top_score']:.4f}) and Q3 on chunk {M['b_q3_top_chunk']} ({M['b_q3_top_source']}, score {M['b_q3_top_score']:.4f}).", align="justify")

# ---------------------------------------------------------------- part c
K.heading(doc, "Part (c) — FAISS index and top-3 retrieval")
K.para(doc, f"A FAISS `IndexFlatIP` holds all {M['c_index_vectors']} chunk vectors ({M['b_embedding_dim']}-dimensional, inner product = cosine for normalised vectors). The query \"{M['c_query']}\" was embedded and searched.", align="justify")
K.code_block(doc, '''index = faiss.IndexFlatIP(chunk_vectors.shape[1])
index.add(chunk_vectors)
scores, ids = index.search(q_vec, 3)''')
K.para(doc, "**Top-3 retrieved chunks**", space_after=2)
with open(TAB / "c_retrieval_top3.csv", newline="") as f:
    ret_rows = list(csv.reader(f))
ret_display = [ret_rows[0][:4] + ["text (first 110 chars)"]]
for r in ret_rows[1:]:
    ret_display.append(r[:4] + [r[4][:110] + ("..." if len(r[4]) > 110 else "")])
K.table(doc, ret_display, font_size=8.2, col_widths=[1.0, 1.3, 1.4, 3.2, 9.1])
K.figure(doc, FIG / "c_top3_scores.png", "Figure 2 — FAISS similarity scores of the top-3 retrieved chunks.", width_in=5.2)
correct = "Yes" if M["c_top1_has_answer"] else "No"
K.para(doc, f"**Are the retrieved chunks correct?** {correct} for the top-1 result: chunk {M['c_top1_chunk']} from **{M['c_top1_source']}** scores {M['c_top1_score']:.4f} and contains the exact rule (at least 75% attendance). Ranks 2 and 3 are lower-scoring chunks from {', '.join(M['c_top3_sources'][1:])} — related text that does not contain the answer (the hostel chunk mentions an \"attendance register\"). The correct passage is ranked first, so the retrieval half of the RAG pipeline finds the right text for this handbook.", align="justify")

# ---------------------------------------------------------------- conclusion
K.heading(doc, "Conclusion")
K.para(doc, f"The {M['handbook_chars']}-character handbook was split into {M['a_num_chunks']} overlapping chunks ({M['a_chunk_size']}/{M['a_overlap']} characters), embedded with all-MiniLM-L6-v2 ({M['b_embedding_dim']} dimensions) and indexed in FAISS. The cosine-similarity heatmap peaked on the correct chunk for all three questions, and the top-3 retrieval for the attendance question returned the Attendance Policy chunk first ({M['c_top1_score']:.4f}) with the correct 75% rule.", align="justify")

out_docx.parent.mkdir(parents=True, exist_ok=True)
doc.save(out_docx)
print("wrote", out_docx)
