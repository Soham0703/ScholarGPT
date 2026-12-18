"""Phase 0 Memory Feasibility Benchmark for 512 MB Linux Container."""

from __future__ import annotations

import gc
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
import pdfplumber
import psutil
import pypdfium2 as pdfium
from fastapi import FastAPI
from fastapi.testclient import TestClient
from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest
from rank_bm25 import BM25Okapi


def read_mem_mb() -> dict[str, float]:
    """Return current RSS and Linux kernel high-water mark (VmHWM) in MiB."""
    proc = psutil.Process(os.getpid())
    rss_mb = proc.memory_info().rss / (1024 * 1024)
    vm_hwm_mb = rss_mb
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                kb = int(line.split()[1])
                vm_hwm_mb = kb / 1024.0
                break
    return {"rss_mb": round(rss_mb, 2), "vmhwm_mb": round(vm_hwm_mb, 2)}


def parse_pdf_selective(pdf_path: Path) -> list[dict]:
    """Parse PDF with pypdfium2 and selective pdfplumber on table-like pages."""
    pages_out: list[dict] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    table_candidate_indices: list[int] = []

    for idx in range(len(doc)):
        page = doc[idx]
        textpage = page.get_textpage()
        text = textpage.get_text_range()
        textpage.close()
        page.close()
        pages_out.append({"paper": pdf_path.name, "page": idx + 1, "text": text})
        # Heuristic: trigger pdfplumber selectively on pages mentioning Table/Results or dense numbers
        if ("Table " in text or "Tab." in text) and len(table_candidate_indices) < 4:
            table_candidate_indices.append(idx)
    doc.close()

    if table_candidate_indices:
        with pdfplumber.open(str(pdf_path)) as plumber_doc:
            for idx in table_candidate_indices:
                p = plumber_doc.pages[idx]
                tables = p.extract_tables() or []
                if tables:
                    table_text = "\n".join(
                        " | ".join((cell or "").replace("\n", " ") for cell in row)
                        for tbl in tables
                        for row in tbl
                    )
                    pages_out[idx]["text"] += f"\n[TABLE]\n{table_text}"
                p.flush_cache()
        gc.collect()
    return pages_out


def chunk_pages(pages: list[dict], chunk_words: int = 240, overlap: int = 40) -> list[dict]:
    """Word-bounded chunking preserving paper + page metadata."""
    chunks: list[dict] = []
    for p in pages:
        words = p["text"].split()
        step = max(1, chunk_words - overlap)
        for i in range(0, len(words), step):
            seg = " ".join(words[i : i + chunk_words])
            if len(seg.strip()) < 40:
                continue
            chunks.append(
                {
                    "id": len(chunks),
                    "paper": p["paper"],
                    "page": p["page"],
                    "text": seg,
                }
            )
    return chunks


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9\-]+", text.lower())


def main() -> None:
    mode = os.environ.get("BENCHMARK_MODE", "primary")
    pdf_dir = Path(os.environ.get("PDF_DIR", "/app/test_pdfs"))
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        raise RuntimeError(f"No PDF files found in {pdf_dir}")

    print(f"=== BENCHMARK_MODE={mode} | PDFs={[p.name for p in pdfs]} ===")
    t0 = time.perf_counter()
    print(f"[0] Idle baseline (FastAPI imported): {read_mem_mb()}")

    embedder = None
    if mode == "primary":
        t_emb = time.perf_counter()
        embedder = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
        list(embedder.embed(["warmup embedding query"]))
        gc.collect()
        print(
            f"[1] FastEmbed (bge-small-en-v1.5) init+warmup: "
            f"{read_mem_mb()} | elapsed={time.perf_counter() - t_emb:.2f}s"
        )

    t_rrk = time.perf_counter()
    ranker = Ranker(model_name="ms-marco-TinyBERT-L-2-v2", cache_dir="/app/.cache/flashrank")
    ranker.rerank(
        RerankRequest(
            query="dense passage retrieval",
            passages=[{"id": 0, "text": "Dense passage retrieval uses dual encoders."}],
        )
    )
    gc.collect()
    print(
        f"[2] FlashRank (ms-marco-TinyBERT-L-2-v2) init+warmup: "
        f"{read_mem_mb()} | elapsed={time.perf_counter() - t_rrk:.2f}s"
    )

    t_parse = time.perf_counter()
    all_pages: list[dict] = []
    for pdf in pdfs:
        all_pages.extend(parse_pdf_selective(pdf))
    chunks = chunk_pages(all_pages)
    gc.collect()
    print(
        f"[3] PDF parsing ({len(all_pages)} pages -> {len(chunks)} chunks): "
        f"{read_mem_mb()} | elapsed={time.perf_counter() - t_parse:.2f}s"
    )

    t_idx = time.perf_counter()
    texts = [c["text"] for c in chunks]
    if embedder is not None:
        vectors = np.array(list(embedder.embed(texts, batch_size=8)), dtype="float32")
    else:
        # Simulate Fallback Profile A (384-d vectors returned from API)
        rng = np.random.default_rng(42)
        vectors = rng.standard_normal((len(texts), 384), dtype="float32")
    faiss.normalize_L2(vectors)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    bm25 = BM25Okapi([tokenize(t) for t in texts])
    gc.collect()
    print(
        f"[4] FAISS + BM25 index build ({len(chunks)} vectors): "
        f"{read_mem_mb()} | elapsed={time.perf_counter() - t_idx:.2f}s"
    )

    app = FastAPI()

    @app.post("/query")
    def run_query(q: str = "How does dense passage retrieval compare to BM25?") -> dict:
        if embedder is not None:
            q_vec = np.array(list(embedder.embed([q])), dtype="float32")
        else:
            q_vec = np.ones((1, 384), dtype="float32")
        faiss.normalize_L2(q_vec)
        _, dense_idx = index.search(q_vec, 20)
        bm25_scores = bm25.get_scores(tokenize(q))
        bm25_idx = np.argsort(bm25_scores)[::-1][:20]

        rrf_scores: dict[int, float] = {}
        for rank, idx in enumerate(dense_idx[0]):
            if idx >= 0:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)
        for rank, idx in enumerate(bm25_idx):
            rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank + 1)

        top_candidates = [idx for idx, _ in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:20]]
        passages = [{"id": idx, "text": chunks[idx]["text"]} for idx in top_candidates]
        reranked = ranker.rerank(RerankRequest(query=q, passages=passages))[:6]
        return {"top_ids": [r["id"] for r in reranked]}

    client = TestClient(app)
    t_q = time.perf_counter()
    queries = [
        "How does DPR encode questions and passages?",
        "What datasets are used to evaluate Fusion-in-Decoder?",
        "Compare BM25 recall and dense retrieval accuracy.",
    ]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(client.post, "/query", params={"q": q}) for q in queries]
        for fut in futures:
            assert fut.result().status_code == 200
    print(
        f"[5] Concurrent query execution (2 workers, 3 queries): "
        f"{read_mem_mb()} | elapsed={time.perf_counter() - t_q:.2f}s"
    )

    # Simulate worst-case: 1 PDF parse + 1 query concurrently
    t_conc = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_parse = pool.submit(parse_pdf_selective, pdfs[0])
        f_query = pool.submit(client.post, "/query", params={"q": queries[0]})
        f_parse.result()
        assert f_query.result().status_code == 200
    gc.collect()
    print(
        f"[6] Combined peak (concurrent PDF parse + query): "
        f"{read_mem_mb()} | elapsed={time.perf_counter() - t_conc:.2f}s"
    )
    print(f"=== TOTAL BENCHMARK ELAPSED: {time.perf_counter() - t0:.2f}s ===")


if __name__ == "__main__":
    main()
