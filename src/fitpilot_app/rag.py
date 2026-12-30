from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from langchain_openai import OpenAIEmbeddings

from fitpilot_app.config import settings
from fitpilot_app.schemas import RagChunk

logger = logging.getLogger(__name__)

# 领域同义词扩展表（仅在 Embedding 不可用降级为 TF-IDF 时生效）
DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "肩疼": ["肩前侧", "肩峰撞击", "三角肌前束", "肩关节", "面拉"],
    "肩膀疼": ["肩前侧", "肩峰撞击", "三角肌前束", "卧推"],
    "腰疼": ["下背", "腰椎", "腹内压", "圆背", "硬拉", "深蹲"],
    "膝盖疼": ["膝盖内扣", "臀中肌", "深蹲", "脚尖"],
    "加重量": ["渐进超负荷", "双渐进", "下次训练", "RPE"],
    "计划": ["四分化", "胸背肩腿", "有氧", "容量"],
    "热身": ["动态热身", "递进热身", "恢复", "蛋白质"],
    "背阔肌": ["引体向上", "高位下拉", "划船", "肩胛骨"],
}


def _tokenize_lexical(text: str) -> list[str]:
    lowered = text.lower()
    en_words = re.findall(r"[a-z0-9_]+", lowered)
    zh_chars = re.findall(r"[\u4e00-\u9fff]+", lowered)
    tokens: list[str] = list(en_words)
    for seg in zh_chars:
        if len(seg) <= 2:
            tokens.append(seg)
        else:
            for n in (2, 3):
                for i in range(len(seg) - n + 1):
                    tokens.append(seg[i : i + n])
    return tokens


def _tokenize_tfidf(text: str) -> list[str]:
    expanded = text.lower()
    for trigger, syns in DOMAIN_SYNONYMS.items():
        if trigger in expanded:
            expanded += " " + " ".join(syns)
    chars = re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", expanded)
    tokens = list(chars)
    for i in range(len(chars) - 1):
        tokens.append(chars[i] + chars[i + 1])
    return tokens


def _cosine_dense(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class HybridFitnessRAG:
    """
    轻量级企业 RAG 双路混合检索引擎：
    - 支持 bm25 / dense / hybrid 三种模式（用于对照消融实验）
    - 路 1：BM25 词法检索
    - 路 2：OpenAI text-embedding-3-small (1536 维) 稠密向量余弦检索（SHA256 增量磁盘缓存 + 内存查询缓存）
    - API 异常或超时自动降级回 TF-IDF，并在 metrics 中明确标明 fallback_used=True（不冒充稠密向量结果）
    """

    def __init__(
        self,
        kb_path: Path | None = None,
        rrf_k: int | None = None,
        bm25_weight: float | None = None,
        dense_weight: float | None = None,
        embedder: Any | None = None,
    ) -> None:
        self.kb_path = kb_path or settings.kb_path
        self.cache_path = settings.kb_embeddings_cache_path
        self.rrf_k = rrf_k if rrf_k is not None else settings.rrf_k
        self.bm25_weight = bm25_weight if bm25_weight is not None else settings.rrf_bm25_weight
        self.dense_weight = dense_weight if dense_weight is not None else settings.rrf_dense_weight
        self.chunks: list[RagChunk] = []
        self._bm25_docs: list[Counter[str]] = []
        self._bm25_df: Counter[str] = Counter()
        self._bm25_avgdl: float = 1.0
        self._tfidf_vecs: list[dict[str, float]] = []
        self._tfidf_idf: dict[str, float] = {}
        self._dense_vecs: list[list[float]] = []
        self._query_emb_cache: dict[str, list[float]] = {}
        self.embedding_dim: int = 0
        self.semantic_backend: str = "tfidf_fallback"
        if embedder is not None:
            self._embedder = embedder
        elif settings.openai_api_key:
            self._embedder = OpenAIEmbeddings(
                model=settings.embedding_model,
                base_url=settings.openai_base_url,
                api_key=settings.openai_api_key,
                timeout=12,
                max_retries=1,
            )
        else:
            self._embedder = None
        self._load_and_index()

    def _chunk_hash(self, chunk: RagChunk) -> str:
        raw = f"{settings.embedding_model}|{chunk.section}|{chunk.content}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def _load_and_index(self) -> None:
        raw = self.kb_path.read_text(encoding="utf-8")
        source_name = self.kb_path.stem
        sections = re.split(r"\n(?=##\s+)", raw)
        idx = 0
        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("## "):
                continue
            lines = sec.splitlines()
            title = lines[0].removeprefix("## ").strip()
            body = "\n".join(lines[1:]).strip()
            if not body:
                continue
            idx += 1
            self.chunks.append(
                RagChunk(
                    chunk_id=f"kb-{idx}",
                    source=source_name,
                    section=title,
                    content=body,
                )
            )

        n_docs = max(len(self.chunks), 1)
        total_len = 0
        for c in self.chunks:
            toks = _tokenize_lexical(f"{c.section} {c.content}")
            total_len += len(toks)
            tf = Counter(toks)
            self._bm25_docs.append(tf)
            for term in tf:
                self._bm25_df[term] += 1
        self._bm25_avgdl = max(total_len / n_docs, 1.0)

        sem_tfs: list[Counter[str]] = []
        sem_df: Counter[str] = Counter()
        for c in self.chunks:
            tf = Counter(_tokenize_tfidf(f"{c.section} {c.content}"))
            sem_tfs.append(tf)
            for term in tf:
                sem_df[term] += 1
        self._tfidf_idf = {
            t: math.log((n_docs + 1) / (df + 1)) + 1.0 for t, df in sem_df.items()
        }
        for tf in sem_tfs:
            vec = {t: (1.0 + math.log(cnt)) * self._tfidf_idf.get(t, 1.0) for t, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._tfidf_vecs.append({t: v / norm for t, v in vec.items()})

        self._load_or_build_dense_embeddings()

    def _load_or_build_dense_embeddings(self) -> None:
        cached: dict[str, list[float]] = {}
        if self.cache_path.exists():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if data.get("model") == settings.embedding_model:
                    cached = data.get("vectors", {})
            except Exception as ex:
                logger.warning("Failed to read embedding cache: %s", ex)

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        hashes = [self._chunk_hash(c) for c in self.chunks]
        for i, h in enumerate(hashes):
            if h not in cached:
                missing_indices.append(i)
                missing_texts.append(f"{self.chunks[i].section}\n{self.chunks[i].content}")

        if missing_texts and self._embedder is not None:
            try:
                new_vecs = self._embedder.embed_documents(missing_texts)
                for idx_i, vec in zip(missing_indices, new_vecs):
                    cached[hashes[idx_i]] = vec
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                self.cache_path.write_text(
                    json.dumps(
                        {
                            "model": settings.embedding_model,
                            "dim": len(new_vecs[0]) if new_vecs else 0,
                            "vectors": cached,
                        },
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception as ex:
                logger.warning("Dense embedding indexing failed, using TF-IDF fallback: %s", ex)

        if all(h in cached for h in hashes) and hashes:
            self._dense_vecs = [cached[h] for h in hashes]
            self.embedding_dim = len(self._dense_vecs[0])
            self.semantic_backend = f"{settings.embedding_model} ({self.embedding_dim}d)"
        else:
            self._dense_vecs = []
            self.embedding_dim = 0
            self.semantic_backend = "tfidf_fallback"

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        q_toks = _tokenize_lexical(query)
        n_docs = len(self.chunks)
        scores: list[tuple[int, float]] = []
        for idx, doc_tf in enumerate(self._bm25_docs):
            dl = sum(doc_tf.values())
            score = 0.0
            for t in q_toks:
                tf = doc_tf.get(t, 0)
                if tf == 0:
                    continue
                df = self._bm25_df.get(t, 0)
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = tf + k1 * (1.0 - b + b * dl / self._bm25_avgdl)
                score += idf * (tf * (k1 + 1.0)) / max(denom, 1e-6)
            scores.append((idx, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def _semantic_scores(self, query: str, *, use_cache: bool = True) -> tuple[list[tuple[int, float]], dict[str, Any]]:
        t0 = time.perf_counter()
        if self._dense_vecs and self._embedder is not None:
            try:
                cache_hit = use_cache and (query in self._query_emb_cache)
                if cache_hit:
                    q_vec = self._query_emb_cache[query]
                else:
                    q_vec = self._embedder.embed_query(query)
                    if use_cache:
                        if len(self._query_emb_cache) > 256:
                            self._query_emb_cache.clear()
                        self._query_emb_cache[query] = q_vec
                emb_ms = round((time.perf_counter() - t0) * 1000, 2)
                scores = [(idx, _cosine_dense(q_vec, d_vec)) for idx, d_vec in enumerate(self._dense_vecs)]
                scores.sort(key=lambda x: x[1], reverse=True)
                return scores, {
                    "backend": self.semantic_backend,
                    "used_dense": True,
                    "fallback_used": False,
                    "cache_hit": cache_hit,
                    "embedding_ms": emb_ms,
                }
            except Exception as ex:
                logger.warning("Query embedding failed, falling back to TF-IDF: %s", ex)

        emb_ms = round((time.perf_counter() - t0) * 1000, 2)
        q_tf = Counter(_tokenize_tfidf(query))
        q_vec_s = {t: (1.0 + math.log(cnt)) * self._tfidf_idf.get(t, 1.0) for t, cnt in q_tf.items()}
        norm = math.sqrt(sum(v * v for v in q_vec_s.values())) or 1.0
        q_vec_s = {t: v / norm for t, v in q_vec_s.items()}
        scores = []
        for idx, d_vec in enumerate(self._tfidf_vecs):
            dot = sum(q_vec_s[t] * d_vec[t] for t in q_vec_s if t in d_vec)
            scores.append((idx, dot))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores, {
            "backend": "tfidf_fallback",
            "used_dense": False,
            "fallback_used": True,
            "cache_hit": False,
            "embedding_ms": emb_ms,
        }

    def search_with_metrics(
        self,
        query: str,
        top_k: int = 3,
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
        use_cache: bool = True,
    ) -> tuple[list[RagChunk], dict[str, Any]]:
        t_start = time.perf_counter()
        bm25_ranked: list[tuple[int, float]] = []
        sem_ranked: list[tuple[int, float]] = []
        sem_meta: dict[str, Any] = {
            "backend": "bm25_only",
            "used_dense": False,
            "fallback_used": False,
            "cache_hit": False,
            "embedding_ms": 0.0,
        }

        if mode in ("bm25", "hybrid"):
            bm25_ranked = self._bm25_scores(query)
        if mode in ("dense", "hybrid"):
            sem_ranked, sem_meta = self._semantic_scores(query, use_cache=use_cache)

        t_fuse = time.perf_counter()
        bm25_rank_map = {idx: rank + 1 for rank, (idx, sc) in enumerate(bm25_ranked) if sc > 0}
        sem_min_score = 0.05
        sem_rank_map = {idx: rank + 1 for rank, (idx, sc) in enumerate(sem_ranked) if sc > sem_min_score}

        fused: list[tuple[int, float]] = []
        if mode == "bm25":
            for idx, sc in bm25_ranked:
                if sc > 0:
                    fused.append((idx, round(sc, 5)))
        elif mode == "dense":
            for idx, sc in sem_ranked:
                if sc > sem_min_score:
                    fused.append((idx, round(sc, 5)))
        else:
            for idx in range(len(self.chunks)):
                score = 0.0
                if idx in bm25_rank_map:
                    score += self.bm25_weight / (self.rrf_k + bm25_rank_map[idx])
                if idx in sem_rank_map:
                    score += self.dense_weight / (self.rrf_k + sem_rank_map[idx])
                if score > 0:
                    fused.append((idx, score))
            fused.sort(key=lambda x: x[1], reverse=True)

        results: list[RagChunk] = []
        for idx, score in fused[:top_k]:
            base = self.chunks[idx]
            results.append(
                RagChunk(
                    chunk_id=base.chunk_id,
                    source=base.source,
                    section=base.section,
                    content=base.content,
                    bm25_rank=bm25_rank_map.get(idx),
                    semantic_rank=sem_rank_map.get(idx),
                    rrf_score=round(score, 5),
                )
            )

        fusion_ms = round((time.perf_counter() - t_fuse) * 1000, 2)
        total_ms = round((time.perf_counter() - t_start) * 1000, 2)
        top_bm25 = round(bm25_ranked[0][1], 4) if bm25_ranked else 0.0
        top_dense = round(sem_ranked[0][1], 4) if sem_ranked else 0.0
        # 相关性置信度门控：结合 3072d 语义分与 BM25 词法分双阈值，识别知识库未覆盖的拒答问题
        low_confidence = (
            (sem_meta["used_dense"] and top_dense < 0.44 and top_bm25 < 12.0)
            or (not sem_meta["used_dense"] and top_bm25 < 4.0 and top_dense < 0.15)
        )
        metrics = {
            "mode": mode,
            "backend": sem_meta["backend"],
            "used_dense": sem_meta["used_dense"],
            "fallback_used": sem_meta["fallback_used"],
            "cache_hit": sem_meta["cache_hit"],
            "embedding_ms": sem_meta["embedding_ms"],
            "fusion_ms": fusion_ms,
            "total_ms": total_ms,
            "top_bm25_score": top_bm25,
            "top_semantic_score": top_dense,
            "low_confidence": low_confidence,
        }
        return results, metrics

    async def asearch_with_metrics(
        self,
        query: str,
        top_k: int = 3,
        mode: Literal["bm25", "dense", "hybrid"] = "hybrid",
        use_cache: bool = True,
    ) -> tuple[list[RagChunk], dict[str, Any]]:
        """异步卸载同步 Embedding / 打分调用，避免阻塞 FastAPI/LangGraph 事件循环。"""
        return await asyncio.to_thread(self.search_with_metrics, query, top_k, mode, use_cache)

    def search(self, query: str, top_k: int = 3) -> list[RagChunk]:
        chunks, _ = self.search_with_metrics(query=query, top_k=top_k, mode="hybrid")
        return chunks
