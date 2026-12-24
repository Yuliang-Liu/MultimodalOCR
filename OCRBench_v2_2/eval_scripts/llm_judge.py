"""Shared OpenAI-compatible LLM-as-a-Judge engine for OCRBench v2.

Supports:
- Local vLLM / OpenAI-compatible endpoints (default: http://127.0.0.1:8002/v1, Qwen3.8-27B)
- Synchronous single-item evaluation (`judge_single`)
- High-throughput async concurrent batch evaluation (`judge_batch`, default 8 workers)
- Persistent local JSONL SHA-256 hash cache (`cache/llm_judge_cache.jsonl`)
- Deterministic offline fallback when `offline=True` or endpoint is unreachable
"""

import asyncio
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from openai import AsyncOpenAI, OpenAI
except ImportError:
    AsyncOpenAI = None
    OpenAI = None


DEFAULT_BASE_URL = "http://127.0.0.1:8002/v1"
DEFAULT_API_KEY = "EMPTY"
DEFAULT_MODEL = "Qwen3.8-27B"
DEFAULT_CACHE_PATH = Path(__file__).resolve().parent.parent / "cache" / "llm_judge_cache.jsonl"

TRANSLATION_PROMPT_VERSION = "trans_rubric_v1"
VQA_PROMPT_VERSION = "vqa_rubric_v1"

VQA_SYSTEM_PROMPT = """You are a strict, impartial grading judge for OCRBench v2 visual question answering (VQA).
Your job is to decide whether the Model Prediction's final answer is factually equivalent to ANY of the Reference Answer(s) given the Question.
Always output ONLY a valid JSON object with "reason" first and "verdict" (integer 0 or 1) second:
{"reason": "brief justification <= 35 words", "verdict": 0}

Grading Rubric:
- Verdict = 1 (Correct) ONLY IF the prediction's final conclusion matches the core meaning of at least one reference answer:
  1. Accept valid paraphrases, synonyms, formatting/punctuation/markdown differences, equivalent unit conversions (e.g., "25 minutes" == "1500 seconds", "$800.00" == "800 dollars"), and concise explanations that clearly commit to the correct final answer.
  2. For analog dial, gauge, chart, or measurement estimation questions (where visual reading involves approximation), accept minor reading/rounding differences within ~2% if the reasoning and magnitude are clearly correct. For exact counts, years, IDs, URLs, or exact OCR text transcription, require exact values.
- Verdict = 0 (Incorrect) IF:
  1. The prediction commits to a DIFFERENT final answer, even if the reference answer is mentioned incidentally in the explanation or while ruling it out (e.g., "not Google Maps", "the app is Red Karaoke... Facebook login", "Reticulate... unlike pinnate").
  2. The prediction refuses to answer, claims the information is missing/blank/not visible, or hedges between conflicting answers without committing to the correct one.
  3. The prediction misses essential required items in a multi-item reference answer, or reverses a trend/relationship (e.g., "peaked in 2008 then declined" != "rose in 2008-2009 then declined in 2009-2010").
- Judge strictly against the provided Reference Answer(s); do NOT override the reference answer using outside knowledge."""

TRANSLATION_SYSTEM_PROMPT = """You are an impartial, strict machine translation evaluator for OCRBench v2.
Evaluate how accurately the Candidate Translation conveys the meaning of the Reference Translation(s) in the target language.
Always output ONLY a valid JSON object with "reason" first and "score" (integer from 0 to 4) second:
{"reason": "brief justification <= 35 words", "score": 0}

Scoring Rubric (0-4):
- 4 (Fully Accurate): Conveys the complete meaning of at least one reference accurately and naturally in the target language. Ignore differences in capitalization, punctuation, formatting, or valid synonyms/paraphrases (e.g., "Mailing Address" == "Address for correspondence", "新冠" == "COVID-19", "儿童肿瘤" == "儿科肿瘤").
- 3 (Mostly Accurate): Core meaning is preserved with only minor lexical inaccuracy, slight awkwardness, or negligible omission/extra non-conflicting info.
- 2 (Partially Accurate): Captures roughly half the core meaning, or has a noticeable mistranslation/omission of a key phrase, or mixes target translation with substantial untranslated source text or unrelated extra lines.
- 1 (Minimally Related): Only a tiny fragment or single keyword matches; most of the content is missing, wrong, or translated from a mostly wrong region.
- 0 (Completely Wrong / Refusal): Wrong meaning/unrelated text (e.g., wrong image region), empty/refusal ("no text detected", "too blurry", "该区域内没有文字"), or untranslated (left in the source language instead of the target language)."""


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def build_cache_key(
    model: str,
    prompt_version: str,
    task_type: str,
    question: str,
    references: Sequence[str],
    prediction: str,
) -> str:
    payload = {
        "model": model,
        "prompt_version": prompt_version,
        "task_type": task_type,
        "question": question or "",
        "references": list(references),
        "prediction": prediction or "",
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def parse_judge_json(raw_text: str, max_score: int = 4) -> Tuple[Optional[int], str]:
    """Parse JSON verdict/score from LLM output with robust fallbacks."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        return None, ""
    text = raw_text.strip()
    # Strip markdown code fences if present
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?(.*?)```$", r"\1", text, flags=re.DOTALL).strip()

    candidates = [text]
    m_brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if m_brace:
        candidates.append(m_brace.group(0))

    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                raw_val = obj.get("score", obj.get("verdict"))
                if raw_val is not None:
                    val = int(round(float(raw_val)))
                    val = max(0, min(max_score, val))
                    reason = str(obj.get("reason", "")).strip()
                    return val, reason
        except Exception:
            continue

    # Regex fallback
    m_num = re.search(r'"?(?:score|verdict)"?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)', text, re.IGNORECASE)
    if m_num:
        val = max(0, min(max_score, int(round(float(m_num.group(1))))))
        m_reason = re.search(r'"?reason"?\s*[:=]\s*"([^"]*)"', text, re.IGNORECASE)
        reason = m_reason.group(1).strip() if m_reason else text[:120]
        return val, reason

    return None, text[:120]


def format_translation_messages(
    prediction: str,
    references: Sequence[str],
    target_lang: str,
) -> List[Dict[str, str]]:
    refs_json = json.dumps(list(references), ensure_ascii=False)
    user_content = (
        f"Target Language: {target_lang}\n"
        f"Reference Translation(s): {refs_json}\n"
        f"Candidate Translation: {prediction}"
    )
    return [
        {"role": "system", "content": TRANSLATION_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def format_vqa_messages(
    task_type: str,
    question: str,
    prediction: str,
    references: Sequence[str],
) -> List[Dict[str, str]]:
    refs_json = json.dumps(list(references), ensure_ascii=False)
    user_content = (
        f"Task: {task_type}\n"
        f"Question: {question}\n"
        f"Reference Answer(s): {refs_json}\n"
        f"Model Prediction: {prediction}"
    )
    return [
        {"role": "system", "content": VQA_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class LLMJudgeClient:
    """OpenAI-compatible LLM-as-a-Judge client with persistent JSONL cache and async batching."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        cache_path: Optional[Path] = None,
        enable_thinking: Optional[bool] = None,
        offline: Optional[bool] = None,
        timeout: float = 120.0,
        max_tokens: int = 4096,
        max_retries: int = 3,
    ):
        self.base_url = (base_url or os.environ.get("LLM_JUDGE_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key or os.environ.get("LLM_JUDGE_API_KEY") or DEFAULT_API_KEY
        self.model = model or os.environ.get("LLM_JUDGE_MODEL") or DEFAULT_MODEL
        self.cache_path = Path(cache_path or os.environ.get("LLM_JUDGE_CACHE_PATH") or DEFAULT_CACHE_PATH)
        self.enable_thinking = (
            enable_thinking if enable_thinking is not None else _env_bool("LLM_JUDGE_ENABLE_THINKING", False)
        )
        self.offline = offline if offline is not None else _env_bool("LLM_JUDGE_OFFLINE", False)
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_retries = max_retries

        self._lock = threading.Lock()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._load_cache()
        self._sync_client = None

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            with self.cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        key = rec.get("cache_key")
                        if key:
                            self._cache[key] = rec
                    except json.JSONDecodeError:
                        continue
        except OSError:
            pass

    def _save_cache_record(self, record: Dict[str, Any]) -> None:
        key = record["cache_key"]
        with self._lock:
            self._cache[key] = record
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def get_cached(self, cache_key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._cache.get(cache_key)

    def _call_sync_http(self, messages: List[Dict[str, str]], temperature: float = 0.0) -> str:
        """Call chat completions endpoint synchronously (OpenAI SDK or urllib fallback)."""
        if OpenAI is not None:
            if self._sync_client is None:
                self._sync_client = OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key,
                    timeout=self.timeout,
                )
            resp = self._sync_client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=self.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
            )
            return resp.choices[0].message.content or ""

        # Zero-dependency urllib fallback
        url = f"{self.base_url}/chat/completions"
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
            "chat_template_kwargs": {"enable_thinking": self.enable_thinking},
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"] or ""

    def judge_single(
        self,
        *,
        task_type: str,
        prompt_version: str,
        messages: List[Dict[str, str]],
        question: str,
        references: Sequence[str],
        prediction: str,
        max_score: int = 4,
        fallback_score: float = 0.0,
    ) -> Dict[str, Any]:
        """Synchronously judge one item with cache lookup and retry/fallback."""
        cache_key = build_cache_key(self.model, prompt_version, task_type, question, references, prediction)
        cached = self.get_cached(cache_key)
        if cached is not None:
            return {**cached, "cache_hit": True}

        if self.offline:
            return {
                "cache_key": cache_key,
                "score": float(fallback_score),
                "raw_score": None,
                "reason": "offline_fallback",
                "judge_source": "offline_fallback",
                "cache_hit": False,
            }

        last_err = ""
        for attempt in range(self.max_retries):
            try:
                req_messages = messages
                temp = 0.0
                if attempt > 0:
                    temp = 0.2
                    req_messages = list(messages) + [
                        {
                            "role": "user",
                            "content": (
                                "IMPORTANT: Your previous response could not be parsed. "
                                "Output ONLY a single valid JSON object with a brief \"reason\" "
                                "and an integer \"score\" (or \"verdict\")."
                            ),
                        }
                    ]
                raw_text = self._call_sync_http(req_messages, temperature=temp)
                parsed_score, reason = parse_judge_json(raw_text, max_score=max_score)
                if parsed_score is not None:
                    norm_score = float(parsed_score) / float(max_score)
                    rec = {
                        "cache_key": cache_key,
                        "model": self.model,
                        "prompt_version": prompt_version,
                        "task_type": task_type,
                        "raw_score": parsed_score,
                        "max_score": max_score,
                        "score": norm_score,
                        "reason": reason,
                        "raw_output": raw_text,
                        "judge_source": "llm",
                    }
                    self._save_cache_record(rec)
                    return {**rec, "cache_hit": False}
                last_err = f"unparseable_output: {raw_text[:120]}"
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
            if attempt + 1 < self.max_retries:
                time.sleep(min(2.0 ** attempt, 4.0))

        return {
            "cache_key": cache_key,
            "score": float(fallback_score),
            "raw_score": None,
            "reason": f"fallback_after_error: {last_err[:160]}",
            "judge_source": "error_fallback",
            "cache_hit": False,
        }

    async def _judge_batch_async(
        self,
        items: List[Dict[str, Any]],
        concurrency: int = 8,
    ) -> List[Dict[str, Any]]:
        results: List[Optional[Dict[str, Any]]] = [None] * len(items)
        pending_indices: List[int] = []

        for idx, item in enumerate(items):
            cache_key = build_cache_key(
                self.model,
                item["prompt_version"],
                item["task_type"],
                item.get("question", ""),
                item["references"],
                item["prediction"],
            )
            item["_cache_key"] = cache_key
            cached = self.get_cached(cache_key)
            if cached is not None:
                results[idx] = {**cached, "cache_hit": True}
            elif self.offline:
                results[idx] = {
                    "cache_key": cache_key,
                    "score": float(item.get("fallback_score", 0.0)),
                    "raw_score": None,
                    "reason": "offline_fallback",
                    "judge_source": "offline_fallback",
                    "cache_hit": False,
                }
            else:
                pending_indices.append(idx)

        if not pending_indices:
            return results  # type: ignore[return-value]

        if AsyncOpenAI is None:
            # Fallback to sequential sync calls if AsyncOpenAI is unavailable
            for idx in pending_indices:
                it = items[idx]
                results[idx] = self.judge_single(
                    task_type=it["task_type"],
                    prompt_version=it["prompt_version"],
                    messages=it["messages"],
                    question=it.get("question", ""),
                    references=it["references"],
                    prediction=it["prediction"],
                    max_score=it.get("max_score", 4),
                    fallback_score=it.get("fallback_score", 0.0),
                )
            return results  # type: ignore[return-value]

        sem = asyncio.Semaphore(max(1, concurrency))
        client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )

        async def _worker(idx: int) -> None:
            it = items[idx]
            cache_key = it["_cache_key"]
            max_score = it.get("max_score", 4)
            last_err = ""
            async with sem:
                for attempt in range(self.max_retries):
                    try:
                        req_messages = it["messages"]
                        temp = 0.0
                        if attempt > 0:
                            temp = 0.2
                            req_messages = list(it["messages"]) + [
                                {
                                    "role": "user",
                                    "content": (
                                        "IMPORTANT: Your previous response could not be parsed. "
                                        "Output ONLY a single valid JSON object with a brief \"reason\" "
                                        "and an integer \"score\" (or \"verdict\")."
                                    ),
                                }
                            ]
                        resp = await client.chat.completions.create(
                            model=self.model,
                            messages=req_messages,
                            temperature=temp,
                            max_tokens=self.max_tokens,
                            extra_body={"chat_template_kwargs": {"enable_thinking": self.enable_thinking}},
                        )
                        raw_text = resp.choices[0].message.content or ""
                        parsed_score, reason = parse_judge_json(raw_text, max_score=max_score)
                        if parsed_score is not None:
                            norm_score = float(parsed_score) / float(max_score)
                            rec = {
                                "cache_key": cache_key,
                                "model": self.model,
                                "prompt_version": it["prompt_version"],
                                "task_type": it["task_type"],
                                "raw_score": parsed_score,
                                "max_score": max_score,
                                "score": norm_score,
                                "reason": reason,
                                "raw_output": raw_text,
                                "judge_source": "llm",
                            }
                            self._save_cache_record(rec)
                            results[idx] = {**rec, "cache_hit": False}
                            return
                        last_err = f"unparseable_output: {raw_text[:120]}"
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                    if attempt + 1 < self.max_retries:
                        await asyncio.sleep(min(2.0 ** attempt, 4.0))

            results[idx] = {
                "cache_key": cache_key,
                "score": float(it.get("fallback_score", 0.0)),
                "raw_score": None,
                "reason": f"fallback_after_error: {last_err[:160]}",
                "judge_source": "error_fallback",
                "cache_hit": False,
            }

        try:
            await asyncio.gather(*(_worker(idx) for idx in pending_indices))
        finally:
            await client.close()

        return results  # type: ignore[return-value]

    def judge_batch(
        self,
        items: List[Dict[str, Any]],
        concurrency: int = 8,
    ) -> List[Dict[str, Any]]:
        """Run concurrent batch LLM judging with persistent cache."""
        return asyncio.run(self._judge_batch_async(items, concurrency=concurrency))


_DEFAULT_JUDGE: Optional[LLMJudgeClient] = None
_DEFAULT_JUDGE_LOCK = threading.Lock()


def get_default_judge() -> LLMJudgeClient:
    global _DEFAULT_JUDGE
    with _DEFAULT_JUDGE_LOCK:
        if _DEFAULT_JUDGE is None:
            _DEFAULT_JUDGE = LLMJudgeClient()
        return _DEFAULT_JUDGE


def _reset_judge_after_fork() -> None:
    global _DEFAULT_JUDGE_LOCK
    _DEFAULT_JUDGE_LOCK = threading.Lock()
    if _DEFAULT_JUDGE is not None:
        _DEFAULT_JUDGE._lock = threading.Lock()
        _DEFAULT_JUDGE._sync_client = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_judge_after_fork)
