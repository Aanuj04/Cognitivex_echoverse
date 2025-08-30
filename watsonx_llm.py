# utils/watsonx_llm.py
import os
import re
from dotenv import load_dotenv
from utils.helpers import chunk_text, ensure_env_vars
load_dotenv()

REQUIRED = ["IBM_API_KEY", "IBM_PROJECT_ID", "IBM_URL"]

# lazy import for IBM SDK (so we can show friendly error)
try:
    from ibm_watson_machine_learning.foundation_models import Model
except Exception:
    Model = None


def _build_prompt(chunk_text_str: str, tone: str, is_continuation: bool = False) -> str:
    tone_prompts = {
        "Neutral": "Rewrite the following in a neutral, clear tone. Preserve meaning and factual content:",
        "Suspenseful": "Rewrite the following in a suspenseful, dramatic tone. Keep it concise and avoid repeating sentences:",
        "Inspiring": "Rewrite the following in an inspiring, motivational tone. Preserve meaning:"
    }
    base = tone_prompts.get(tone, tone_prompts["Neutral"])
    if is_continuation:
        return f"Continue the rewrite in the same tone as prior output. Do not repeat text already rewritten.\n\n{chunk_text_str}"
    else:
        # include a short do-not-repeat instruction to help model
        return f"{base}\n\n{chunk_text_str}\n\nDo not repeat lines or paragraphs. Stop when the rewrite is finished."


def _extract_text_from_resp(resp):
    """
    Try multiple common response shapes and return the generated text (string).
    Fallback to str(resp) if nothing else is found.
    """
    if not resp:
        return ""

    # common dict-based response with "results"
    if isinstance(resp, dict):
        # case 1: resp["results"] -> list of dicts with 'generated_text'
        if "results" in resp and isinstance(resp["results"], list) and len(resp["results"]) > 0:
            out_parts = []
            for r in resp["results"]:
                if isinstance(r, dict):
                    for k in ("generated_text", "text", "content", "output_text"):
                        if k in r and r[k]:
                            out_parts.append(r[k])
                            break
            if out_parts:
                return " ".join(out_parts)

        # case 2: resp["data"] or resp["generations"]
        for k in ("data", "generations", "choices", "outputs"):
            if k in resp:
                val = resp[k]
                # list of dicts
                if isinstance(val, list) and val:
                    # try first level keys
                    for sub in val:
                        if isinstance(sub, dict):
                            for k2 in ("generated_text", "text", "content", "output_text"):
                                if k2 in sub and sub[k2]:
                                    return sub[k2]
                    # fallback to joining string items
                    if all(isinstance(x, str) for x in val):
                        return " ".join(val)
                # dict
                if isinstance(val, dict):
                    for k2 in ("generated_text", "text", "content", "output_text"):
                        if k2 in val and val[k2]:
                            return val[k2]

    # last resort
    try:
        return str(resp)
    except Exception:
        return ""


def _dedupe_consecutive_repeated_sequences(text: str, max_seq_len: int = 5) -> str:
    """
    Remove immediate repeated sequences of sentences.
    Example: A B C A B C => keep single A B C
    Works by splitting into sentences and detecting immediate repeats of sequences up to max_seq_len.
    """
    if not text:
        return text
    # split into sentences preserving end punctuation
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    if not sentences:
        return text.strip()

    out = []
    i = 0
    n = len(sentences)
    while i < n:
        found_repeat = False
        # try sequence lengths from max_seq_len down to 1
        for L in range(min(max_seq_len, (n - i) // 2), 0, -1):
            if i + 2 * L <= n and sentences[i:i+L] == sentences[i+L:i+2*L]:
                # it's repeated; append one copy and skip the repeated copy
                out.extend(sentences[i:i+L])
                i += 2 * L
                found_repeat = True
                break
        if not found_repeat:
            out.append(sentences[i])
            i += 1

    cleaned = " ".join([s.strip() for s in out if s and s.strip()])
    return cleaned.strip()


def _fallback_rewrite(original_text: str, tone: str) -> str:
    """
    Very simple local fallback rewrite when LLM is unavailable/returns empty.
    This ensures the pipeline never returns an empty string.
    """
    if not original_text:
        return ""

    # Keep fallback simple and predictable:
    sentences = re.split(r'(?<=[.!?])\s+', original_text.strip())
    if tone == "Suspenseful":
        # shorten long sentences and keep pacing
        out = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            # break on commas to create shorter suspenseful bits
            parts = re.split(r',|;| - ', s)
            out.extend([p.strip() for p in parts if p.strip()])
        return " ".join(out)
    elif tone == "Inspiring":
        # capitalize sentences and add motivational prefix
        out = [s.strip().capitalize() for s in sentences if s.strip()]
        return " ".join(out)
    else:
        # Neutral fallback: return original trimmed
        return original_text.strip()


def rewrite_text(original_text: str, tone: str = "Neutral", max_tokens_per_chunk: int = 1200,
                 temperature: float = 0.5, retries: int = 1):
    """
    Rewrites text using Watsonx Granite with chunking + robust parsing.
    Returns tuple: (cleaned_text: str, raw_responses: list)
    raw_responses contains the raw SDK responses (for debugging).
    """
    missing = ensure_env_vars(REQUIRED)
    if missing:
        raise EnvironmentError(f"Missing required env vars for Watsonx: {missing}")

    if Model is None:
        raise ImportError("IBM Watson SDK (ibm-watson-machine-learning) not installed. Install and retry.")

    # instantiate model client (fresh instance each call to avoid stale auth issues)
    model = Model(
        model_id="ibm/granite-13b-instruct-v2",
        credentials={"apikey": os.getenv("IBM_API_KEY"), "url": os.getenv("IBM_URL")},
        project_id=os.getenv("IBM_PROJECT_ID"),
    )

    chunks = chunk_text(original_text, max_tokens=max_tokens_per_chunk)
    outputs = []
    raw_responses = []

    for i, c in enumerate(chunks):
        is_continuation = i > 0
        prompt = _build_prompt(c, tone, is_continuation=is_continuation)
        params = {
            "decoding_method": "greedy",
            "max_new_tokens": min(800, max_tokens_per_chunk),
            "temperature": float(temperature)
        }

        # try calling the model; capture response and parse
        try:
            resp = model.generate_text(prompt=prompt, params=params)
            raw_responses.append(resp)
            extracted = _extract_text_from_resp(resp)
            outputs.append(extracted.strip() if extracted else "")
        except Exception as e:
            # capture error in raw_responses and continue
            raw_responses.append({"error": str(e)})
            outputs.append("")

    # combine non-empty outputs
    combined = "\n\n".join([o for o in outputs if o])

    # deduplicate immediate repeats (this removes many loop artifacts)
    cleaned = _dedupe_consecutive_repeated_sequences(combined)

    # if cleaned empty, try simple retry once (or fallback)
    if not cleaned.strip() and retries > 0:
        # try once more with slightly different params (lower temperature)
        return rewrite_text(original_text, tone=tone, max_tokens_per_chunk=max_tokens_per_chunk,
                            temperature=max(0.0, temperature - 0.1), retries=retries - 1)

    if not cleaned.strip():
        # fallback to safe local rewrite so we never return empty
        cleaned = _fallback_rewrite(original_text, tone)

    return cleaned.strip(), raw_responses
