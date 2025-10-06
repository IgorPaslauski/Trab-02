import json
import os
import re
from typing import Dict, Optional, Tuple

# We separate matplotlib import so that users without it can still run classification.
def save_bar_chart(counts: Dict[str, int], title: str, out_path: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return  # silently skip if matplotlib isn't installed

    labels = list(counts.keys())
    values = [counts[k] for k in labels]

    plt.figure()
    plt.bar(labels, values)
    plt.title(title)
    plt.xlabel("Classe")
    plt.ylabel("Contagem")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def parse_label(raw_text: str, valid_labels) -> str:
    """
    Try to parse a JSON like {"classe":"Positiva"}; fallback to regex capture of a valid label.
    """
    # Try JSON first
    try:
        data = json.loads(raw_text)
        if isinstance(data, dict):
            v = data.get("classe")
            if isinstance(v, str):
                v = v.strip().capitalize()
                if v in valid_labels:
                    return v
    except Exception:
        pass

    # Fallback: regex search for any of the valid labels (case-insensitive, diacritics tolerant if possible)
    # We'll normalize by stripping accents when checking (simple approach).
    import unicodedata
    def norm(s):
        return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()

    raw_norm = norm(raw_text)
    best = "Neutra"
    for lab in valid_labels:
        if norm(lab) in raw_norm:
            return lab

    return best


def call_ollama_chat(model: str, base_url: Optional[str], system_prompt: str, user_prompt: str, temperature: float, seed: Optional[int], request_timeout: float):
    """
    Calls Ollama's /api/chat endpoint either via the Python package `ollama` or raw HTTP.
    Returns (assistant_text, meta_dict)
    meta_dict may include token/latency info if available.
    """
    meta = {}

    try:
        import ollama
        client = ollama.Client(host=base_url) if base_url else ollama
        # Streaming=False to get timing in one shot
        resp = client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": temperature,
                **({"seed": seed} if seed is not None else {}),
            },
            stream=False,
        )
        # The Python client merges chunks; capture entire message
        text = ""
        if isinstance(resp, dict):
            # Newer client returns a dict with message + metrics
            msg = resp.get("message", {}) or {}
            text = msg.get("content", "")

            # Metrics
            # Some versions return total_duration, eval_duration, eval_count, prompt_eval_count
            # We'll normalize to *_ms where available.
            td = resp.get("total_duration", None)
            ed = resp.get("eval_duration", None)
            ped = resp.get("prompt_eval_duration", None)
            ec = resp.get("eval_count", None)
            pec = resp.get("prompt_eval_count", None)

            if td is not None:
                meta["total_duration_ms"] = td / 1e6 if td > 1e6 else td  # heuristic units handling
            if ed is not None:
                meta["eval_duration_ms"] = ed / 1e6 if ed > 1e6 else ed
            if ped is not None:
                meta["prompt_eval_duration_ms"] = ped / 1e6 if ped > 1e6 else ped
            if ec is not None:
                meta["eval_count"] = ec
            if pec is not None:
                meta["prompt_eval_count"] = pec
        else:
            # Fallback – assume it's already the assistant text
            text = str(resp)

        return text, meta

    except Exception:
        # Raw HTTP fallback (requests)
        import requests
        url = (base_url or "http://127.0.0.1:11434").rstrip("/") + "/api/chat"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {
                "temperature": temperature,
            },
            "stream": False,
        }
        if seed is not None:
            payload["options"]["seed"] = seed

        r = requests.post(url, json=payload, timeout=request_timeout)
        r.raise_for_status()
        data = r.json()

        # Data may contain timing and token counts
        text = ""
        msg = data.get("message", {}) or {}
        text = msg.get("content", "")
        meta = {
            # Normalize as best as we can
            "total_duration_ms": data.get("total_duration"),
            "eval_duration_ms": data.get("eval_duration"),
            "prompt_eval_duration_ms": data.get("prompt_eval_duration"),
            "eval_count": data.get("eval_count"),
            "prompt_eval_count": data.get("prompt_eval_count"),
        }
        return text, meta
