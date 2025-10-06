#!/usr/bin/env python3
import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import Dict, Tuple, Optional

import pandas as pd

# Optional imports (handled gracefully if missing at runtime)
try:
    import ollama  # pip install ollama
    HAS_OLLAMA = True
except Exception:
    HAS_OLLAMA = False

# Fallback HTTP client if preferred
try:
    import requests
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False

from utils import (
    call_ollama_chat,
    parse_label,
    ensure_dir,
    save_bar_chart,
)


VALID_LABELS = ["Positiva", "Neutra", "Negativa"]


def classify_row(text: str, model: str, base_url: Optional[str], system_prompt_path: str, temperature: float, seed: Optional[int], request_timeout: float) -> Tuple[str, Dict]:
    """
    Returns (label, raw_info_dict). raw_info_dict contains timing and token info if available.
    """
    with open(system_prompt_path, "r", encoding="utf-8") as f:
        system_prompt = f.read()

    user_prompt = f"""Classifique o sentimento desta letra de música em exatamente UMA das opções: Positiva, Neutra ou Negativa.
Responda no formato JSON com a chave "classe" apenas.

LETRA:
\"\"\"
{text.strip()}
\"\"\"
"""

    started = time.time()
    resp, meta = call_ollama_chat(
        model=model,
        base_url=base_url,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        temperature=temperature,
        seed=seed,
        request_timeout=request_timeout,
    )
    ended = time.time()

    raw_text = resp if isinstance(resp, str) else json.dumps(resp, ensure_ascii=False)
    label = parse_label(raw_text, VALID_LABELS)

    info = {
        "inference_started": started,
        "inference_ended": ended,
        "inference_seconds": ended - started,
        "raw_response": raw_text,
    }
    if meta:
        info.update(meta)
    return label, info


def main():
    ap = argparse.ArgumentParser(description="Classificação de sentimento (Positiva/Neutra/Negativa) de letras usando um LLM local via Ollama (ex: mistral).")
    ap.add_argument("--csv", required=True, help="Caminho para o CSV com colunas: artist,song,link,text")
    ap.add_argument("--model", default="mistral", help="Nome do modelo no Ollama (ex.: 'mistral', 'mistral:instruct', 'qwen2.5:7b-instruct', etc.)")
    ap.add_argument("--base-url", default=None, help="URL do servidor do Ollama. Padrão: http://127.0.0.1:11434")
    ap.add_argument("--outdir", default="runs/run_" + datetime.now().strftime("%Y%m%d_%H%M%S"), help="Diretório de saída para resultados.")
    ap.add_argument("--temperature", type=float, default=0.0, help="Temperatura do modelo (0 a 1).")
    ap.add_argument("--seed", type=int, default=7, help="Semente de geração para reprodutibilidade (se suportado).")
    ap.add_argument("--timeout", type=float, default=120.0, help="Timeout em segundos por amostra.")
    ap.add_argument("--limit", type=int, default=None, help="Opcional: processar somente as N primeiras linhas.")
    args = ap.parse_args()

    ensure_dir(args.outdir)
    prompts_path = os.path.join(os.path.dirname(__file__), "prompts", "sentiment_prompt.txt")
    if not os.path.exists(prompts_path):
        print(f"[ERRO] Prompt não encontrado em {prompts_path}", file=sys.stderr)
        sys.exit(2)

    # Carrega dados
    df = pd.read_csv(args.csv)
    for col in ["artist", "song", "link", "text"]:
        if col not in df.columns:
            print(f"[ERRO] CSV deve conter a coluna '{col}'", file=sys.stderr)
            sys.exit(3)

    if args.limit is not None and args.limit > 0:
        df = df.head(args.limit)

    # Resultados
    preds = []
    metrics = {
        "model": args.model,
        "base_url": args.base_url or "http://127.0.0.1:11434",
        "temperature": args.temperature,
        "seed": args.seed,
        "started_at": datetime.now().isoformat(),
        "num_samples": len(df),
        "per_class_counts": {k: 0 for k in ["Positiva", "Neutra", "Negativa"]},
        "timings_sec": [],
        "ollama_eval": {
            "eval_durations_ms": [],
            "prompt_eval_durations_ms": [],
            "eval_counts": [],
            "prompt_eval_counts": [],
        },
    }

    for idx, row in df.iterrows():
        text = str(row["text"] or "").strip()
        try:
            label, info = classify_row(
                text=text,
                model=args.model,
                base_url=args.base_url,
                system_prompt_path=prompts_path,
                temperature=args.temperature,
                seed=args.seed,
                request_timeout=args.timeout,
            )
        except Exception as e:
            label, info = "Neutra", {"error": str(e), "inference_seconds": None}  # fallback e registro

        if label not in VALID_LABELS:
            # fallback extra protetor
            label = "Neutra"

        metrics["per_class_counts"][label] += 1
        if info.get("inference_seconds") is not None:
            metrics["timings_sec"].append(info["inference_seconds"])

        # métricas específicas do Ollama (se disponíveis)
        if "eval_duration_ms" in info:
            metrics["ollama_eval"]["eval_durations_ms"].append(info["eval_duration_ms"])
        if "prompt_eval_duration_ms" in info:
            metrics["ollama_eval"]["prompt_eval_durations_ms"].append(info["prompt_eval_duration_ms"])
        if "eval_count" in info:
            metrics["ollama_eval"]["eval_counts"].append(info["eval_count"])
        if "prompt_eval_count" in info:
            metrics["ollama_eval"]["prompt_eval_counts"].append(info["prompt_eval_count"])

        preds.append({
            "artist": row["artist"],
            "song": row["song"],
            "link": row["link"],
            "text": text,
            "predicted_sentiment": label,
            "raw_info": info,
        })

    metrics["ended_at"] = datetime.now().isoformat()
    # Agregações simples
    if metrics["timings_sec"]:
        metrics["timing_summary"] = {
            "avg": sum(metrics["timings_sec"]) / len(metrics["timings_sec"]),
            "min": min(metrics["timings_sec"]),
            "max": max(metrics["timings_sec"]),
        }
    else:
        metrics["timing_summary"] = {"avg": None, "min": None, "max": None}

    out_preds_csv = os.path.join(args.outdir, "predicoes.csv")
    out_preds_jsonl = os.path.join(args.outdir, "predicoes.jsonl")
    out_metrics_json = os.path.join(args.outdir, "metrics.json")
    out_chart = os.path.join(args.outdir, "class_counts.png")
    out_report = os.path.join(args.outdir, "report.md")

    # Salva CSV e JSONL
    with open(out_preds_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["artist", "song", "link", "predicted_sentiment"])
        for p in preds:
            w.writerow([p["artist"], p["song"], p["link"], p["predicted_sentiment"]])

    with open(out_preds_jsonl, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    with open(out_metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # Gráfico de barras simples
    save_bar_chart(
        counts=metrics["per_class_counts"],
        title="Distribuição das classes previstas",
        out_path=out_chart
    )

    # Gera report.md a partir de template
    template_path = os.path.join(os.path.dirname(__file__), "eval_report_template.md")
    try:
        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()
    except FileNotFoundError:
        template = "# Relatório de Classificação\n\n" \
                   "## Resumo\n\n" \
                   "- Modelo: {model}\n- Amostras: {num_samples}\n\n" \
                   "## Contagem por classe\n\n" \
                   "{class_table}\n\n" \
                   "## Métricas de desempenho\n\n" \
                   "- Tempo médio por amostra (s): {avg_time}\n- Mín: {min_time}\n- Máx: {max_time}\n\n" \
                   "## Observações\n\n" \
                   "- Ajuste a temperatura/seed para estabilidade.\n" \
                   "- Use modelos *instruct* se notar respostas verbosas.\n"

    class_table = ""
    for k, v in metrics["per_class_counts"].items():
        class_table += f"- {k}: {v}\n"

    report = template.format(
        model=metrics["model"],
        num_samples=metrics["num_samples"],
        class_table=class_table,
        avg_time=(metrics["timing_summary"]["avg"] if metrics["timing_summary"]["avg"] is not None else "n/d"),
        min_time=(metrics["timing_summary"]["min"] if metrics["timing_summary"]["min"] is not None else "n/d"),
        max_time=(metrics["timing_summary"]["max"] if metrics["timing_summary"]["max"] is not None else "n/d"),
        chart_path=os.path.basename(out_chart),
    )
    with open(out_report, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"[OK] Predições: {out_preds_csv}")
    print(f"[OK] Métricas:  {out_metrics_json}")
    print(f"[OK] Gráfico:   {out_chart}")
    print(f"[OK] Relatório: {out_report}")


if __name__ == "__main__":
    main()
