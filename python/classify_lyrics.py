#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Classificação de sentimento (Positiva/Neutra/Negativa) de letras de música usando um LLM local via Ollama.
Gera predições em CSV/JSONL, métricas, gráfico de barras e um relatório em Markdown.
"""

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, Tuple, Optional

import pandas as pd

# Dependência opcional: ollama
try:
    import ollama  # noqa: F401
    TEM_OLLAMA = True
except Exception:
    TEM_OLLAMA = False

# Dependência opcional: requests
try:
    import requests  # noqa: F401
    TEM_REQUESTS = True
except Exception:
    TEM_REQUESTS = False

# Funções utilitárias externas (mantenha os nomes originais do módulo para não quebrar importações)
from utils import (
    call_ollama_chat,   # chamada ao LLM (Ollama)
    parse_label,        # parser para extrair a classe da resposta
    ensure_dir,         # garante existência de diretório
    save_bar_chart,     # salva gráfico de barras simples
)

ROTULOS_VALIDOS = ["Positiva", "Neutra", "Negativa"]


def classificar_linha(
    texto: str,
    modelo: str,
    base_url: Optional[str],
    caminho_prompt_sistema: str,
    temperatura: float,
    semente: Optional[int],
    tempo_limite: float
) -> Tuple[str, Dict]:
    """
    Classifica uma única letra de música em {Positiva, Neutra, Negativa} usando um LLM local.

    Parâmetros:
        texto: conteúdo (letra) a ser classificado.
        modelo: nome do modelo no Ollama (ex.: 'mistral', 'qwen2.5:7b-instruct').
        base_url: URL do servidor Ollama (ex.: http://127.0.0.1:11434).
        caminho_prompt_sistema: caminho para o arquivo de prompt do sistema.
        temperatura: temperatura do modelo (0 a 1).
        semente: semente para reprodutibilidade (se suportado).
        tempo_limite: timeout por amostra (segundos).

    Retorna:
        (rotulo, informacoes) onde:
            rotulo: 'Positiva' | 'Neutra' | 'Negativa'
            informacoes: dicionário com metadados (tempos, resposta bruta, métricas do Ollama etc.).
    """
    # Lê o prompt do sistema
    with open(caminho_prompt_sistema, "r", encoding="utf-8") as f:
        prompt_sistema = f.read()

    # Prompt do usuário
    prompt_usuario = f"""Classifique o sentimento desta letra de música em exatamente UMA das opções: Positiva, Neutra ou Negativa.
Responda no formato JSON com a chave "classe" apenas.

LETRA:
\"\"\"
{texto.strip()}
\"\"\" 
"""

    inicio = time.time()
    resposta, meta = call_ollama_chat(
        model=modelo,
        base_url=base_url,
        system_prompt=prompt_sistema,
        user_prompt=prompt_usuario,
        temperature=temperatura,
        seed=semente,
        request_timeout=tempo_limite,
    )
    fim = time.time()

    # Garante string
    texto_bruto = resposta if isinstance(resposta, str) else json.dumps(resposta, ensure_ascii=False)

    # Extrai rótulo alvo
    rotulo = parse_label(texto_bruto, ROTULOS_VALIDOS)

    info = {
        "inference_started": inicio,
        "inference_ended": fim,
        "inference_seconds": fim - inicio,
        "raw_response": texto_bruto,
    }
    if meta:
        info.update(meta)

    return rotulo, info


def principal():
    """
    Pipeline completo:
      1) Lê CSV de entrada (colunas: artist, song, link, text)
      2) Classifica cada linha com o LLM
      3) Consolida métricas e salva saídas (CSV/JSONL/JSON/PNG/MD)
    """
    parser = argparse.ArgumentParser(
        description="Classificação de sentimento (Positiva/Neutra/Negativa) de letras usando um LLM local via Ollama (ex.: mistral)."
    )
    parser.add_argument("--csv", required=True, help="Caminho para o CSV com colunas: artist,song,link,text")
    parser.add_argument("--model", default="mistral", help="Nome do modelo no Ollama (ex.: 'mistral', 'mistral:instruct', 'qwen2.5:7b-instruct')")
    parser.add_argument("--base-url", default=None, help="URL do servidor do Ollama. Padrão: http://127.0.0.1:11434")
    parser.add_argument("--outdir", default="runs/run_" + datetime.now().strftime("%Y%m%d_%H%M%S"), help="Diretório de saída para resultados")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperatura do modelo (0 a 1)")
    parser.add_argument("--seed", type=int, default=7, help="Semente para reprodutibilidade (se suportado)")
    parser.add_argument("--timeout", type=float, default=120.0, help="Timeout (segundos) por amostra")
    parser.add_argument("--limit", type=int, default=None, help="Opcional: processar somente as N primeiras linhas")
    args = parser.parse_args()

    # Diretório de saída
    ensure_dir(args.outdir)

    # Caminho do prompt do sistema
    caminho_prompt = os.path.join(os.path.dirname(__file__), "prompts", "sentiment_prompt.txt")
    if not os.path.exists(caminho_prompt):
        print(f"[ERRO] Prompt não encontrado em {caminho_prompt}", file=sys.stderr)
        sys.exit(2)

    # Lê CSV
    df = pd.read_csv(args.csv)
    for coluna in ["artist", "song", "link", "text"]:
        if coluna not in df.columns:
            print(f"[ERRO] CSV deve conter a coluna '{coluna}'", file=sys.stderr)
            sys.exit(3)

    if args.limit is not None and args.limit > 0:
        df = df.head(args.limit)

    # Estruturas de saída
    predicoes = []
    metricas = {
        "model": args.model,
        "base_url": args.base_url or "http://127.0.0.1:11434",
        "temperature": args.temperature,
        "seed": args.seed,
        "started_at": datetime.now().isoformat(),
        "num_samples": len(df),
        "per_class_counts": {k: 0 for k in ROTULOS_VALIDOS},
        "timings_sec": [],
        "ollama_eval": {
            "eval_durations_ms": [],
            "prompt_eval_durations_ms": [],
            "eval_counts": [],
            "prompt_eval_counts": [],
        },
    }

    # Processamento linha a linha
    for _, linha in df.iterrows():
        texto = str(linha["text"] or "").strip()
        try:
            rotulo, info = classificar_linha(
                texto=texto,
                modelo=args.model,
                base_url=args.base_url,
                caminho_prompt_sistema=caminho_prompt,
                temperatura=args.temperature,
                semente=args.seed,
                tempo_limite=args.timeout,
            )
        except Exception as exc:
            rotulo, info = "Neutra", {"error": str(exc), "inference_seconds": None}  # fallback + registro

        if rotulo not in ROTULOS_VALIDOS:
            rotulo = "Neutra"

        metricas["per_class_counts"][rotulo] += 1
        if info.get("inference_seconds") is not None:
            metricas["timings_sec"].append(info["inference_seconds"])

        # Métricas internas do Ollama (se presentes)
        if "eval_duration_ms" in info:
            metricas["ollama_eval"]["eval_durations_ms"].append(info["eval_duration_ms"])
        if "prompt_eval_duration_ms" in info:
            metricas["ollama_eval"]["prompt_eval_durations_ms"].append(info["prompt_eval_duration_ms"])
        if "eval_count" in info:
            metricas["ollama_eval"]["eval_counts"].append(info["eval_count"])
        if "prompt_eval_count" in info:
            metricas["ollama_eval"]["prompt_eval_counts"].append(info["prompt_eval_count"])

        predicoes.append({
            "artist": linha["artist"],
            "song": linha["song"],
            "link": linha["link"],
            "text": texto,
            "predicted_sentiment": rotulo,
            "raw_info": info,
        })

    # Consolidação de métricas
    metricas["ended_at"] = datetime.now().isoformat()
    if metricas["timings_sec"]:
        metricas["timing_summary"] = {
            "avg": sum(metricas["timings_sec"]) / len(metricas["timings_sec"]),
            "min": min(metricas["timings_sec"]),
            "max": max(metricas["timings_sec"]),
        }
    else:
        metricas["timing_summary"] = {"avg": None, "min": None, "max": None}

    # Caminhos de saída
    caminho_predicoes_csv = os.path.join(args.outdir, "predicoes.csv")
    caminho_predicoes_jsonl = os.path.join(args.outdir, "predicoes.jsonl")
    caminho_metricas_json = os.path.join(args.outdir, "metrics.json")
    caminho_grafico = os.path.join(args.outdir, "class_counts.png")
    caminho_relatorio = os.path.join(args.outdir, "report.md")

    # Salva CSV resumido de predições
    with open(caminho_predicoes_csv, "w", encoding="utf-8", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["artist", "song", "link", "predicted_sentiment"])
        for p in predicoes:
            writer.writerow([p["artist"], p["song"], p["link"], p["predicted_sentiment"]])

    # Salva JSONL detalhado
    with open(caminho_predicoes_jsonl, "w", encoding="utf-8") as fjl:
        for p in predicoes:
            fjl.write(json.dumps(p, ensure_ascii=False) + "\n")

    # Salva métricas
    with open(caminho_metricas_json, "w", encoding="utf-8") as fm:
        json.dump(metricas, fm, ensure_ascii=False, indent=2)

    # Gráfico de barras por classe
    save_bar_chart(
        counts=metricas["per_class_counts"],
        title="Distribuição das classes previstas",
        out_path=caminho_grafico
    )

    # Relatório Markdown (usa template se existir)
    caminho_template = os.path.join(os.path.dirname(__file__), "eval_report_template.md")
    try:
        with open(caminho_template, "r", encoding="utf-8") as ft:
            template = ft.read()
    except FileNotFoundError:
        template = (
            "# Relatório de Classificação\n\n"
            "## Resumo\n\n"
            "- Modelo: {model}\n- Amostras: {num_samples}\n\n"
            "## Contagem por classe\n\n"
            "{class_table}\n\n"
            "## Métricas de desempenho\n\n"
            "- Tempo médio por amostra (s): {avg_time}\n- Mín: {min_time}\n- Máx: {max_time}\n\n"
            "## Observações\n\n"
            "- Ajuste a temperatura/seed para estabilidade.\n"
            "- Use modelos *instruct* se notar respostas verbosas.\n"
        )

    tabela_classes = ""
    for classe, qtd in metricas["per_class_counts"].items():
        tabela_classes += f"- {classe}: {qtd}\n"

    relatorio = template.format(
        model=metricas["model"],
        num_samples=metricas["num_samples"],
        class_table=tabela_classes,
        avg_time=(metricas["timing_summary"]["avg"] if metricas["timing_summary"]["avg"] is not None else "n/d"),
        min_time=(metricas["timing_summary"]["min"] if metricas["timing_summary"]["min"] is not None else "n/d"),
        max_time=(metricas["timing_summary"]["max"] if metricas["timing_summary"]["max"] is not None else "n/d"),
        chart_path=os.path.basename(caminho_grafico),
    )

    with open(caminho_relatorio, "w", encoding="utf-8") as fr:
        fr.write(relatorio)

    # Logs finais
    print(f"[OK] Predições: {caminho_predicoes_csv}")
    print(f"[OK] Métricas:  {caminho_metricas_json}")
    print(f"[OK] Gráfico:   {caminho_grafico}")
    print(f"[OK] Relatório: {caminho_relatorio}")


if __name__ == "__main__":
    principal()
