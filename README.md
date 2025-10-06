# Classificação de Sentimento de Letras (Ollama + Mistral)

Projeto simples para classificar letras de músicas em **Positiva / Neutra / Negativa** usando um **LLM local** via [Ollama](https://ollama.com).

> Requisitos do CSV: `artist,song,link,text`

## 1) Instalação

1. Instale o Ollama e baixe um modelo (ex: Mistral):
   ```bash
   # Linux/macOS/WSL: veja instruções em https://ollama.com
   ollama pull mistral
   # Alternativas (teste o que performar melhor para você):
   # ollama pull mistral:instruct
   # ollama pull qwen2.5:7b-instruct
   ```

2. Crie um ambiente Python 3.10+ e instale dependências:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # no Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

## 2) Execução

Supondo que seu CSV está em `dados.csv`:

```bash
python classify_lyrics.py --csv dados.csv --model mistral --outdir runs/run_mistral
```

Parâmetros úteis:
- `--model`: nome do modelo no Ollama (`mistral`, `mistral:instruct`, etc.)
- `--base-url`: se o servidor Ollama NÃO está em `http://127.0.0.1:11434`
- `--temperature`: `0.0` recomendado para consistência
- `--seed`: fixa a semente (se suportada) para reprodutibilidade
- `--limit`: processa apenas N linhas para testes rápidos

Saídas geradas em `--outdir`:
- `predicoes.csv`: artista, música, link, `predicted_sentiment`
- `predicoes.jsonl`: com `raw_response` e metadados por linha
- `metrics.json`: agregados de tempo e contagens por classe
- `class_counts.png`: gráfico simples das classes
- `report.md`: resumo com observações de desempenho

## 3) Métricas de desempenho (20% da nota)

O script registra:
- **Latência por amostra** (s) e resumo (média, mín., máx.).
- **Contagem por classe** (distribuição).
- **Métricas do Ollama**, quando disponíveis: `eval_count`, `prompt_eval_count`, `eval_duration`, etc.

> Dicas para análise no seu relatório:
> - Compare `mistral` vs `mistral:instruct` (estabilidade x verbosidade).
> - Teste `temperature` (0.0 vs 0.3) e veja variação de latência e consistência.
> - Avalie **throughput**: total de amostras / tempo total.
> - Se tiver **rotulagem humana** para uma amostra, calcule acurácia/precisão (opcional).
> - Impactos: tamanho do contexto (letras longas), chunking (se precisar), hardware (CPU vs GPU), e seed.

## 4) Observações importantes

- O prompt força **saída JSON mínima**. O parser ainda é tolerante e tem *fallback*.
- Em caso de resposta fora do formato, definimos como **Neutra** (política conservadora).
- Se suas letras forem muito longas, considere **reduzir** ou **resumir** antes de classificar.

## 5) Exemplos rápidos

Testar apenas 5 linhas:
```bash
python classify_lyrics.py --csv sample.csv --limit 5 --temperature 0.0
```

Mudar servidor Ollama:
```bash
python classify_lyrics.py --csv sample.csv --base-url http://localhost:11434
```

## 6) Estrutura

```
.
├── classify_lyrics.py
├── utils.py
├── prompts/
│   └── sentiment_prompt.txt
├── requirements.txt
├── sample.csv
└── eval_report_template.md
```

Boa sorte e bons experimentos! 🎧
