# Relatório de Classificação

## Resumo
- Modelo: mistral
- Amostras: 100

## Contagem por classe
- Positiva: 45
- Neutra: 11
- Negativa: 44


![Distribuição das classes](class_counts.png)

## Métricas de desempenho
- Tempo médio por amostra (s): 0.7948900842666626
- Mín: 0.4423828125
- Máx: 1.3076589107513428

### Métricas do Ollama (quando disponíveis)
- `eval_count` (média): calcule a média a partir do `metrics.json`
- `eval_duration_ms` (média): idem
- `prompt_eval_count` / `prompt_eval_duration_ms`: idem

## Observações e impactos
- Comprimento da letra pode aumentar latência por contexto maior.
- `temperature=0.0` reduz variação e ajuda a manter o formato JSON.
- Modelos *instruct* tendem a obedecer melhor ao formato, às vezes com pequena penalidade de tempo.
- Hardware (CPU/GPU) e concorrência de requisições afetam desempenho.
