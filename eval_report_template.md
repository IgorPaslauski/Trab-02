# Relatório de Classificação

## Resumo
- Modelo: {model}
- Amostras: {num_samples}

## Contagem por classe
{class_table}

![Distribuição das classes]({chart_path})

## Métricas de desempenho
- Tempo médio por amostra (s): {avg_time}
- Mín: {min_time}
- Máx: {max_time}

### Métricas do Ollama (quando disponíveis)
- `eval_count` (média): calcule a média a partir do `metrics.json`
- `eval_duration_ms` (média): idem
- `prompt_eval_count` / `prompt_eval_duration_ms`: idem

## Observações e impactos
- Comprimento da letra pode aumentar latência por contexto maior.
- `temperature=0.0` reduz variação e ajuda a manter o formato JSON.
- Modelos *instruct* tendem a obedecer melhor ao formato, às vezes com pequena penalidade de tempo.
- Hardware (CPU/GPU) e concorrência de requisições afetam desempenho.
