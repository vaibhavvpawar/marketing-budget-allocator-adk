# Token Usage and Cost Analysis

- **Requests in Run:** 500
- **Source Input:** `D:\Project\hackerrank-orchestrate-december26\dataset\marketing_requests.csv`
- **Generated Output:** `D:\Project\hackerrank-orchestrate-december26\output.csv`

## Per-Model Breakdown

| Provider | Model Name | Model Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Estimated Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FreeLLMAPI (OpenAI Gateway) | `Mistral-Small-3.2-24B-Instruct-2506` | 1 | 8,537 | 1,004 | 0 | 9,541 | $0.0019 |
| Google Gemini | `gemini-3.6-flash` | 18 | 84,795 | 10,328 | 2,047 | 97,170 | $0.0201 |
| Google Gemini | `gemini-4-neon` | 1131 | 7,456,503 | 1,010,271 | 794,165 | 9,260,939 | $2.2011 |
| FreeLLMAPI (OpenAI Gateway) | `gpt-oss-20b` | 1 | 7,678 | 3,360 | 0 | 11,038 | $0.0032 |
| FreeLLMAPI (OpenAI Gateway) | `kilo-auto/free` | 2 | 18,470 | 5,092 | 3,332 | 23,562 | $0.0078 |
| FreeLLMAPI (OpenAI Gateway) | `nvidia/nemotron-3-ultra-550b-a55b:free` | 2 | 14,819 | 86 | 21 | 14,905 | $0.0023 |
| FreeLLMAPI (OpenAI Gateway) | `nvidia/nemotron-3.5-lightning:free` | 2 | 11,904 | 4,318 | 2,642 | 16,222 | $0.0060 |
| FreeLLMAPI (OpenAI Gateway) | `openai/gpt-oss-20b` | 1 | 2,984 | 40 | 13 | 3,024 | $0.0005 |
| FreeLLMAPI (OpenAI Gateway) | `qwen/qwen3.8-27b` | 1 | 3,231 | 63 | 0 | 3,294 | $0.0005 |

## Overall Totals & Per-Request Averages

| Metric | Value |
| --- | --- |
| Total Model Calls | 1,159 |
| Total Input Tokens | 7,608,921 |
| Total Output Tokens (excl. thinking) | 1,034,562 |
| Total Thinking Tokens | 802,220 |
| Total Tokens | 9,439,695 |
| Average Tokens per Request | 18,879.4 |
| Estimated Total Cost (USD) | $2.2434 |
| Estimated Cost per Request (USD) | $0.004487 |

> Note: Estimated cost uses reference Gemini Flash token rates ($0.15 / 1M input tokens, $0.60 / 1M output+thinking tokens).
