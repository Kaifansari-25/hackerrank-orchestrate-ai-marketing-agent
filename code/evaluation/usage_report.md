# Token Usage and Cost Report — Full Scored Run

- **Generated (UTC)**: `2026-12-12T22:37:46.953611+00:00`
- **Input Dataset**: `E:\hackerrank-orchestrate-december26-main\dataset\marketing_requests.csv` (500 requests)
- **Generated Output**: `E:\hackerrank-orchestrate-december26-main\output.csv`
- **Provider**: Google Gemini API (`google-genai` SDK)

## Overall Totals

| Metric | Value |
| --- | ---: |
| Requests Processed | 500 |
| Total Model Calls | 576 |
| Total Input Tokens | 4,706,438 |
| Total Output Tokens (Response + Thinking) | 3,397,689 |
| — Response Candidate Tokens | 757,679 |
| — Thinking Tokens | 2,640,010 |
| **Total Tokens** | **8,104,127** |
| **Average Tokens per Request** | **16,208.3** |
| **Estimated Total Cost (USD)** | **$2.3621** |
| **Estimated Cost per Request (USD)** | **$0.00472** |

## Per-Model Breakdown

| Provider | Model | Calls | Input Tokens | Output Tokens (Resp + Think) | Total Tokens | Avg Tokens / Req | Est. Cost (USD) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Google Gemini | `gemini-3.1-flash-lite` | 180 | 1,601,372 | 1,365,301 (211,409 + 1,153,892) | 2,966,673 | 5,933.3 | $0.7044 |
| Google Gemini | `gemini-3.5-flash` | 10 | 87,243 | 55,409 (14,139 + 41,270) | 142,652 | 285.3 | $0.1647 |
| Google Gemini | `gemini-3.5-flash-lite` | 362 | 2,914,359 | 1,895,329 (508,435 + 1,386,894) | 4,809,688 | 9,619.4 | $1.0331 |
| Google Gemini | `gemini-3.7-flash` | 8 | 75,023 | 55,297 (11,661 + 43,636) | 130,320 | 260.6 | $0.1607 |
| Google Gemini | `gemini-4-hydrogen` | 16 | 28,441 | 26,353 (12,035 + 14,318) | 54,794 | 109.6 | $0.2991 |

## Per-Phase Breakdown

| Model | Phase | Thinking Level | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemini-3.1-flash-lite` | `case_planning` | `HIGH` | 9 | 79,852 | 579,173 | 659,025 | $0.2397 |
| `gemini-3.1-flash-lite` | `case_planning` | `MEDIUM` | 162 | 1,474,836 | 331,629 | 1,806,465 | $0.2783 |
| `gemini-3.1-flash-lite` | `case_repair` | `HIGH` | 7 | 35,577 | 450,158 | 485,735 | $0.1836 |
| `gemini-3.1-flash-lite` | `case_repair` | `MEDIUM` | 2 | 11,107 | 4,341 | 15,448 | $0.0028 |
| `gemini-3.5-flash` | `case_planning` | `HIGH` | 9 | 81,565 | 51,856 | 133,421 | $0.1541 |
| `gemini-3.5-flash` | `case_repair` | `HIGH` | 1 | 5,678 | 3,553 | 9,231 | $0.0106 |
| `gemini-3.5-flash-lite` | `case_planning` | `HIGH` | 312 | 2,718,495 | 1,779,353 | 4,497,848 | $0.9678 |
| `gemini-3.5-flash-lite` | `case_repair` | `HIGH` | 16 | 75,687 | 62,710 | 138,397 | $0.0321 |
| `gemini-3.5-flash-lite` | `media_indexing` | `MEDIUM` | 26 | 59,527 | 35,635 | 95,162 | $0.0201 |
| `gemini-3.5-flash-lite` | `media_indexing_batch` | `MEDIUM` | 8 | 60,650 | 17,631 | 78,281 | $0.0131 |
| `gemini-3.7-flash` | `case_planning` | `HIGH` | 8 | 75,023 | 55,297 | 130,320 | $0.1607 |
| `gemini-4-hydrogen` | `media_indexing` | `MEDIUM` | 16 | 28,441 | 26,353 | 54,794 | $0.2991 |

## Pricing Assumptions

Estimated USD cost uses configured per-million-token rates (thinking tokens billed at output token rate):

- `gemini-3.1-flash-lite`: input `$0.1000` / 1M tokens, output (including thinking) `$0.4000` / 1M tokens, cached input `$0.0250` / 1M tokens.
- `gemini-3.5-flash`: input `$0.3000` / 1M tokens, output (including thinking) `$2.5000` / 1M tokens, cached input `$0.0750` / 1M tokens.
- `gemini-3.5-flash-lite`: input `$0.1000` / 1M tokens, output (including thinking) `$0.4000` / 1M tokens, cached input `$0.0250` / 1M tokens.
- `gemini-3.6-flash`: input `$0.3000` / 1M tokens, output (including thinking) `$2.5000` / 1M tokens, cached input `$0.0750` / 1M tokens.
- `gemini-3.7-flash`: input `$0.3000` / 1M tokens, output (including thinking) `$2.5000` / 1M tokens, cached input `$0.0750` / 1M tokens.
- `gemini-4-hydrogen`: input `$1.2500` / 1M tokens, output (including thinking) `$10.0000` / 1M tokens, cached input `$0.3125` / 1M tokens.
