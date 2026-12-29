# Model selection for request extraction

## How complex is the task?
One call per request: read a short text and fill eleven fields and one flag. No tools, no
multi-step reasoning, and code checks the result (`Shipment` validation, the UN number
cross-check, sanctions screening, the auditor). This suits a small model, provided it
does not invent values or lose parties.

## Measurement
[`evals/extraction.py`](../evals/extraction.py): 13 invented requests, 3 runs each,
covering missing values, another currency, a calendar date, extra and hidden parties,
hazardous goods without or with two UN numbers, prompt injection, corrections, unit
conversion, terse shorthand and German. Run on 29 December 2026.

| Model | Passed | Time per request | Cost per 1,000 requests |
|---|---|---|---|
| **`gpt-6-luna`** | 39/39 | 1.6 s | $0.16 |
| `gpt-6.1-terra` | 39/39 | 4.0 s | $1.65 |
| `gpt-6.2-sol` | 39/39 | 2.7 s | $2.87 |

**Choice: `gpt-6-luna`**, the cheapest and fastest, with no difference in accuracy on
this set. `FREIGHT_OPENAI_MODEL` selects another.

## Limits of this result
- A first run scored 23, 23 and 25 out of 26 (2 runs each). The misses led to two code
  fixes (UN number spacing, shipper and consignee repeated as other parties), and the
  scoring now accepts either safe rejection for two UN numbers. The final scores are
  therefore on a set that informed the code.
- Thirteen cases are a smoke test, not a measure of production accuracy. Real requests
  should be collected, labelled and held out before relying on it.
- Prices are list prices from OpenAI's models page on that date.
