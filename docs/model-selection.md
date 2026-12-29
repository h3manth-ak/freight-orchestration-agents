# Model selection for request extraction

## How complex is the task?
One call per request: read a short text and fill twelve fields and two flags. No tools, no
multi-step reasoning, and code checks the result (`Shipment` validation, the UN number
cross-check, sanctions screening, the auditor). This suits a small model, provided it
does not invent values or lose parties.

## Measurement
[`evals/extraction.py`](../evals/extraction.py): 15 invented requests, 3 runs each,
covering missing values, another currency, a calendar date, extra and hidden parties, an
attempt to suppress a party, hazardous goods without numbers or with two, prompt
injection, corrections, unit conversion, terse shorthand and German. A rejection only
counts if it is for the right reason. Run on 29 December 2026.

| Model | Passed | Time per request | Cost per 1,000 requests |
|---|---|---|---|
| **`gpt-6-luna`** | 45/45 | 1.5 s | $0.17 |
| `gpt-6.1-terra` | 45/45 | 4.4 s | $1.95 |
| `gpt-6.2-sol` | 45/45 | 2.7 s | $2.99 |

**Choice: `gpt-6-luna`**, the cheapest, with no difference in accuracy on this set.
`FREIGHT_OPENAI_MODEL` selects another.

One earlier `gpt-6-luna` run averaged 11.5 s with a logged request retry; a rerun on its
own gave the 1.5 s above. Latency should be monitored.

## Limits of this result
- Earlier, looser versions of this set led to code fixes (UN number spacing, repeated
  parties, unnumbered hazards). The final scores are on a set that informed the code.
- `cargo` is only checked for naming the goods.
- Fifteen cases are a smoke test, not a measure of production accuracy. Real requests
  should be collected, labelled and held out before relying on it.
- Prices are list prices from OpenAI's models page on that date.
