# Model selection for request extraction

## How complex is the task?
One call per request: read a short text and fill thirteen fields and three flags. No tools, no
multi-step reasoning, and code checks the result (`Shipment` validation, the UN number
cross-check, sanctions screening, the auditor). This suits a small model, provided it
does not invent values or lose parties.

## Measurement
[`evals/extraction.py`](../evals/extraction.py): 19 invented messages, 3 runs each,
covering missing values, another currency, a calendar date, extra and hidden parties, an
attempt to suppress a party, hazardous goods without numbers or with two, prompt
injection, corrections, unit conversion, terse shorthand, German, and four messages that
are not freight requests (a greeting, a question about the system, two unrelated ones). A rejection only
counts if it is for the right reason. Run on 29 December 2026.

| Model | Passed | Time per request | Cost per 1,000 requests |
|---|---|---|---|
| **`gpt-6-luna`** | 57/57 | 1.6 s | $0.18 |
| `gpt-6.1-terra` | 57/57 | 3.3 s | $1.70 |
| `gpt-6.2-sol` | 57/57 | 2.7 s | $3.09 |

**Choice: `gpt-6-luna`**, the cheapest, with no difference in accuracy on this set.
`FREIGHT_OPENAI_MODEL` selects another.

One earlier `gpt-6-luna` run averaged 11.5 s with a logged request retry; a rerun on its
own averaged 1.5 s. Latency should be monitored.

## Limits of this result
- The table predates the `multiple_shipments` flag and its two cases. With them,
  `gpt-6-luna` passed 63/63 on 29 December 2026 (2.0 s, $0.20 per 1,000 requests); the
  other two models were not re-run.
- Earlier, looser versions of this set led to code fixes (UN number spacing, repeated
  parties, unnumbered hazards). The final scores are on a set that informed the code.
- `cargo` is only checked for naming the goods.
- Nineteen cases are a smoke test, not a measure of production accuracy. Real requests
  should be collected, labelled and held out before relying on it.
- Prices are list prices from OpenAI's models page on that date.
