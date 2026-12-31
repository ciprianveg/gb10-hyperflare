# RigMark run — NemoChonk-Flash-422B-A24B, GB10 TP4

- **RigMark:** `github.com/alexellis/rigmark` tag `v0.0.4` (git `218c8ae89a87`, clean), protocol 1.3.0.
- **Result:** `nemochonk-flash-422b-gb10-tp4-none.json` (raw receipt, sha256
  `1d0ccb9c34869373…` per the card) and `nemochonk-flash-422b-gb10-tp4-none.card.txt`.
- **Metadata:** `metadata.json` (operator-declared appliance fields embedded in the receipt).
- **Run:** single 4-node TP4 instance (`flare run` of the published core, draft tokens 7,
  max concurrency 8), quiet endpoint, `reasoning_effort: none` in every request
  (`--extra-body '{"reasoning_effort":"none"}'`), comparison ID
  `nemochonk-gb10-tp4-20261231-none`.
- **Command used:**

  ```sh
  OPENAI_API_KEY=YOUR_KEY python3 bench.py \
    --base-url http://HOST:8000 \
    --model NemoChonk-Flash-422B-A24B-Preview \
    --label nemochonk-flash-422b-gb10-tp4-none \
    --comparison-id nemochonk-gb10-tp4-20261231-none \
    --metadata metadata.json \
    --extra-body '{"reasoning_effort":"none"}'
  ```

## Results (medians)

| RigMark cell | Result |
|---|---|
| Decode, one stream — prose | 45.1 tok/s (range 43.5–46.4), last output 15.3 s |
| Decode, one stream — code | 74.1 tok/s (72.0–76.6), last output 30.9 s |
| Decode, one stream — structured JSON | 97.4 tok/s (89.0–98.4), last output 7.1 s |
| Cold prefill 8K / 32K / 64K | 3,697 / 3,659 / 3,608 tok/s (TTFT 2.22 / 8.96 / 18.16 s) |
| Immediate replay TTFT | 0.02 s |
| Capped concurrent generation (code, 256-token cap) | C1 62.8, C2 100.1, C4 148.7 aggregate tok/s |
| Output gates | 15/15 passed |

`reasoning_effort: none` is a model-specific setting and makes this a no-thinking run; the
comparison ID and extra request body are part of the receipt. The core fixes sampling
(temperature 1.0, top_p 1.0, min_p 0.005), so RigMark's temperature/top_p request fields are
ignored by the server. Capped concurrency is a generation-capacity test (output cap 256 tokens),
not completed agent work; the prose and code single-stream cells are agent-shaped prompts with
the 8,192-token cap.
