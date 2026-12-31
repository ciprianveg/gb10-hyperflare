# RigMark run — NemoChonk-Flash-422B-A24B, GB10 TP4

- **Source:** RigMark `github.com/alexellis/rigmark` tag `v0.0.4` (git `218c8ae89a87`, clean), protocol 1.3.0.
- **Result:** `nemochonk-flash-422b-gb10-tp4.json` (raw receipt, sha256 `051988c8b2b69182…`) and
  `nemochonk-flash-422b-gb10-tp4.card.txt`.
- **Metadata:** `metadata.json` (operator-declared appliance fields embedded in the receipt).
- **Run:** one 4-node TP4 instance running the published core (draft tokens 7, max concurrency 8),
  reached through the publisher's request router, which passed every request of this run directly
  to that instance; the metadata describes that arrangement. Quiet nodes, `reasoning_effort: none`
  in every request (`--extra-body '{"reasoning_effort":"none"}'`), comparison ID
  `nemochonk-gb10-tp4-20261231-pd-run2`.
- **Command used:**

  ```sh
  OPENAI_API_KEY=YOUR_KEY python3 bench.py \
    --base-url http://HOST:8000 \
    --model NemoChonk-Flash-422B-A24B-Preview \
    --label nemochonk-flash-422b-gb10-tp4 \
    --comparison-id nemochonk-gb10-tp4-20261231-pd-run2 \
    --metadata metadata.json \
    --extra-body '{"reasoning_effort":"none"}'
  ```

## Results (medians)

| RigMark cell | Result |
|---|---|
| Decode, one stream — prose | 47.0 tok/s (range 46.3–47.5), last output 14.5 s |
| Decode, one stream — code | 79.0 tok/s (74.2–80.1), last output 25.6 s |
| Decode, one stream — structured JSON | 94.7 tok/s (93.9–99.2), last output 7.3 s |
| Cold prefill 8K / 32K / 64K | 3,699 / 3,693 / 3,646 tok/s (TTFT 2.21 / 8.87 / 17.98 s) |
| Immediate replay TTFT | 0.01–0.03 s |
| Capped concurrent generation (code, 256-token cap) | C1 65.7, C2 102.2, C4 145.4 aggregate tok/s |
| Output gates | 15/15 passed |

`reasoning_effort: none` is a model-specific setting and makes this a no-thinking run; the
comparison ID and extra request body are part of the receipt. The core fixes sampling
(temperature 1.0, top_p 1.0, min_p 0.005), so RigMark's temperature/top_p request fields are
ignored by the server. Capped concurrency is a generation-capacity test (output cap 256 tokens),
not completed agent work; the prose and code single-stream cells are agent-shaped prompts with
the 8,192-token cap.
