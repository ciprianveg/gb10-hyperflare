# Example launch files for NemoChonk-Flash-422B-A24B (GB10 TP4)

- `manage-flare-model.sh`: model-agnostic launcher (start / stop / status / logs / restart / nst / test-api / bench ...),
  with the original cluster-specific defaults replaced by placeholders.
- `NemoChonk-Flash-422B-A24B.env.example`: configuration of the published core; replace every `<PLACEHOLDER>`
  (paths, node addresses, API key, publisher keys and fingerprint) and save it as `NemoChonk-Flash-422B-A24B.env`.
- `manageNemoChonkFlare.sh`: thin wrapper that selects that configuration.

Put the three files in one directory as `packaging/nemochonk-tp4/` (the wrapper looks for the config there, or takes
`FLARE_MODEL_CFG=<config>`), then run `./manageNemoChonkFlare.sh start 7 0` on the head node; the launcher starts the
peers over SSH. The runtime binary, the container image and the signed core must already be present on every node as
described in the top-level `README.md`.
- The launcher mounts two storage directories into every container. Set both before starting (environment
  variables on the host that runs the launcher, or in the configuration file): `FLARE_MODELS11_MOUNT_SRC`, the
  directory that holds the core (mounted as `/models11`; the configuration refers to it as `/models11/...`), and
  `FLARE_MODELS2B_MOUNT_SRC` (mounted as `/models2b`; this core does not use it, any existing directory will do).
  If one of them is missing on a node, the launcher names the missing path and starts nothing.
- `game-bench-thinking-none.sh`: sends the Snake-game coding prompt with `reasoning_effort: none` (reasoning off) and
  prints per-stream and aggregate token rates. Run it against a serving endpoint; the first argument is the number of
  concurrent streams (1 to 8):

  ```sh
  BASE_URL=http://HEAD_IP:8000/v1 API_KEY=YOUR_KEY ./game-bench-thinking-none.sh 8
  ```

  Optional environment: `STREAMS` (alternative to the argument, default 1), `MAX_TOKENS` (default 4000), `SEED`
  (default 500), `MODEL` (default `NemoChonk-Flash-422B-A24B-Preview`). `API_KEY` can be omitted when the server has
  no key.
