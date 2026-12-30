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
