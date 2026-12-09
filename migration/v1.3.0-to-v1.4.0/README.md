# Migration note — aisc-plugin-ragas (v1.3.0 → v1.4.0)

Base branch `main` @ `2e59346`; this branch: `migration/v1.3.0-to-v1.4.0` (not pushed).
Authoritative guide: `aisc/docs/migrations/v1.3.0-to-v1.4.0.md` (plugin-interface 0.3.0→0.10.0, plugin-manager 0.3.0→0.7.0; `input_providers` removed; slots via `@evaluation_input`; adapter ABI with source/reader/translator; an endpoint = an address source + a translator).

## What changes affect this plugin
Breaking: `json_input_provider.py` imported the removed `aisc_plugin_interface.input_providers` (`BaseInputProvider`) and the `dataset-file` slot passed `input_provider_class=RawBytesProvider`, so the plugin failed with an ImportError on the current interface.

## Code change needed?
Migrated. The slot now declares its value type (`accepts=["file"]`, bytes) and the runtime hands the raw file; the plugin's existing `_load_dataset_frame` parses CSV/JSON (unchanged). Deleted the provider module (all three provider classes) and the import.

## Steps taken on this branch
- `src/aisc_plugin_ragas/plugin.py`: `input_provider_class=RawBytesProvider` → `accepts=["file"]`; removed the provider import.
- Deleted `src/aisc_plugin_ragas/json_input_provider.py`.
- Bumped `aisc-plugin-interface>=0.10.0`.

## Verify
Import check on the current interface: `aisc_plugin_ragas.plugin` imports; slot is `[('dataset-file', ['file'])]`.

