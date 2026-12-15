# EXP-02 Data Provenance, Schema & Split Audit

## Provenance & License

- **Source:** fully synthetic Spanish technical-incident corpus generated locally by `src/00_generate_corpus.py` (Python stdlib only, deterministic seed `42`); no external or third-party text is copied.
- **License:** `CC0-1.0` (public domain dedication).
- **Task:** single-turn structured JSON incident triage. The user prompt contains a Spanish ticket report with category/severity/component/tag cues plus varied context (environment, area, date, shift, analyst). The assistant must return only a strict JSON object with keys `categoria`, `severidad`, `componente`, `requiere_escalamiento`, `etiquetas`. JSON key order is permuted per row to preserve output diversity (Gate 1).
- **Schema:** `data/schema.json` (JSON Schema Draft 2020-12):
  - `categoria`: one of `red`, `base_de_datos`, `autenticacion`, `despliegue`, `rendimiento`, `seguridad`, `almacenamiento`, `aplicacion`
  - `severidad`: one of `baja`, `media`, `alta`, `critica`
  - `componente`: one of 16 service names
  - `requiere_escalamiento`: boolean (`true` if severity is `alta`/`critica` or tags include `fuga_datos`, `phishing`, `datos_corruptos`)
  - `etiquetas`: sorted list of 1–3 tags from 16 allowed tags (cue phrases are embedded in the prompt)
- **Canary set:** `data/raw/canary_set.jsonl` — 40 fixed general-capability prompts (15 `razonamiento`, 15 `seguimiento_instrucciones`, 10 `sentido_comun_negacion`) with deterministic scoring rubrics (`exact_normalized`, `json_equals`, `word_count`, `comma_items`).

## Raw Corpus & Deduplication

| Stage | Rows | Notes |
| :--- | ---: | :--- |
| Raw `data/raw/corpus.jsonl` | 2,600 | 2,000 unique rows + 400 exact duplicates + 200 near duplicates |
| Exact SHA-256 dedup dropped | 400 | NFKC/lowercase/whitespace-normalized `prompt + "\n" + output` hash |
| MinHash LSH near dedup dropped | 200 | 5-word shingles, `datasketch` LSH candidate threshold 0.70 for recall, `num_perm=256`, seed 42, exact Jaccard `>= 0.85` verified |
| Deduplicated corpus | 2,000 | target for `val_set` + `D100` |

Near duplicates are single-token ticket-id perturbations of real unique rows with identical labels; their exact 5-word-shingle Jaccard is `0.90–0.92` (>= 0.85).

## Split Counts & Set Assertions

| Split | Rows | Noise rows | Noise fraction |
| :--- | ---: | ---: | ---: |
| `val_set.jsonl` | 400 | 0 | 0.00% |
| `d25.jsonl` | 400 | 51 | 12.75% |
| `d50.jsonl` | 800 | 104 | 13.00% |
| `d100.jsonl` | 1,600 | 200 | 12.50% |
| `train_probe.jsonl` (⊂ `d25`) | 200 | 28 | 14.00% |
| `sanity_64.jsonl` (⊂ `d25`, clean) | 64 | 0 | 0.00% |

All 20 assertions in `data/splits/split_manifest.json` passed:

- Strict nesting: `d25 ⊂ d50 ⊂ d100` (sizes 400 < 800 < 1600).
- `val_set ∩ d100 = ∅` by ids and prompt strings.
- `train_probe ⊆ d25`, `sanity_64 ⊆ d25`, all `sanity_64` and `val_set` rows have `meta.noise_injected = false`.
- Exact 5-word-shingle Jaccard max between every `val_set × d100` pair = **0.5205** (< 0.85); zero pairs >= 0.85; zero intra-deduplicated pairs >= 0.85.
- Gate 1 top-3-word assistant prefix share: `d100` **4.06%**, `val_set` **5.50%**, `d25` 4.25%, `d50` 3.50%, `train_probe` 5.00%, `sanity_64` 4.69% (all ≤ 10%).
- Gate 2 single-turn exemption documented in the manifest (structured single-turn task; diversity enforced via key-order permutations and catalogue combinations).

## Controlled Label Noise

Natural noise in this synthetic corpus is nil, so **10.0% controlled label corruption** was injected into the 2,000-row deduplicated corpus: 25 rows per category (200/2000 = 10.0%), rotating across `categoria`, `severidad`, `componente`, `etiquetas`, and `requiere_escalamiento`. Corrupted rows remain valid under the JSON schema. Raw corpus noise is 251/2,600 = 9.65% because duplicates copy the noisy source rows; after dedup it is exactly 200/2,000 = 10.0%. `val_set` and `sanity_64` are drawn strictly from clean rows, so training splits carry 12.5% (d100) noise, with `train_probe` at 14.0% due to deterministic sampling. Each row records `meta.noise_injected` and `meta.noise_type` (metadata is never shown to the model).

## Audit Artifacts

- `data/splits/split_manifest.json` — full audit: counts, SHA-256 hashes of every split/raw/canary file, dedup drop counts, Gate 1 per-split stats, leakage max Jaccard, assertion log, provenance/license.
- `results/data_audit.json` — identical copy of the manifest for the staging report.
