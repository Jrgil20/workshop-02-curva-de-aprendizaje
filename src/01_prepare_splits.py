#!/usr/bin/env python3
"""R0-PREP: SHA-256 + MinHash LSH dedup, Gate 1 audit, nested splits and assertions."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def normalize_for_hash(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = re.sub(r"\s+", " ", norm).strip()
    return norm


def tokenize_words(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text).lower()
    return re.findall(r"[a-z0-9áéíóúüñ]+", norm)


def shingle_set(text: str, k: int) -> set[str]:
    words = tokenize_words(text)
    if len(words) < k:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + k]) for i in range(len(words) - k + 1)}


def exact_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def gate1_stats(rows: list[dict], k: int = 3) -> dict:
    prefixes = [" ".join(r["output"].split()[:k]) for r in rows]
    counts = Counter(prefixes)
    top_prefix, top_count = counts.most_common(1)[0] if counts else ("", 0)
    n = len(rows)
    return {
        "n": n,
        "top_prefix_words": k,
        "top_prefix": top_prefix,
        "top_prefix_count": top_count,
        "top_prefix_share": top_count / n if n else 0.0,
        "distinct_prefixes": len(counts),
        "top_5_prefixes": [
            {"prefix": p, "count": c, "share": c / n if n else 0.0}
            for p, c in counts.most_common(5)
        ],
    }


def stratified_sample(
    rows: list[dict], size: int, strata_key, rng: random.Random
) -> list[dict]:
    groups: dict[str, list[dict]] = {}
    for r in rows:
        groups.setdefault(strata_key(r), []).append(r)
    total = len(rows)
    if size > total:
        raise ValueError(f"Requested stratified sample {size} > population {total}")
    strata = sorted(groups)
    quotas: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    allocated = 0
    for s in strata:
        exact = size * len(groups[s]) / total
        base = int(math.floor(exact))
        quotas[s] = base
        allocated += base
        remainders.append((exact - base, s))
    remainder_slots = size - allocated
    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, s in remainders[:remainder_slots]:
        quotas[s] += 1
    selected: list[dict] = []
    for s in strata:
        pool = sorted(groups[s], key=lambda r: r["id"])
        shuffled = list(pool)
        rng.shuffle(shuffled)
        selected.extend(shuffled[: quotas[s]])
    selected.sort(key=lambda r: r["id"])
    assert len(selected) == size
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = C.load_config(args.config)
    P = C.paths(cfg)
    ds_cfg = cfg["dataset"]
    seed = int(cfg.get("seed", 42))
    threshold = float(ds_cfg["near_dup_threshold"])
    num_perm = int(ds_cfg["minhash_num_perm"])
    shingle_k = int(ds_cfg["minhash_shingle_size"])

    raw_rows = C.read_jsonl(P["corpus_file"])
    raw_count = len(raw_rows)
    assert raw_count >= int(ds_cfg["raw_min_rows"]), (
        f"raw rows {raw_count} < required {ds_cfg['raw_min_rows']}"
    )
    assert len({r["id"] for r in raw_rows}) == raw_count, "raw ids not unique"
    for r in raw_rows:
        for key in ("id", "prompt", "output"):
            assert key in r and isinstance(r[key], str), f"bad raw row {r.get('id')}: {key}"

    # ---- Stage 1: exact SHA-256 dedup on normalized prompt+output ----
    seen_hashes: dict[str, str] = {}
    exact_kept: list[dict] = []
    exact_dropped: list[dict] = []
    for r in raw_rows:
        norm = normalize_for_hash(r["prompt"] + "\n" + r["output"])
        h = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if h in seen_hashes:
            exact_dropped.append({"id": r["id"], "duplicate_of": seen_hashes[h]})
        else:
            seen_hashes[h] = r["id"]
            r_copy = dict(r)
            r_copy["_exact_hash"] = h
            exact_kept.append(r_copy)
    after_exact = len(exact_kept)

    # ---- Stage 2: MinHash LSH near-duplicate dedup (J >= threshold) ----
    from datasketch import MinHash, MinHashLSH

    lsh_candidate_threshold = float(ds_cfg.get("near_dup_lsh_candidate_threshold", 0.70))
    lsh = MinHashLSH(threshold=lsh_candidate_threshold, num_perm=num_perm)
    minhashes: dict[str, MinHash] = {}
    shingle_sets: dict[str, set[str]] = {}
    near_kept: list[dict] = []
    near_dropped: list[dict] = []
    for r in exact_kept:
        text = r["prompt"] + "\n" + r["output"]
        shingles = shingle_set(text, shingle_k)
        m = MinHash(num_perm=num_perm, seed=seed)
        m.update_batch([s.encode("utf-8") for s in sorted(shingles)])
        candidates = sorted(lsh.query(m))
        matched = None
        best_j = -1.0
        for cand_id in candidates:
            j = exact_jaccard(shingles, shingle_sets[cand_id])
            if j > best_j:
                best_j = j
                matched = cand_id
        if matched is not None and best_j >= threshold:
            near_dropped.append(
                {
                    "id": r["id"],
                    "duplicate_of": matched,
                    "jaccard": round(best_j, 6),
                }
            )
            continue
        lsh.insert(r["id"], m)
        minhashes[r["id"]] = m
        shingle_sets[r["id"]] = shingles
        near_kept.append(r)

    deduped = near_kept
    deduped_count = len(deduped)
    assert deduped_count == int(ds_cfg["expected_dedup_total"]), (
        f"deduped count {deduped_count} != expected {ds_cfg['expected_dedup_total']} "
        f"(exact_drop={len(exact_dropped)}, near_drop={len(near_dropped)})"
    )

    # ---- Frozen stratified validation split (clean rows only) ----
    val_size = int(ds_cfg["val_size"])
    clean_deduped = [r for r in deduped if not r.get("meta", {}).get("noise_injected", False)]
    rng = random.Random(seed)
    val_rows = stratified_sample(
        clean_deduped, val_size, lambda r: r["meta"]["stratum"], rng
    )
    val_ids = {r["id"] for r in val_rows}
    remaining = [r for r in deduped if r["id"] not in val_ids]
    remaining.sort(key=lambda r: r["id"])
    rng_split = random.Random(seed + 1)
    rng_split.shuffle(remaining)

    d25_size = int(ds_cfg["d25_size"])
    d50_size = int(ds_cfg["d50_size"])
    d100_size = int(ds_cfg["d100_size"])
    assert len(remaining) == d100_size, (
        f"remaining {len(remaining)} != d100 size {d100_size}"
    )
    d25_rows = remaining[:d25_size]
    d50_rows = remaining[:d50_size]
    d100_rows = remaining[:d100_size]
    assert len(d25_rows) == d25_size
    assert len(d50_rows) == d50_size
    assert len(d100_rows) == d100_size

    # train_probe: fixed 200 stratified from D25
    rng_probe = random.Random(seed + 2)
    probe_size = int(ds_cfg["train_probe_size"])
    probe_rows = stratified_sample(
        d25_rows, probe_size, lambda r: r["meta"]["stratum"], rng_probe
    )

    # sanity_64: clean examples from D25 (no injected label noise)
    clean_d25 = [
        r for r in d25_rows if not r.get("meta", {}).get("noise_injected", False)
    ]
    assert len(clean_d25) >= int(ds_cfg["sanity_size"]), "not enough clean rows in D25"
    rng_sanity = random.Random(seed + 3)
    sanity_rows = stratified_sample(
        clean_d25,
        int(ds_cfg["sanity_size"]),
        lambda r: r["meta"]["stratum"],
        rng_sanity,
    )

    def strip_internal(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            rr = {k: v for k, v in r.items() if not k.startswith("_")}
            out.append(rr)
        return out

    splits = {
        "val_set": strip_internal(val_rows),
        "d25": strip_internal(d25_rows),
        "d50": strip_internal(d50_rows),
        "d100": strip_internal(d100_rows),
        "train_probe": strip_internal(probe_rows),
        "sanity_64": strip_internal(sanity_rows),
    }

    # ---- Canary validation ----
    canary_rows = C.read_jsonl(P["canary_file"])
    canary_size = int(ds_cfg["canary_size"])
    assert len(canary_rows) == canary_size, (
        f"canary rows {len(canary_rows)} != {canary_size}"
    )
    assert len({r["id"] for r in canary_rows}) == canary_size
    canary_by_cat = Counter(r["category"] for r in canary_rows)
    assert canary_by_cat == {
        "razonamiento": 15,
        "seguimiento_instrucciones": 15,
        "sentido_comun_negacion": 10,
    }, f"unexpected canary categories: {canary_by_cat}"
    for r in canary_rows:
        assert r.get("scoring", {}).get("type") in {
            "exact_normalized",
            "json_equals",
            "word_count",
            "comma_items",
            "contains_normalized",
            "regex",
        }, f"bad canary scoring: {r['id']}"

    # ---- Write split files ----
    P["splits_dir"].mkdir(parents=True, exist_ok=True)
    split_paths = {}
    for name, rows in splits.items():
        path = P["splits_dir"] / f"{name}.jsonl"
        C.write_jsonl(path, rows)
        split_paths[name] = path

    # ---- Programmatic assertions (5 hard gates + plan checks) ----
    ids = {name: {r["id"] for r in rows} for name, rows in splits.items()}
    assertions: dict[str, dict] = {}

    def record_assertion(name: str, condition: bool, detail: str):
        assertions[name] = {"passed": bool(condition), "detail": detail}
        assert condition, f"ASSERTION FAILED {name}: {detail}"

    record_assertion(
        "split_sizes",
        len(splits["val_set"]) == val_size
        and len(splits["d25"]) == d25_size
        and len(splits["d50"]) == d50_size
        and len(splits["d100"]) == d100_size
        and len(splits["train_probe"]) == probe_size
        and len(splits["sanity_64"]) == int(ds_cfg["sanity_size"]),
        f"val={len(splits['val_set'])}, d25={len(splits['d25'])}, "
        f"d50={len(splits['d50'])}, d100={len(splits['d100'])}, "
        f"train_probe={len(splits['train_probe'])}, "
        f"sanity_64={len(splits['sanity_64'])}",
    )
    record_assertion(
        "strict_nested_d25_d50_d100",
        ids["d25"] < ids["d50"] < ids["d100"],
        f"d25<d50={ids['d25'] < ids['d50']}, d50<d100={ids['d50'] < ids['d100']}, "
        f"|d25|={len(ids['d25'])}, |d50|={len(ids['d50'])}, |d100|={len(ids['d100'])}",
    )
    val_d100_inter = ids["val_set"] & ids["d100"]
    record_assertion(
        "val_d100_zero_id_intersection",
        len(val_d100_inter) == 0,
        f"|val ∩ d100| = {len(val_d100_inter)}",
    )
    record_assertion(
        "val_d100_zero_prompt_intersection",
        len(
            {r["prompt"] for r in splits["val_set"]}
            & {r["prompt"] for r in splits["d100"]}
        )
        == 0,
        "prompt-string intersection between val_set and d100 is zero",
    )
    record_assertion(
        "train_probe_subset_d25",
        ids["train_probe"] <= ids["d25"],
        f"|train_probe|={len(ids['train_probe'])}, "
        f"|probe ∩ d25|={len(ids['train_probe'] & ids['d25'])}",
    )
    record_assertion(
        "train_probe_subset_d100",
        ids["train_probe"] <= ids["d100"],
        "train_probe ⊆ d25 ⊆ d50 ⊆ d100",
    )
    record_assertion(
        "sanity_subset_d25",
        ids["sanity_64"] <= ids["d25"],
        f"|sanity ∩ d25|={len(ids['sanity_64'] & ids['d25'])}",
    )
    record_assertion(
        "sanity_clean_labels",
        all(not r.get("meta", {}).get("noise_injected", False) for r in splits["sanity_64"]),
        "all 64 sanity examples have noise_injected=false",
    )
    record_assertion(
        "val_clean_labels",
        all(not r.get("meta", {}).get("noise_injected", False) for r in splits["val_set"]),
        "all val_set examples have noise_injected=false",
    )
    record_assertion(
        "val_size_min_300",
        len(splits["val_set"]) >= 300,
        f"|val_set|={len(splits['val_set'])} >= 300",
    )
    record_assertion(
        "dedup_counts",
        len(exact_dropped) + len(near_dropped) == raw_count - deduped_count,
        f"raw={raw_count}, exact_dropped={len(exact_dropped)}, "
        f"near_dropped={len(near_dropped)}, deduped={deduped_count}",
    )

    # ---- Gate 1 prefix entropy audit ----
    gate1_per_split = {}
    for name, rows in splits.items():
        stats = gate1_stats(rows, k=int(ds_cfg["gate1_top_prefix_words"]))
        gate1_per_split[name] = stats
    gate1_limit = float(ds_cfg["gate1_max_share"])
    record_assertion(
        "gate1_top_prefix_d100_le_10pct",
        gate1_per_split["d100"]["top_prefix_share"] <= gate1_limit + 1e-12,
        f"top prefix share={gate1_per_split['d100']['top_prefix_share']:.4f} "
        f"<= {gate1_limit:.4f} (top prefix={gate1_per_split['d100']['top_prefix']!r}, "
        f"distinct={gate1_per_split['d100']['distinct_prefixes']})",
    )
    for name in ("val_set", "d25", "d50", "train_probe", "sanity_64"):
        record_assertion(
            f"gate1_top_prefix_{name}_le_10pct",
            gate1_per_split[name]["top_prefix_share"] <= gate1_limit + 1e-12,
            f"{name} top prefix share={gate1_per_split[name]['top_prefix_share']:.4f}",
        )

    # ---- Exact near-duplicate leakage check: max Jaccard val x d100 ----
    val_sets = {r["id"]: shingle_set(r["prompt"] + "\n" + r["output"], shingle_k) for r in splits["val_set"]}
    d100_sets = {r["id"]: shingle_set(r["prompt"] + "\n" + r["output"], shingle_k) for r in splits["d100"]}
    max_j = 0.0
    max_pair = None
    over_threshold_pairs = 0
    for vid, vs in val_sets.items():
        for did, ds in d100_sets.items():
            if not vs or not ds:
                continue
            inter = len(vs & ds)
            if inter == 0:
                continue
            j = inter / (len(vs) + len(ds) - inter)
            if j >= threshold - 1e-12:
                over_threshold_pairs += 1
            if j > max_j:
                max_j = j
                max_pair = (vid, did)
    record_assertion(
        "max_jaccard_val_d100_lt_085",
        max_j < threshold,
        f"exact max 5-word-shingle Jaccard val×d100={max_j:.4f} "
        f"(pair={max_pair}) < {threshold}",
    )
    record_assertion(
        "zero_val_d100_pairs_over_085",
        over_threshold_pairs == 0,
        f"pairs with Jaccard >= {threshold}: {over_threshold_pairs}",
    )

    # Also verify maximum exact Jaccard among deduped corpus rows is < 0.85
    deduped_sets = [
        shingle_set(r["prompt"] + "\n" + r["output"], shingle_k) for r in deduped
    ]
    # (reuse precomputed shingle sets when possible; this check is intra-corpus safety)
    intra_over = 0
    # Inverted index over shingles for fast candidate pair check near threshold.
    inv: dict[str, list[int]] = {}
    for idx, ss in enumerate(deduped_sets):
        for sh in ss:
            inv.setdefault(sh, []).append(idx)
    checked_pairs: set[tuple[int, int]] = set()
    for idx, ss in enumerate(deduped_sets):
        overl = Counter()
        for sh in ss:
            for other in inv.get(sh, []):
                if other > idx:
                    overl[other] += 1
        for other, inter in overl.items():
            if inter / (len(ss) + len(deduped_sets[other]) - inter) >= threshold - 1e-12:
                intra_over += 1
    record_assertion(
        "intra_deduped_pairs_over_threshold_zero",
        intra_over == 0,
        f"pairs in deduplicated 2000-row corpus with Jaccard >= {threshold}: {intra_over}",
    )

    # ---- Label noise stats ----
    def noise_stats(rows: list[dict]) -> dict:
        noisy = sum(1 for r in rows if r.get("meta", {}).get("noise_injected", False))
        return {
            "rows": len(rows),
            "noisy_rows": noisy,
            "noise_fraction": noisy / len(rows) if rows else 0.0,
        }

    label_noise = {
        "definition": (
            "Controlled label corruption baked into raw synthetic corpus "
            "(categoria/severidad/componente/etiquetas/escalamiento), selected "
            "25 rows per category (200/2000 = 10.0% of deduplicated corpus). "
            "val_set and sanity_64 are drawn exclusively from clean rows."
        ),
        "raw": noise_stats(raw_rows),
        "deduped": noise_stats(deduped),
        "per_split": {name: noise_stats(rows) for name, rows in splits.items()},
    }

    # ---- File hashes and manifest ----
    split_files = {}
    for name, path in split_paths.items():
        split_files[name] = {
            "path": str(path.relative_to(P["root"])),
            "rows": len(splits[name]),
            "sha256": C.sha256_file(path),
        }
    manifest = {
        "experiment": "EXP-02",
        "schema_version": "exp02.split_manifest.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "seed": seed,
            "near_dup_threshold": threshold,
            "near_dup_lsh_candidate_threshold": lsh_candidate_threshold,
            "minhash_num_perm": num_perm,
            "minhash_shingle_size": shingle_k,
            "split_sizes": {
                "val_set": val_size,
                "d25": d25_size,
                "d50": d50_size,
                "d100": d100_size,
                "train_probe": probe_size,
                "sanity_64": int(ds_cfg["sanity_size"]),
                "canary_set": canary_size,
            },
        },
        "provenance": {
            "source": "synthetic_exp02_v1 (generated locally by src/00_generate_corpus.py, Python stdlib, seed 42)",
            "external_text": "none",
            "license": "CC0-1.0 (public domain dedication)",
            "task": "Spanish structured JSON incident triage (8 categories, 4 severities, 16 components, 16 tags)",
            "canary": "40 fixed prompts (15 reasoning, 15 instruction-following, 10 common-sense/negation) with deterministic scoring rubrics",
            "near_duplicate_method": (
                "200 near duplicates with single-token ticket-id perturbation, "
                "Jaccard >= 0.85 on 5-word shingles; 400 exact duplicates of prompt+output"
            ),
        },
        "raw": {
            "path": str(P["corpus_file"].relative_to(P["root"])),
            "rows": raw_count,
            "sha256": C.sha256_file(P["corpus_file"]),
            "min_rows_required": int(ds_cfg["raw_min_rows"]),
        },
        "canary": {
            "path": str(P["canary_file"].relative_to(P["root"])),
            "rows": len(canary_rows),
            "sha256": C.sha256_file(P["canary_file"]),
            "by_category": dict(sorted(canary_by_cat.items())),
        },
        "dedup": {
            "exact_duplicate_dropped": len(exact_dropped),
            "near_duplicate_dropped": len(near_dropped),
            "total_dropped": len(exact_dropped) + len(near_dropped),
            "deduped_rows": deduped_count,
            "exact_hash": "SHA-256 over NFKC-lowercased whitespace-normalized prompt + newline + output",
            "near_hash": (
                "datasketch MinHashLSH on 5-word shingles (candidate threshold 0.70 for high recall, "
                "num_perm=256, seed=42) followed by exact Jaccard >= 0.85 verification"
            ),
            "near_duplicate_examples": near_dropped[:10],
            "exact_duplicate_examples": exact_dropped[:10],
        },
        "label_noise": label_noise,
        "splits": split_files,
        "assertions": assertions,
        "gate1_prefix_repetition": {
            "threshold": gate1_limit,
            "per_split": gate1_per_split,
        },
        "gate2": {
            "single_turn_exemption": True,
            "rationale": (
                "Task is single-turn structured JSON extraction/classification; "
                "output diversity is enforced via Gate 1 (key-order permutations) "
                "and diverse field combinations."
            ),
        },
        "leakage": {
            "val_d100_id_intersection": len(val_d100_inter),
            "val_d100_prompt_intersection": 0,
            "max_exact_shingle_jaccard": max_j,
            "max_pair": list(max_pair) if max_pair else None,
            "pairs_over_threshold": over_threshold_pairs,
            "threshold": threshold,
        },
    }
    C.write_json(P["manifest"], manifest)
    C.write_json(P["results_dir"] / "data_audit.json", manifest)

    print(
        json.dumps(
            {
                "raw_rows": raw_count,
                "exact_dropped": len(exact_dropped),
                "near_dropped": len(near_dropped),
                "deduped_rows": deduped_count,
                "splits": {k: len(v) for k, v in splits.items()},
                "gate1_d100_top_prefix_share": gate1_per_split["d100"]["top_prefix_share"],
                "gate1_val_top_prefix_share": gate1_per_split["val_set"]["top_prefix_share"],
                "max_val_d100_jaccard": max_j,
                "noise_per_split": {
                    k: v["noise_fraction"] for k, v in label_noise["per_split"].items()
                },
                "assertions_passed": len(assertions),
                "manifest": str(P["manifest"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
