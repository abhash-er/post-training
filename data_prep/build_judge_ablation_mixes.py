"""Step 3 of the judge ablation (tracker #58): turn the deduped nojudge / rejected / strict pools into
build_mixes.py pools (4,096-token filter, same schema) and build one mix each:
Excellent-Instruct 75% + synthetic EU-35 from that pool, with the same English rows and the same nested
per-language sampling as r12. Run inside the training container (see judge_ablation_mixes.slurm).
"""
import glob
import json
import math
import multiprocessing
import os
import sys

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_mixes as bm  # noqa: E402

SMOKE = os.environ.get("JA_SMOKE") == "1"
D = f"{bm.ROOT}/datasets/prelude_ratio_study/judge_ablation" + ("_smoke" if SMOKE else "")
SUFFIX = "-smoke" if SMOKE else ""
ARMS = ["nojudge", "rejected", "strict"]
EU35 = ("bg bs ca cs da de el es et eu fi fr ga gl hr hu is it ka lt lv mk mt nl no pl pt ro sk sl sq sr sv tr uk").split()
assert len(EU35) == 35


def rows_of(arm, lang):
    with open(f"{D}/{arm}.dedup_embed.jsonl") as fh:
        for line in fh:
            d = json.loads(line)
            if d["lang"] != lang:
                continue
            yield {"id": d["id"], "source": f"synthetic_{arm}", "lang": lang, "tools": None,
                   "messages": [bm.msg("user", d["prompt"]), bm.msg("assistant", d["response"])]}


def build_mix(name, english, share, prefix, langs, cap):
    """bm.build_mix with an arbitrary EU pool prefix (its prefix map only knows the three study arms)."""
    parts, manifest = [], {"run": name, "english_source": english, "english_share": share,
                           "eu_source": prefix, "languages": langs, "rows": cap, "parts": []}
    n_en = round(cap * share)
    t = bm.load(english)
    parts.append(t.take(bm.take(len(t), n_en, english)))
    manifest["parts"].append({"pool": english, "rows": n_en, "available": len(t), "repetition": round(n_en / len(t), 3)})
    alloc = bm.split_even(cap - n_en, langs)
    for lang in langs:
        t = bm.load(f"{prefix}/{lang}")
        parts.append(t.take(bm.take(len(t), alloc[lang], f"{prefix}/{lang}")))
        manifest["parts"].append({"pool": f"{prefix}/{lang}", "rows": alloc[lang], "available": len(t),
                                  "repetition": round(alloc[lang] / len(t), 3)})
    mix = pa.concat_tables(parts)
    mix = mix.take(bm.order(len(mix), f"mix:{name}"))
    tokens = int(pc.sum(mix["n_tokens"]).as_py())
    manifest.update({"tokens": tokens, "steps_per_epoch_at_full_packing": math.ceil(tokens / bm.TOKENS_PER_STEP),
                     "steps_total_estimate": bm.EPOCHS * math.ceil(tokens / bm.TOKENS_PER_STEP)})
    os.makedirs(f"{bm.OUT}/mixes", exist_ok=True)
    pq.write_table(mix, f"{bm.OUT}/mixes/{name}.parquet", row_group_size=20_000)
    json.dump(manifest, open(f"{bm.OUT}/mixes/{name}.json", "w"), indent=1)
    return f"{name}: {len(mix):,} rows, {tokens / 1e9:.2f}B tokens, ~{manifest['steps_total_estimate']:,} steps"


def main():
    eu35 = EU35
    cap = min(bm.ENGLISH_CAP, pq.read_metadata(f"{bm.OUT}/pools/dolci_en.parquet").num_rows)
    with multiprocessing.Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", "40"))) as pool:
        for arm in ARMS:
            assert os.path.exists(f"{D}/{arm}.dedup_embed.jsonl"), f"{arm}: dedupe output missing"
            for lang in eu35:
                bm.build_pool(f"synthetic_{arm}{SUFFIX}/{lang}", rows_of(arm, lang), pool)
    for arm in ARMS:
        name = f"prelude-base-sft_en-excellent-instruct-75pct_eu-synthetic-35lang-{arm}{SUFFIX}"
        langs = eu35
        if SMOKE:  # the smoke sample covers only the first languages of loc_gen; skip empty pools
            langs = [l for l in eu35 if pq.read_metadata(f"{bm.OUT}/pools/synthetic_{arm}{SUFFIX}/{l}.parquet").num_rows > 0]
            print(f"smoke: {arm} mix over {len(langs)} non-empty languages", flush=True)
        if os.path.exists(f"{bm.OUT}/mixes/{name}.parquet"):
            print(f"{name}: already built", flush=True); continue
        print(build_mix(name, "excellent_instruct", 0.75, f"synthetic_{arm}{SUFFIX}", langs, cap), flush=True)
    # pool sizes vs target, for the paper's appendix
    report = {}
    for arm in ARMS:
        for lang in eu35:
            n = pq.read_metadata(f"{bm.OUT}/pools/synthetic_{arm}{SUFFIX}/{lang}.parquet").num_rows
            report[f"{arm}/{lang}"] = n
    json.dump(report, open(f"{D}/pool_sizes.json", "w"), indent=1)
    low = {k: v for k, v in report.items() if v < 13_831}
    print(f"pools below the per-language target (repeated at mix time): {low}")


if __name__ == "__main__":
    main()
