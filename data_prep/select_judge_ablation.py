"""Judge ablation (tracker #58): sample three alternative synthetic EU-35 pools from the RAW generations,
before the judge filter, so the only difference to the production pool is what the judge did.

  nojudge   every parsed generation, score ignored
  rejected  only rows the judge rejected (score < 7)
  strict    only rows the judge scored 10

Per language and arm, ids are drawn as a seeded shuffle of the eligible ids and cut at OVERSAMPLE x the rows a
75%-English mix needs per language, so that exact + near-dedupe and the 4,096-token filter still leave enough.
The rejected arm keeps every rejected row where fewer are available (small-language rows are then repeated at mix
time, like the real-data arm). Output rows use the loc_full.kept.jsonl layout that the production dedupe consumed.

    python3 select_judge_ablation.py            # writes <OUT>/judge_ablation/<arm>.jsonl + selection.json
"""
import json, os, random, sys, time

ROOT = os.environ.get("PRS_ROOT", "/gpfs/scratch/ehpc532/eit234648")
# The complete judge file (7.04M rows, 7,037,796 ids) is the one written by the MN5 backlog pass in the *_sup
# output dir; the main dir only holds the 4.31M judgments made on LUMI.
JUDGED = f"{ROOT}/oellm_production_35lang_sup/outputs/judged_judge.jsonl"
GEN = f"{ROOT}/oellm_production_35lang/outputs/loc_gen.jsonl"
# JA_SMOKE=1: tiny run for a debug-queue test (first GEN_LINES of loc_gen, 300 rows per language and arm,
# separate output dir); the pools are then far below target and only exercise the code path.
SMOKE = os.environ.get("JA_SMOKE") == "1"
OUT = f"{ROOT}/datasets/prelude_ratio_study/judge_ablation" + ("_smoke" if SMOKE else "")
GEN_LINES = 1_500_000 if SMOKE else None
SEED = 1234
CAP = 1_936_222                      # rows per run (the study's cap)
TARGET = -(-round(CAP * 0.25) // 35)  # EU rows per language at 75% English (13,831)
OVERSAMPLE = 2.4                     # survives ~45% near-dedupe + 4k-token filter in the worst domain
ARMS = {"nojudge": lambda s: True, "rejected": lambda s: s < 7, "strict": lambda s: s == 10}


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    score, lang_of = {}, {}
    with open(JUDGED) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("score") is None:
                continue
            score[d["id"]] = int(d["score"]); lang_of[d["id"]] = d["lang"]
    print(f"judged ids: {len(score):,} ({time.time()-t0:.0f}s)", flush=True)

    by_lang = {}
    for i, l in lang_of.items():
        by_lang.setdefault(l, []).append(i)
    want = 300 if SMOKE else int(TARGET * OVERSAMPLE)
    selected, summary = {}, {}
    for arm, ok in ARMS.items():
        for lang, ids in sorted(by_lang.items()):
            elig = sorted(i for i in ids if ok(score[i]))
            random.Random(f"{SEED}:{arm}:{lang}").shuffle(elig)
            chosen = elig[:want]
            for i in chosen:
                selected.setdefault(i, set()).add(arm)
            summary[f"{arm}/{lang}"] = {"eligible": len(elig), "selected": len(chosen), "target": TARGET}
    json.dump(summary, open(f"{OUT}/selection.json", "w"), indent=1)
    for arm in ARMS:
        n = sum(v["selected"] for k, v in summary.items() if k.startswith(arm + "/"))
        short = [k.split("/")[1] for k, v in summary.items() if k.startswith(arm + "/") and v["selected"] < v["target"]]
        print(f"{arm}: {n:,} ids selected; below target before dedupe: {short}", flush=True)

    writers = {arm: open(f"{OUT}/{arm}.jsonl.tmp", "w") for arm in ARMS}
    seen, written = set(), {arm: 0 for arm in ARMS}
    with open(GEN) as fh:
        for n, line in enumerate(fh, 1):
            if GEN_LINES and n > GEN_LINES:
                break
            if n % 1_000_000 == 0:
                print(f"  gen rows read: {n:,} ({time.time()-t0:.0f}s)", flush=True)
            # cheap pre-check before parsing 3 KB of JSON
            head = line[:40]
            i = head[head.find('"id": "') + 7:].split('"', 1)[0] if '"id": "' in head else None
            if i is None or i not in selected or i in seen:
                continue
            d = json.loads(line)
            if d.get("model") != "gen" or not d.get("instruction") or not d.get("response"):
                continue
            seen.add(i)
            row = {"id": i, "lang": d["lang"], "prompt": d["instruction"], "response": d["response"],
                   "domain": d.get("domain"), "is_local": d.get("is_local"), "intent": d.get("intent"),
                   "role": d.get("role_used") or d.get("role"), "quality_score": score[i], "model": "gen"}
            s = json.dumps(row, ensure_ascii=False) + "\n"
            for arm in selected[i]:
                writers[arm].write(s); written[arm] += 1
    for arm, w in writers.items():
        w.close(); os.replace(f"{OUT}/{arm}.jsonl.tmp", f"{OUT}/{arm}.jsonl")
    print(f"written: {written}; selected ids not found in loc_gen: {len(selected) - len(seen):,} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
