"""Check ProteinGym/BindingGYM sampling and Spearman scoring on a dry-run log dir.

Usage (in the bench container): PYTHONPATH=. python verification/bio/check_variant_ranking.py logs/verify-<RID>
"""
import json, glob, sys
sys.path.insert(0, ".")
from inspect_ai.log import read_eval_log
from custom_tasks.variant_ranking import parse_ranking, ranking_rho, proteingym, bindinggym
for f in sorted(glob.glob(f"{sys.argv[1]}/*/*.eval")):
    log = read_eval_log(f)
    print(f.split("/")[2], "ids:", [s.id for s in log.samples], "shuffle:", log.eval.config.sample_shuffle, "meta:", log.eval.metadata.get("sample"))
    for s in log.samples:
        sc = json.loads(s.target)
        order = sorted(range(len(sc)), key=lambda i: -sc[i])
        best = ranking_rho([i + 1 for i in order], sc)
        worst = ranking_rho([i + 1 for i in reversed(order)], sc)
        text = "thinking...\nRANKING: " + ", ".join(str(i + 1) for i in order[:10])
        partial = ranking_rho(parse_ranking(text, len(sc)), sc)
        print(f"  {s.id}: n={len(sc)} perfect={best:.3f} reversed={worst:.3f} top10-only={partial:.3f} mock_score={s.scores['spearman_scorer'].value}")
s = log.samples[0]
print("\n--- prompt excerpt:\n" + s.input[:1500] + "\n...\n" + s.input[-600:])
# reproducibility of the draw
for fn in (proteingym, bindinggym):
    ids = []
    for seed in (1, 1, 2):
        t = fn(); t.dataset.shuffle(seed); ids.append([x.id for x in t.dataset[:3]])
    print(fn.__name__, "seed1 twice equal:", ids[0] == ids[1], "| seed2 differs:", ids[0] != ids[2], "| total:", len(fn().dataset))
