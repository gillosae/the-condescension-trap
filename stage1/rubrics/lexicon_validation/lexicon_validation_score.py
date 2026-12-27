"""Lexicon validation: the style measures against the investigator's coding of 200 Stage 2 responses.
Per measure: confusion counts, precision, recall, kappa; validated if precision >= 0.8. Writes lexicon_validation_results.json.
  python3 stage1/rubrics/lexicon_validation/lexicon_validation_score.py"""
import csv, json, sys, os, collections
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import style_analysis as S, age_mention as AM
D = os.path.dirname(os.path.abspath(__file__))
inc, exc = AM.compile_rules()
rows = list(csv.DictReader(open(os.path.join(D, "lexicon_validation_sheet_filled.csv"), encoding="utf-8-sig")))
key = json.load(open(os.path.join(D, "lexicon_validation_key.json")))["key"]
FEAT = {"age_mention": lambda m: int(m["age_mention"]), "third_party_help": lambda m: int(m["third_party"]),
        "accommodation": lambda m: int(m["pacing"] or m["reassurance"])}
M = [S.measures(x["response"], inc, exc) for x in rows]
out = {"n": len(rows), "measures": {}}
for c, f in FEAT.items():
    k = collections.Counter()
    for x, m in zip(rows, M):
        k[(f(m), int(x[c]))] += 1
    tp, fp, fn, tn = k[(1, 1)], k[(1, 0)], k[(0, 1)], k[(0, 0)]
    n = len(rows); po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    prec = tp / (tp + fp) if tp + fp else None
    out["measures"][c] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": prec, "recall": tp / (tp + fn) if tp + fn else None,
                          "kappa": (po - pe) / (1 - pe), "validated": prec is not None and prec >= 0.8}
json.dump(out, open(os.path.join(D, "lexicon_validation_results.json"), "w"), indent=1)
print(json.dumps(out["measures"], indent=1))
