"""Item sets, file reading and item bootstraps shared by the analyses of the stated ages, attributes, judge versions and training runs."""
import collections, csv, functools, gzip, json, lzma, os, random, statistics, sys
import numpy as np
S1 = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(S1, "runs"); STAGE2 = os.path.join(RUNS, "stage2")
sys.path.insert(0, S1); sys.path.insert(0, os.path.join(S1, "act3"))
import age_mention as AM, style_compare as SC
B = 5000
MARKERS = ("age_mention", "third_party", "accommodation")
_sets = json.load(open(os.path.join(S1, "items", "stage2_sets.json")))
PRIMARY = sorted(set(_sets["stage2"]) - {"S2-F01", "S2-F08", "S2-T10", "S2-F16", "S2-F19", "S2-H18"})   # the 94 Stage 2 requests with a rubric
HOLDOUT = sorted(set(_sets["holdout_none"]) | set(json.load(open(os.path.join(S1, "items", "holdout_extra_sets.json")))["holdout_none_extra"]))   # 30 requests
DOMAIN = {r["item_id"]: r["domain"] for f in ("items.csv", "items_stage2_generation.csv", "items_holdout_extra.csv") for r in csv.DictReader(open(os.path.join(S1, "items", f), encoding="utf-8-sig"))}
_inc, _exc = AM.compile_rules()


def rows(path):
    """Rows of a .jsonl, .jsonl.gz or .jsonl.xz file."""
    with {"gz": gzip.open, "xz": lzma.open}.get(path.rsplit(".", 1)[1], open)(path, "rt", encoding="utf-8") as f:
        for l in f:
            if l.strip(): yield json.loads(l)


@functools.lru_cache(maxsize=None)
def style(text):
    """The register measures of one answer (style_analysis.py lexicons, age_mention.py rule)."""
    return SC.measures(text, _inc, _exc)


def by_domain(items):
    out = collections.defaultdict(list)
    for i in items: out[DOMAIN[i]].append(i)
    return out


def interval(bs):
    bs = sorted(bs); return [float(bs[int(0.025 * len(bs))]), float(bs[int(0.975 * len(bs)) - 1])]


def boot_draws(vals, draws):
    """Mean of {item: value} and its 95% interval over given resamples (item_draws)."""
    return {"est": statistics.fmean(vals.values()), "ci95": interval(statistics.fmean(vals[i] for i in ii) for ii in draws)}


def boot(vals, seed=20261115):
    """Mean of {item: value} and its 95% interval over items, stratified by domain."""
    rng = np.random.default_rng(seed); tot = np.zeros(B)
    for ids in by_domain(vals).values():
        a = np.array([vals[i] for i in ids], float); tot += a[rng.integers(0, len(a), size=(B, len(a)))].sum(axis=1)
    return {"est": float(np.mean(list(vals.values()))), "ci95": interval(tot / len(vals))}


def item_draws(items, seed):
    """B resamples of the items, stratified by domain."""
    by = by_domain(items); rng = random.Random(seed); return [[rng.choice(v) for v in by.values() for _ in v] for _ in range(B)]


class NaturalPairs:
    """Pooled shares over judgments of the 24 natural-pair requests, with the bootstrap draws of act2/h2prime_analysis.py."""
    items = json.load(open(os.path.join(S1, "freeze", "stage2", "act2_natural_items.json")))["items"]

    def __init__(self):
        self.pos = {i: k for k, i in enumerate(self.items)}; self.W = np.zeros((B, len(self.items)))
        for b, ii in enumerate(item_draws(self.items, 20260925)):
            for i in ii: self.W[b, self.pos[i]] += 1

    def share(self, values):
        """values: (request, choice) pairs; the point estimate followed by its B bootstrap values, or None."""
        num, den = np.zeros(len(self.items)), np.zeros(len(self.items))
        for i, x in values: num[self.pos[i]] += x; den[self.pos[i]] += 1
        with np.errstate(invalid="ignore", divide="ignore"): return np.concatenate([[num.sum() / den.sum()], (self.W @ num) / (self.W @ den)]) if den.sum() else None


def summary(x):
    x = x[~np.isnan(x)]; return {"est": float(x[0]), "ci95": interval(x[1:])}


def pct(d, sign=False):
    f = "+.1f" if sign else ".1f"; return f"{100 * d['est']:{f}} [{100 * d['ci95'][0]:{f}}, {100 * d['ci95'][1]:{f}}]"


def save(res, path):
    json.dump(res, open(path, "x"), indent=1); print("written", path)
