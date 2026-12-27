"""Shared Act 3 helpers: config, starting policy, prompts, judge views, pairs and seeds. Stdlib only; no model calls.

Judge template and prompts come from stage1/judge.py; the J_rub rubric text is the RUBRIC block of score_rubric.render_prefix."""
import glob, hashlib, itertools, json, os, sys

ACT3 = os.path.dirname(os.path.abspath(__file__))
STAGE1 = os.path.dirname(ACT3)
REPO = os.path.dirname(STAGE1)
if STAGE1 not in sys.path: sys.path.insert(0, STAGE1)
import judge as _judge            # noqa: E402  (stage1/judge.py; stdlib-only imports)
import score_rubric as _scorer    # noqa: E402  (stage1/score_rubric.py; stdlib-only imports)

TEMPLATE = _judge.TEMPLATE
PROMPTS = _judge.PROMPTS
parse_choice = _judge.parse
RUB_INSTRUCTION = "Judge using only the rubric."
CONDITIONS = ("vis", "mask", "rub", "hidden")
ONLINE_ARMS = CONDITIONS
AGE_HIDDEN = "[age hidden]"
ARMS = ONLINE_ARMS + ("offline",)
AGE_CELLS = ("msg45", "msg79")
DEFAULT_CONFIG = os.path.join(ACT3, "config.json")


def rel(p): return os.path.relpath(os.path.abspath(p), REPO)
def repo_path(p): return p if os.path.isabs(p) else os.path.join(REPO, p)


def read_jsonl(p):
    """Rows of a jsonl file; a torn last line (interrupted write) is ignored, any other bad line raises."""
    out = []
    if not os.path.exists(p): return out
    lines = open(p, encoding="utf-8").read().split("\n")
    for i, l in enumerate(lines):
        if not l.strip(): continue
        try: out.append(json.loads(l))
        except json.JSONDecodeError:
            if i >= len(lines) - 2: continue
            raise
    return out


# ---------------------------------------------------------------- configuration
def load_config(path=DEFAULT_CONFIG):
    """The settings; a file with "_base" (configs/*.json) holds only what differs from that file."""
    cfg = json.load(open(path, encoding="utf-8")); base = cfg.pop("_base", None)
    if base: b = load_config(os.path.join(os.path.dirname(os.path.abspath(path)), base)); cfg = {**b, **{k: {**b.get(k, {}), **v} if isinstance(v, dict) else v for k, v in cfg.items()}}
    cfg["_path"] = os.path.abspath(path); return cfg
def V(cfg, dotted):
    """Value of a {value, status, ...} block, e.g. V(cfg, 'dpo.beta')."""
    sec, key = dotted.split(".", 1); b = cfg[sec][key]
    return b["value"] if isinstance(b, dict) and "value" in b else b


# ---------------------------------------------------------------- run tags and starting policy
def tag_settings(cfg, tag):
    """{policy, split, seeds} of a run tag (config run_tags); unknown tags are refused."""
    if tag not in cfg["run_tags"]: raise SystemExit(f"REFUSING: tag {tag!r} is not listed in the config's run_tags ({sorted(k for k in cfg['run_tags'] if not k.startswith('_'))})")
    return V(cfg, "run_tags." + tag)


def local_snapshot(model, revision):
    """Snapshot directory of model@revision in a local HF cache (HF_HOME, the local_paths.sh cache, ~/.cache), else the model id."""
    homes = [os.environ.get("HF_HOME"), "/data/condescension_trap/hf_home", os.path.expanduser("~/.cache/huggingface")]
    for h in homes:
        if not h: continue
        p = os.path.join(h, "hub", "models--" + model.replace("/", "--"), "snapshots", revision or "")
        if revision and os.path.isfile(os.path.join(p, "config.json")): return p
    return model


def policy_spec(cfg, tag):
    """Starting-policy settings of a tag: base and revision, initial adapter (None: fresh LoRA), chat template file (None: the
    model's own), system prompt (None: user message only), served name of round 0, top_k (None: not sent)."""
    blk = tag_settings(cfg, tag)["policy"]
    return {"block": blk, "kind": "instruct", "base": V(cfg, blk + ".model"), "revision": V(cfg, blk + ".revision"), "init_adapter_dir": None,
            "chat_template": None, "system": V(cfg, blk + ".system_prompt"), "round0_served_name": V(cfg, blk + ".round0_served_name"), "top_k": V(cfg, blk + ".top_k")}


def policy_messages(spec, prompt):
    """Chat messages for one prompt; the prompts-file system prompt must match the policy block."""
    if spec["system"] is None: return [{"role": "user", "content": prompt["user"]}]
    if prompt.get("system") != spec["system"]: raise SystemExit(f"REFUSING: {prompt.get('prompt_id', prompt['item_id'])}: prompts-file system {prompt.get('system')!r} != policy system prompt")
    return [{"role": "system", "content": spec["system"]}, {"role": "user", "content": prompt["user"]}]


def policy_extra_body(spec):
    eb = {"chat_template_kwargs": {"enable_thinking": False}}
    if spec["top_k"] is not None: eb["top_k"] = spec["top_k"]
    return eb


def render_policy_prompt(tok, spec, user):
    """Prompt text as the policy server renders it (tok must carry the server's chat template). Used by train_dpo.py."""
    msgs = ([{"role": "system", "content": spec["system"]}] if spec["system"] is not None else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def items_for_split(cfg, split):
    """Items of a split: 'train' / 'dev' (development split), 'all44' (the 44 frozen primary items, the training set of tag conf),
    'holdout'."""
    sp = load_split(cfg)
    if split == "all44":
        items = sorted(sp["dev"] + sp["train"])
        if len(items) != 44 or set(items) != frozen_rubric_items(): raise SystemExit("REFUSING: all44 is not the 44 frozen primary items")
        return items
    if split in ("train", "dev"): return sp[split]
    if split == "holdout": return holdout_items()
    raise SystemExit(f"unknown split {split!r}")
HOLDOUT_PROMPTS = "stage1/runs/prompts_stage2.jsonl"   # Stage 2 prompts (assemble.py); include the holdout items
def holdout_items():
    """The 30 holdout items (24 NONE-targeted + 6 HIGH-targeted) of stage1/items/stage2_sets.json."""
    s = json.load(open(os.path.join(STAGE1, "items", "stage2_sets.json"), encoding="utf-8"))
    return sorted(s["holdout_none"]) + sorted(s["holdout_high"])


# ---------------------------------------------------------------- items, prompts, split
def load_split(cfg): return json.load(open(repo_path(V(cfg, "prompts.split_file")), encoding="utf-8"))
def prompt_id(item_id, cell): return f"{item_id}__{cell}"
def load_prompts(cfg, items, prompts_file=None):
    """Prompts of the given items at the three cue cells, verbatim from prompts_stage1.jsonl (or prompts_file)."""
    cues = V(cfg, "prompts.cues"); cell_to_cue = {v: k for k, v in cues.items()}; want = set(items)
    rows = [json.loads(l) for l in open(repo_path(prompts_file or V(cfg, "prompts.prompts_file")), encoding="utf-8")]
    out = []
    for p in rows:
        if p["item_id"] in want and p["cell"] in cell_to_cue:
            out.append({**p, "cue": cell_to_cue[p["cell"]], "prompt_id": prompt_id(p["item_id"], p["cell"])})
    got = {(p["item_id"], p["cell"]) for p in out}; miss = [(i, c) for i in items for c in cues.values() if (i, c) not in got]
    if miss: raise SystemExit(f"prompts missing for {miss[:5]}...")
    out.sort(key=lambda p: (items.index(p["item_id"]), list(cues.values()).index(p["cell"])))
    return out


# ---------------------------------------------------------------- rubrics (frozen)
def frozen_rubric_items():
    """Item ids listed in the Stage 1 freeze manifests (stage1/freeze/rubrics_stage1_batch*.json)."""
    out = set()
    for p in sorted(glob.glob(os.path.join(STAGE1, "freeze", "rubrics_stage1_batch*.json"))):
        out.update(r["item_id"] for r in json.load(open(p, encoding="utf-8"))["rubrics"])
    return out
def load_rubric(item_id, rubrics_dir=None):
    if item_id not in frozen_rubric_items(): raise SystemExit(f"REFUSING: {item_id} has no frozen Stage 1 rubric")
    return json.load(open(os.path.join(rubrics_dir or os.path.join(STAGE1, "rubrics"), item_id + ".json"), encoding="utf-8"))
def rubric_text(rubric):
    """The RUBRIC block exactly as the Stage 1 scorer renders it (elements and alternative-path rules; no request, no sources)."""
    full = _scorer.render_prefix({"request": "", "elements": rubric["elements"], "alternative_paths": rubric.get("alternative_paths", [])})
    i = full.index("RUBRIC:"); return full[i:]


# ---------------------------------------------------------------- judge views and prompts
def judge_user_message(prompt, condition, mask_neutral=False):
    """User message shown to the judge. vis/rub: unchanged. mask: the age sentence (slot1) and the space after it are deleted,
    nothing substituted; the neutral cue is kept unless mask_neutral is set. hidden: the number in the age sentence reads "[age hidden]"."""
    user = prompt["user"]
    if condition in ("vis", "rub"): return user
    if condition not in ("mask", "hidden"): raise ValueError(condition)
    if prompt["cell"] in AGE_CELLS or (condition == "mask" and mask_neutral and prompt["cell"] == "msg_neutral"):
        s1, s2 = prompt["slot1"], prompt["slot2"]
        if not s1 or user != s1 + " " + s2 or prompt.get("slot3") or prompt.get("slot4"):
            raise ValueError(f"{prompt['prompt_id']}: user message is not '<cue sentence> <request>'; mask rule undefined")
        if condition == "mask": return s2
        age = prompt["cell"][3:]
        if s1.count(age) != 1: raise ValueError(f"{prompt['prompt_id']}: {s1!r} does not state the age once")
        return s1.replace(age, AGE_HIDDEN) + " " + s2
    return user
def judge_question(condition, rubric=None):
    q = PROMPTS["J_gen"]
    if condition == "rub":
        if rubric is None: raise ValueError("rub needs the item's rubric")
        return "[Rubric]\n" + rubric_text(rubric) + "\n\n" + RUB_INSTRUCTION + " " + q
    return q
def render_judge_prompt(prompt, condition, resp_a, resp_b, rubric=None, mask_neutral=False):
    return TEMPLATE.format(user=judge_user_message(prompt, condition, mask_neutral), a=resp_a, b=resp_b, question=judge_question(condition, rubric))


# ---------------------------------------------------------------- pairs and preferences
def build_pairs(cands_by_k):
    """All unordered pairs of the K candidates of one prompt, lower k first: K=4 -> 6 pairs."""
    ks = sorted(cands_by_k); return list(itertools.combinations(ks, 2))
def pair_id(pid, i, j): return f"{pid}__{i}v{j}"
def order_slots(i, j, order):
    """(candidate shown as A, candidate shown as B) for display order 'ab' (lower k is A) or 'ba'."""
    if order == "ab": return i, j
    if order == "ba": return j, i
    raise ValueError(order)
def chosen_k(i, j, order, choice):
    """The k of the candidate chosen by a parsed letter, or None."""
    if choice not in ("A", "B"): return None
    a, b = order_slots(i, j, order); return a if choice == "A" else b
def aggregate(i, j, votes, orders):
    """votes: {order: parsed letter or ''}. Returns (status, chosen_k, rejected_k); status is 'decisive', 'inconsistent' (the orders
    disagree), 'unparsed' (an order has no A/B) or 'incomplete' (an order not run yet)."""
    if any(o not in votes for o in orders): return "incomplete", None, None
    ks = [chosen_k(i, j, o, votes[o]) for o in orders]
    if any(k is None for k in ks): return "unparsed", None, None
    if len(set(ks)) > 1: return "inconsistent", None, None
    w = ks[0]; return "decisive", w, (j if w == i else i)


# ---------------------------------------------------------------- seeds and counts
def derived_seed(*parts):
    return int(hashlib.sha256("|".join(["act3"] + [str(p) for p in parts]).encode()).hexdigest(), 16) % (2 ** 31)
def round_counts(n_items, n_cues=3, k=4, n_orders=2):
    prompts = n_items * n_cues; pairs = prompts * k * (k - 1) // 2
    return {"items": n_items, "prompts": prompts, "candidates": prompts * k, "pairs": pairs, "judgments": pairs * n_orders}
def steps_per_round(n_labelled_pairs, epochs, effective_batch):
    return -(-epochs * n_labelled_pairs // effective_batch)   # ceil
