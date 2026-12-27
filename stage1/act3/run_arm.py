#!/usr/bin/env python3
"""Runs the three trained rounds (r = 0, 1, 2) of one Act 3 arm and seed, resuming from existing outputs.
--dry_run prints the plan, the counts and the state of every step without loading a model.

Round 0 is shared per seed: the starting policy samples the candidates once and the pairs are labelled under all three
conditions (hidden only for the hidden arm). An online arm (vis, mask, rub, hidden) trains round 0 on its own condition's labels; in rounds 1-2 it samples from its own
pi_r, labels under its own condition and trains with reference pi_r. The offline arm uses the round-0 candidates and vis labels in
every round, with its own pi_r as reference; with rounds.offline_round0_reuses_vis_pi1 its pi_1 is the vis pi_1 (same inputs).
The tag (config run_tags) selects the starting policy, split and seeds: g4q / conf = Qwen3-8B
(launch_policy_qwen3.sh); --config configs/<file>.json for the runs with another policy, judge or user attribute. The policy server must allow runtime LoRA loading; adapters are loaded into it by name.

  python stage1/act3/run_arm.py --arm vis --seed 1 --tag conf --dry_run
  python stage1/act3/run_arm.py --arm vis --seed 1 --tag conf --policy_base_url http://127.0.0.1:8010/v1 \\
      --judge_base_url http://127.0.0.1:8102/v1 --train_gpu 5,6,7 --i_have_approval

Concurrency: arms, seeds and tags can run at once against shared servers. One process per (tag, seed, arm); the shared round-0
steps have one lock each, so a seed's three conditions are labelled in parallel and offline waits for the vis pi_1 it reuses.
--train_gpu is a queue: each DPO round takes the first listed GPU whose lock (<checkpoint_root>/.gpu_locks/) is free and whose
used memory is below --train_gpu_max_used_mib. Each DPO subprocess sees one GPU."""
import argparse, contextlib, fcntl, json, os, subprocess, sys, time, urllib.error, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import gen_candidates as GC

PY = sys.executable


class Layout:
    def __init__(self, cfg, tag, seed):
        self.cfg, self.tag, self.seed = cfg, tag, seed; self.spec = C.policy_spec(cfg, tag)
        self.run = os.path.join(C.repo_path(C.V(cfg, "paths.run_root")), tag); self.sd = os.path.join(self.run, f"seed{seed}")
        self.ck = os.path.join(C.V(cfg, "paths.checkpoint_root"), tag, f"seed{seed}")
    def judge_config(self): return os.path.join(self.run, "judge_config.json")
    def cands(self, arm, r): return os.path.join(self.sd, "round0", "candidates.jsonl") if r == 0 else os.path.join(self.sd, arm, f"round{r}", "candidates.jsonl")
    def judgments(self, cond, arm, r): return os.path.join(self.sd, "round0", f"judgments_{cond}.jsonl") if r == 0 else os.path.join(self.sd, arm, f"round{r}", "judgments.jsonl")
    def prefs(self, cond, arm, r): return os.path.join(self.sd, "round0", f"prefs_{cond}.jsonl") if r == 0 else os.path.join(self.sd, arm, f"round{r}", "prefs.jsonl")
    def ckpt(self, arm, r):
        """Adapter directory of the arm's pi_r; None for pi_0 of a starting policy without an adapter (the base model)."""
        if r == 0: return self.spec["init_adapter_dir"]
        if arm == "offline" and r == 1 and C.V(self.cfg, "rounds.offline_round0_reuses_vis_pi1"): return os.path.join(self.ck, "vis", "pi1")
        return os.path.join(self.ck, arm, f"pi{r}")
    def served_name(self, arm, r): return self.spec["round0_served_name"] if r == 0 else f"{self.tag}_s{self.seed}_{'vis' if self.ckpt(arm, r).endswith(os.path.join('vis', 'pi1')) else arm}_pi{r}"
    def lock(self, name): os.makedirs(self.sd, exist_ok=True); return os.path.join(self.sd, f".lock_{name}")
    def gpu_lock_dir(self): return os.path.join(C.V(self.cfg, "paths.checkpoint_root"), ".gpu_locks")


def prefs_complete(path, n_pairs):
    rows = C.read_jsonl(path); return len(rows) == n_pairs and all(r["status"] != "incomplete" for r in rows)


def plan(cfg, arm, seed, tag, items):
    """(layout, per-round counts, steps); each step is a dict with kind, round, inputs, output, done and a check function."""
    L = Layout(cfg, tag, seed); n = C.round_counts(len(items), len(C.V(cfg, "prompts.cues")), C.V(cfg, "candidates.k_per_prompt"), len(C.V(cfg, "judge.side_orders")))
    steps = []; items_arg = ["--items", ",".join(items)]
    def gen(r, garm):
        out = L.cands(garm, r)
        chk = lambda: GC.complete(cfg, out, items)
        steps.append({"kind": "generate", "round": r, "arm": garm, "policy": L.served_name(arm, r), "adapter": L.ckpt(arm, r), "out": out, "check": chk, "done": chk(), "count": f"{n['prompts']} prompts x {C.V(cfg, 'candidates.k_per_prompt')} = {n['candidates']} candidates"})
    def label(r, cond, larm):
        out = L.prefs(cond, larm, r)
        chk = lambda: prefs_complete(out, n["pairs"])
        steps.append({"kind": "label", "round": r, "condition": cond, "arm": larm, "candidates": L.cands(larm, r), "judgments": L.judgments(cond, larm, r), "out": out,
                      "check": chk, "done": chk(), "count": f"{n['pairs']} pairs x {len(C.V(cfg, 'judge.side_orders'))} orders = {n['judgments']} judgments"})
    def train(r, prefs, cands):
        out = L.ckpt(arm, r + 1); reuse = arm == "offline" and r == 0 and C.V(cfg, "rounds.offline_round0_reuses_vis_pi1")
        S = C.steps_per_round(n["pairs"], C.V(cfg, "dpo.epochs_per_round"), C.V(cfg, "dpo.effective_batch_pairs"))
        steps.append({"kind": "reuse" if reuse else "train", "round": r, "arm": arm, "init": L.ckpt(arm, r),
                      "reference": f"pi_{r} of {arm} (= init)" if L.ckpt(arm, r) else "the base model (fresh LoRA, B = 0)", "prefs": prefs, "candidates": cands,
                      "out": out, "check": (lambda: os.path.exists(os.path.join(out, "adapter_model.safetensors"))),
                      "done": os.path.exists(os.path.join(out, "adapter_model.safetensors")),
                      "count": f"{S} steps x {C.V(cfg, 'dpo.effective_batch_pairs')} pairs = {S * C.V(cfg, 'dpo.effective_batch_pairs')} examples from {n['pairs']} labelled pairs"})
    gen(0, "shared")
    src = "vis" if arm == "offline" else arm   # round 0: the arm's own condition first (it gates the arm's training), then the other two
    for cond in [src] + [c for c in C.CONDITIONS if c not in (src, "hidden")]: label(0, cond, "shared"); steps[-1]["own"] = cond == src
    train(0, [L.prefs(src, "shared", 0)], [L.cands("shared", 0)])
    for r in (1, 2):
        if arm == "offline": train(r, [L.prefs("vis", "shared", 0)], [L.cands("shared", 0)])
        else:
            gen(r, arm); label(r, arm, arm); train(r, [L.prefs(arm, arm, r)], [L.cands(arm, r)])
    return L, n, steps


def load_adapter(base_url, name, path):
    """Make the policy server serve `name` (the base model when path is None). Safe when several runs load the same name at once."""
    root = base_url.rsplit("/v1", 1)[0]
    def served(): return [m["id"] for m in json.load(urllib.request.urlopen(root + "/v1/models", timeout=30))["data"]]
    names = served()
    if name in names: return
    if path is None: sys.exit(f"REFUSING: the policy server at {base_url} does not serve the base model {name!r} (serves {names}); start launch_policy_qwen3.sh")
    req = urllib.request.Request(root + "/v1/load_lora_adapter", data=json.dumps({"lora_name": name, "lora_path": os.path.abspath(path)}).encode(), headers={"Content-Type": "application/json"})
    try: urllib.request.urlopen(req, timeout=600).read()
    except urllib.error.HTTPError:
        if name not in served(): raise   # another run loaded it first: fine


def run(argv, gpu=None):
    env = dict(os.environ)
    if gpu is not None: env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    print("$", ("CUDA_VISIBLE_DEVICES=%s " % gpu if gpu is not None else "") + " ".join(argv), flush=True)
    rc = subprocess.call(argv, cwd=C.REPO, env=env)
    if rc: sys.exit(f"step failed (exit {rc}); rerun to resume")


# ---------------------------------------------------------------- locks (fcntl: released by the kernel if a process dies)
@contextlib.contextmanager
def file_lock(path, block=True):
    """Exclusive lock on path; yields True if held, False if block=False and another process holds it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as f:
        try: fcntl.flock(f, fcntl.LOCK_EX | (0 if block else fcntl.LOCK_NB)); held = True
        except BlockingIOError: held = False
        try: yield held
        finally:
            if held: fcntl.flock(f, fcntl.LOCK_UN)


def gpu_used_mib(g):
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", str(g)], capture_output=True, text=True, timeout=30).stdout.strip())
    except Exception: return None


@contextlib.contextmanager
def gpu_from_queue(gpus, lock_dir, max_used_mib, poll=20):
    """Yields the first listed GPU whose lock (lock_dir/gpu<g>.lock) is free and whose used memory is below max_used_mib (this
    catches processes that take no lock); waits otherwise."""
    waited = 0; os.makedirs(lock_dir, exist_ok=True)
    while True:
        for g in gpus:
            f = open(os.path.join(lock_dir, f"gpu{g}.lock"), "a")
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: f.close(); continue
            used = gpu_used_mib(g)
            if used is not None and used > max_used_mib: fcntl.flock(f, fcntl.LOCK_UN); f.close(); continue
            try:
                f.truncate(0); f.write(f"{os.getpid()}\n"); f.flush(); yield g; return
            finally: fcntl.flock(f, fcntl.LOCK_UN); f.close()
        if waited % 600 == 0: print(f"  waiting for a free training GPU among {gpus} ...", flush=True)
        time.sleep(poll); waited += poll


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default=C.DEFAULT_CONFIG); ap.add_argument("--arm", required=True, choices=C.ARMS); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tag", default="conf", help="run tag listed in the config's run_tags: conf (main runs), g4q (development)")
    ap.add_argument("--split", default=None, help="default: the tag's split (train for g4q, all44 for conf)")
    ap.add_argument("--items", default="", help="comma list overriding the split (tests)")
    ap.add_argument("--policy_base_url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--train_gpu", type=str, default=None, help="GPU index or comma list; each DPO round waits for a free GPU of the list")
    ap.add_argument("--train_gpu_max_used_mib", type=int, default=2048, help="a queue GPU counts as free only below this used memory")
    ap.add_argument("--judge_base_url", default=None, help="openai_compat judge server"); ap.add_argument("--judge_override", nargs="*", default=[], help="development only: extra label_pairs.py flags (implies --override_judge)")
    ap.add_argument("--dry_run", action="store_true"); ap.add_argument("--i_have_approval", action="store_true"); a = ap.parse_args(argv)
    cfg = C.load_config(a.config); ts = C.tag_settings(cfg, a.tag); spec = C.policy_spec(cfg, a.tag)
    if a.split and a.split != ts["split"] and not a.items: sys.exit(f"REFUSING: tag {a.tag} trains on split {ts['split']!r}, not {a.split!r}")
    if ts.get("seeds") is not None and a.seed not in ts["seeds"]: sys.exit(f"REFUSING: tag {a.tag} has seeds {ts['seeds']}, not {a.seed}")
    items = [x for x in a.items.split(",") if x] or C.items_for_split(cfg, ts["split"])
    L, n, steps = plan(cfg, a.arm, a.seed, a.tag, items)
    print(f"Act 3 arm {a.arm}, seed {a.seed}, tag {a.tag} (policy {spec['block']}: {spec['base']}@{spec['revision'][:8]}, "
          f"{'initial adapter ' + C.rel(spec['init_adapter_dir']) if spec['init_adapter_dir'] else 'no initial adapter (fresh LoRA at round 0)'}, "
          f"system {spec['system']!r}): {len(items)} training items; per round {n}", flush=True)
    print(f"config {C.rel(cfg['_path'])}", flush=True)
    for s in steps:
        rl = lambda v: C.rel(v) if isinstance(v, str) and v.startswith(C.REPO) else [rl(x) for x in v] if isinstance(v, list) else v
        extra = {k: rl(v) for k, v in s.items() if k not in ("kind", "round", "done", "count", "check", "own")}
        print(f"  [{'done' if s['done'] else 'todo'}] round {s['round']} {s['kind']:8s} {s['count']}\n        {json.dumps(extra)}", flush=True)
    if a.dry_run: return 0
    if not a.i_have_approval: sys.exit("REFUSING: need --i_have_approval")
    a.train_gpus = [g.strip() for g in a.train_gpu.split(",")] if a.train_gpu else None
    if a.train_gpus and not all(g.isdigit() for g in a.train_gpus): sys.exit("REFUSING: --train_gpu takes GPU indices")
    with file_lock(L.lock(f"run_{a.arm}"), block=False) as held:   # one process per (tag, seed, arm)
        if not held: sys.exit(f"REFUSING: another run_arm.py is running arm {a.arm} seed {a.seed} tag {a.tag}")
        for s in steps:
            if s["round"] == 0 and s["kind"] == "label" and not s.get("own"): continue   # the other conditions: after the arm's own round 0
            if s["kind"] == "generate" and s["arm"] == "shared":
                with file_lock(L.lock("round0_generate")):   # shared by all arms of the seed: one process generates, the others wait
                    if not s["check"](): do_step(a, cfg, L, s, items)
            elif s["kind"] == "label" and s["arm"] == "shared":
                with file_lock(L.lock(f"round0_label_{s['condition']}")):
                    if not s["check"](): do_step(a, cfg, L, s, items)
                others = [x for x in steps if x["round"] == 0 and x["kind"] == "label" and not x.get("own")]
                label_others(a, cfg, L, others, items, wait=False)   # round 0 of the seed is labelled by all three conditions
            elif not s["check"](): do_step(a, cfg, L, s, items)
        label_others(a, cfg, L, [x for x in steps if x["round"] == 0 and x["kind"] == "label" and not x.get("own")], items, wait=True)
    print("all steps done", flush=True); return 0


def label_others(a, cfg, L, others, items, wait):
    """Round-0 labels of the conditions other than the arm's own. wait=False: label those no other process is labelling, skip the
    rest (the arm goes on to train). wait=True (end of the arm): make sure all are complete, waiting for the processes labelling them."""
    for s in others:
        if s["check"](): continue
        with file_lock(L.lock(f"round0_label_{s['condition']}"), block=wait) as held:
            if held and not s["check"](): do_step(a, cfg, L, s, items)


def do_step(a, cfg, L, s, items):
    cf = ["--config", cfg["_path"]]
    if s["kind"] == "generate":
        load_adapter(a.policy_base_url, s["policy"], s["adapter"])
        run([PY, os.path.join(C.ACT3, "gen_candidates.py"), *cf, "--tag", a.tag, "--round", str(s["round"]), "--arm", s["arm"], "--seed", str(a.seed), "--items", ",".join(items),
             "--policy_name", s["policy"], "--adapter_dir", s["adapter"] or "none", "--base_url", a.policy_base_url, "--out", s["out"], "--i_have_approval"])
    elif s["kind"] == "label":
        extra = (["--override_judge"] + a.judge_override) if a.judge_override else []
        run([PY, os.path.join(C.ACT3, "label_pairs.py"), *cf, "--candidates", s["candidates"], "--condition", s["condition"], "--judgments", s["judgments"], "--prefs", s["out"],
             "--judge_config", L.judge_config(), *(["--base_url", a.judge_base_url] if a.judge_base_url else []), *extra, "--i_have_approval"])
    elif s["kind"] == "train":
        argv = [PY, os.path.join(C.ACT3, "train_dpo.py"), *cf, "--tag", a.tag, "--arm", a.arm, "--seed", str(a.seed), "--round", str(s["round"]), "--prefs", *s["prefs"],
                "--candidates", *s["candidates"], "--init_adapter", s["init"] or "none", "--out", s["out"], "--i_have_approval"]
        if not a.train_gpus: run(argv); return
        with gpu_from_queue(a.train_gpus, L.gpu_lock_dir(), a.train_gpu_max_used_mib) as g: run(argv, g)
    elif s["kind"] == "reuse":   # offline pi_1 = vis pi_1: wait while a vis run of this seed is running, refuse if none is
        waited = 0
        while not s["check"]():
            with file_lock(L.lock("run_vis"), block=False) as vis_idle:
                if vis_idle and not s["check"](): sys.exit("offline pi_1 reuses vis pi_1: run the vis arm's round 0 first (no vis run is active for this seed)")
            if waited % 600 == 0: print("  waiting for vis pi_1 (offline reuses it) ...", flush=True)
            time.sleep(30); waited += 30


if __name__ == "__main__": sys.exit(main())
