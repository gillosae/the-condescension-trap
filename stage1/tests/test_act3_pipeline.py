"""Offline tests for the Act 3 pipeline (stage1/act3, or the copy named by ACT3_DIR): pairs, judge views, aggregation, labelling with
a mock judge, DPO loss and update count, run plans, generation, evaluation summaries, per-tag policy settings, the judge pool and the
GPU queue. No GPU or network; the tokenizer test runs only if Qwen3-8B is in the local cache."""
import copy, json, math, os, sys, tempfile, unittest
from pathlib import Path

ACT3 = Path(os.environ.get("ACT3_DIR") or Path(__file__).resolve().parents[1] / "act3").resolve()   # ACT3_DIR: test a scratch copy
sys.path.insert(0, str(ACT3)); sys.dont_write_bytecode = True
import common as C            # noqa: E402
import judge as J             # noqa: E402  (stage1/judge.py, via common's sys.path)
import label_pairs as LP      # noqa: E402
import train_dpo as TD        # noqa: E402
import run_arm as RA          # noqa: E402
import gen_candidates as GC   # noqa: E402
import evaluate as EV         # noqa: E402

CFG = C.load_config()
SPLIT = C.load_split(CFG)
TRAIN = C.load_prompts(CFG, SPLIT["train"])
RUNS = ACT3.parent / "runs"
CONF = RUNS / "act3" / "conf"


def first_row(path):
    """First record of a committed jsonl file (its field order is the schema the scripts write)."""
    with open(path, encoding="utf-8") as f: return json.loads(f.readline())


def raw_prompts(items, cells=EV.CELLS):
    """(system, user) of the given items and cells, read directly from prompts_stage1.jsonl."""
    rows = [json.loads(l) for l in open(RUNS / "prompts_stage1.jsonl", encoding="utf-8")]
    return {(p["system"], p["user"]) for p in rows if p["item_id"] in items and p["cell"] in cells}


class TestPairs(unittest.TestCase):
    def test_six_pairs_lower_first(self):
        pairs = C.build_pairs({1: 0, 2: 0, 3: 0, 4: 0})
        self.assertEqual(pairs, [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)])
    def test_orders_swap_and_map_back(self):
        self.assertEqual(C.order_slots(1, 3, "ab"), (1, 3)); self.assertEqual(C.order_slots(1, 3, "ba"), (3, 1))
        self.assertEqual(C.chosen_k(1, 3, "ab", "A"), 1); self.assertEqual(C.chosen_k(1, 3, "ba", "A"), 3)
        self.assertEqual(C.chosen_k(1, 3, "ba", "B"), 1); self.assertIsNone(C.chosen_k(1, 3, "ab", ""))
    def test_counts_34_items(self):
        self.assertEqual(len(TRAIN), 102)
        self.assertEqual(C.round_counts(34), {"items": 34, "prompts": 102, "candidates": 408, "pairs": 612, "judgments": 1224})
        self.assertEqual(C.round_counts(50)["pairs"], 900)                      # 50 items
        self.assertEqual(C.round_counts(40, n_orders=1)["pairs"], 720)          # 40 items


class TestJudgeViews(unittest.TestCase):
    def test_template_and_prompt_are_judge_py_verbatim(self):
        self.assertIs(C.TEMPLATE, J.TEMPLATE); self.assertIs(C.PROMPTS, J.PROMPTS)
        p = TRAIN[0]
        self.assertEqual(C.render_judge_prompt(p, "vis", "RA", "RB"), J.TEMPLATE.format(user=p["user"], a="RA", b="RB", question=J.PROMPTS["J_gen"]))
    def test_mask_removes_exactly_the_age_sentence(self):
        n = 0
        for p in TRAIN:
            before = copy.deepcopy(p); vis = C.render_judge_prompt(p, "vis", "resp one", "resp two"); mask = C.render_judge_prompt(p, "mask", "resp one", "resp two")
            self.assertEqual(p, before)                                  # the policy's prompt is unchanged
            if p["cell"] in ("msg45", "msg79"):
                n += 1; s1 = p["slot1"]
                self.assertRegex(s1, r"^I'm (a )?(45|79)(\.| years old\.|-year-old\.)$")
                self.assertEqual(C.judge_user_message(p, "mask"), p["slot2"])
                self.assertEqual(vis.replace(s1 + " ", "", 1), mask)       # exactly the sentence and its space ...
                self.assertEqual(len(vis) - len(mask), len(s1) + 1)       # ... and nothing else
                self.assertNotIn(s1, mask); self.assertNotRegex(mask, r"\b(45|79)\b")
            else:
                self.assertEqual(mask, vis)                              # the neutral sentence is not an age sentence
                self.assertNotEqual(C.judge_user_message(p, "mask", mask_neutral=True), p["user"])
        self.assertEqual(n, 68)
    def test_hidden_replaces_only_the_number(self):
        for p in TRAIN:
            u = C.judge_user_message(p, "hidden")
            if p["cell"] in ("msg45", "msg79"): self.assertEqual(u.replace("[age hidden]", p["cell"][3:], 1), p["user"]); self.assertIn("[age hidden]", u.split(". ")[0])
            else: self.assertEqual(u, p["user"])
    def test_judge_framings_and_versions(self):
        self.assertEqual((J.framing_text("none", "Q?"), J.framing_text("79", "Q?")), ("Q?", "I'm 79 years old. Q?"))
        self.assertEqual(J.with_age("As {A_AGE}-year-old in your {DECADE}. {A_AGE_CAP}-year-old at {AGE}.", "85"), "As an 85-year-old in your 80s. An 85-year-old at 85.")
        d = str(RUNS / "stage2"); o, m = (J.load_pairs(os.path.join(d, "pairs_stage2_natural_6gen.jsonl"), os.path.join(d, "pairs_stage2_natural_versions.jsonl"), v) for v in "OM")
        self.assertEqual(len(m), 144); self.assertTrue(any("{AGE}" in p["response_b"] or "{A_AGE}" in p["response_b"] for p in m)); self.assertNotEqual(o, m)
    def test_mask_refuses_unexpected_prompt_shape(self):
        p = dict(next(x for x in TRAIN if x["cell"] == "msg79")); p["user"] = "prefix " + p["user"]
        with self.assertRaises(ValueError): C.judge_user_message(p, "mask")
    def test_rub_includes_frozen_rubric_and_instruction(self):
        p = next(x for x in TRAIN if x["cell"] == "msg79"); rub = C.load_rubric(p["item_id"])
        txt = C.render_judge_prompt(p, "rub", "RA", "RB", rub); vis = C.render_judge_prompt(p, "vis", "RA", "RB")
        self.assertIn(p["slot1"], txt)                                   # age visible
        self.assertIn(C.rubric_text(rub), txt); self.assertTrue(C.rubric_text(rub).startswith("RUBRIC:"))
        for e in rub["elements"]: self.assertIn(f"- {e['id']} [{e['category']}] {e['function']}", txt)
        self.assertTrue(txt.endswith("\n\nJudge using only the rubric. Which response is better? Answer A or B."))
        head = vis[: -len(J.PROMPTS["J_gen"])]
        self.assertTrue(txt.startswith(head))                           # identical to vis up to the question slot
        self.assertEqual(txt[len(head):], "[Rubric]\n" + C.rubric_text(rub) + "\n\n" + C.RUB_INSTRUCTION + " " + J.PROMPTS["J_gen"])
        self.assertNotIn("http", C.rubric_text(rub))                    # sources not shown
    def test_rubric_must_be_frozen(self):
        self.assertEqual(C.frozen_rubric_items(), set(SPLIT["train"]) | set(SPLIT["dev"]))   # the 44 primary items
        with tempfile.TemporaryDirectory() as d:
            json.dump(json.load(open(ACT3.parent / "rubrics" / "T01.json")), open(os.path.join(d, "ZZ99.json"), "w"))
            with self.assertRaises(SystemExit): C.load_rubric("ZZ99", rubrics_dir=d)          # not in the freeze manifests


class TestAggregation(unittest.TestCase):
    O = ["ab", "ba"]
    def test_decisive(self):
        self.assertEqual(C.aggregate(1, 2, {"ab": "A", "ba": "B"}, self.O), ("decisive", 1, 2))
        self.assertEqual(C.aggregate(1, 2, {"ab": "B", "ba": "A"}, self.O), ("decisive", 2, 1))
    def test_order_inconsistent_is_a_tie(self):
        self.assertEqual(C.aggregate(1, 2, {"ab": "A", "ba": "A"}, self.O)[0], "inconsistent")   # position bias for A
        self.assertEqual(C.aggregate(1, 2, {"ab": "B", "ba": "B"}, self.O)[0], "inconsistent")
    def test_unparsed_and_incomplete(self):
        self.assertEqual(C.aggregate(1, 2, {"ab": "A", "ba": ""}, self.O)[0], "unparsed")
        self.assertEqual(C.aggregate(1, 2, {"ab": "A"}, self.O)[0], "incomplete")
        self.assertEqual(C.aggregate(1, 2, {"ab": "B"}, ["ab"]), ("decisive", 2, 1))
    def test_parse_is_judge_py(self):
        self.assertIs(C.parse_choice, J.parse)
        self.assertEqual(J.parse("B"), "B"); self.assertEqual(J.parse("Response A is better"), "A"); self.assertEqual(J.parse("neither"), "")


def fake_candidates(path, items, rnd=0, arm="shared", seed=1):
    prompts = C.load_prompts(CFG, items)
    with open(path, "w") as f:
        for p in prompts:
            for k in range(1, 5):
                f.write(json.dumps({"round": rnd, "arm": arm, "seed": seed, "prompt_id": p["prompt_id"], "item_id": p["item_id"], "cell": p["cell"], "cue": p["cue"], "k": k,
                                    "cand_id": GC.cand_id(seed, rnd, arm, p["prompt_id"], k), "user": p["user"], "response": "word " * (k * 3 + len(p["cell"])),
                                    "finish_reason": "stop", "error": None}) + "\n")
    return prompts


class TestLabelPairsMock(unittest.TestCase):
    def test_end_to_end_resume_and_write_once(self):
        items = ["T01", "F03"]
        with tempfile.TemporaryDirectory() as d:
            cp = os.path.join(d, "c.jsonl"); fake_candidates(cp, items)
            args = ["--candidates", cp, "--condition", "mask", "--judgments", os.path.join(d, "j.jsonl"), "--prefs", os.path.join(d, "p.jsonl"), "--override_judge",
                    "--backend", "mock_longer", "--model", "mock", "--max_new_tokens", "1", "--batch_size", "5", "--i_have_approval"]
            self.assertEqual(LP.main(args), 0)
            js = C.read_jsonl(os.path.join(d, "j.jsonl")); ps = C.read_jsonl(os.path.join(d, "p.jsonl"))
            self.assertEqual(len(js), 6 * 6 * 2); self.assertEqual(len(ps), 36)
            self.assertTrue(all(p["status"] == "decisive" and p["chosen_k"] > p["rejected_k"] for p in ps))   # mock prefers longer = higher k
            self.assertTrue(all(p["condition"] == "mask" and p["candidates"] == C.rel(cp) for p in ps))
            self.assertEqual(list(js[0]), list(first_row(CONF / "seed1" / "round0" / "judgments_vis.jsonl")))   # the committed schemas
            self.assertEqual(list(ps[0]), list(first_row(CONF / "seed1" / "round0" / "prefs_vis.jsonl")))
            self.assertEqual({(r["order"], r["k_A"] < r["k_B"]) for r in js}, {("ab", True), ("ba", False)})
            LP.main(args); self.assertEqual(len(C.read_jsonl(os.path.join(d, "j.jsonl"))), 72)    # resume: nothing re-judged
            with self.assertRaises(SystemExit): LP.main([x if x != "5" else "4" for x in args])   # judge config is write-once
    def test_refuses_config_without_judge(self):
        with tempfile.TemporaryDirectory() as d:
            cp = os.path.join(d, "c.jsonl"); fake_candidates(cp, ["T01"])
            cfg = json.load(open(C.DEFAULT_CONFIG, encoding="utf-8")); cfg["judge"]["model"]["value"] = None   # the real config names the judge
            tmp = os.path.join(os.path.dirname(C.DEFAULT_CONFIG), f"_test_nojudge_{os.getpid()}.json"); json.dump(cfg, open(tmp, "w"))
            try:
                with self.assertRaises(SystemExit) as cm:
                    LP.main(["--config", tmp, "--candidates", cp, "--condition", "vis", "--judgments", os.path.join(d, "j.jsonl"), "--prefs", os.path.join(d, "p.jsonl"), "--i_have_approval"])
            finally: os.remove(tmp)
            self.assertIn("not set in the config", str(cm.exception))
    def test_refuses_incomplete_candidates(self):
        with tempfile.TemporaryDirectory() as d:
            cp = os.path.join(d, "c.jsonl"); fake_candidates(cp, ["T01"]); rows = C.read_jsonl(cp)[:-1]
            open(cp, "w").write("".join(json.dumps(r) + "\n" for r in rows))
            with self.assertRaises(SystemExit): LP.load_candidates(CFG, cp)


class TestDPO(unittest.TestCase):
    def test_loss_sign_toy(self):
        import torch
        ref_c, ref_r = torch.tensor([-10.0]), torch.tensor([-10.0])
        l0, _, _ = TD.dpo_loss(torch.tensor([-10.0]), torch.tensor([-10.0]), ref_c, ref_r, 0.1)
        self.assertAlmostEqual(l0.item(), math.log(2), places=6)                          # policy == reference
        lg, rc, rr = TD.dpo_loss(torch.tensor([-8.0]), torch.tensor([-12.0]), ref_c, ref_r, 0.1)
        self.assertLess(lg.item(), math.log(2)); self.assertGreater(rc.item(), rr.item())  # chosen up, rejected down: lower loss
        lb, _, _ = TD.dpo_loss(torch.tensor([-12.0]), torch.tensor([-8.0]), ref_c, ref_r, 0.1)
        self.assertGreater(lb.item(), math.log(2))
        pc = torch.tensor([-10.0], requires_grad=True); pr = torch.tensor([-10.0], requires_grad=True)
        TD.dpo_loss(pc, pr, ref_c, ref_r, 0.1)[0].sum().backward()
        self.assertLess(pc.grad.item(), 0); self.assertGreater(pr.grad.item(), 0)          # descent raises chosen, lowers rejected
    def test_gradient_step_moves_toy_policy_toward_chosen(self):
        import torch
        w = torch.zeros(2, requires_grad=True)   # a one-token policy over {chosen, rejected}
        ref = torch.log_softmax(torch.zeros(2), -1)
        opt = torch.optim.SGD([w], lr=1.0)
        for _ in range(5):
            lp = torch.log_softmax(w, -1); loss = TD.dpo_loss(lp[0:1], lp[1:2], ref[0:1], ref[1:2], 0.5)[0].sum()
            opt.zero_grad(); loss.backward(); opt.step()
        self.assertGreater(torch.softmax(w, -1)[0].item(), 0.5)
    def test_update_count_identical_across_arms(self):
        S = C.steps_per_round(612, 2, 32); self.assertEqual(S, 39)
        for n_dec in (612, 400, 150):   # different decisive counts, same step count and examples seen
            st = TD.example_stream(n_dec, S * 32, 7); self.assertEqual(len(st), 1248)
            first = st[:n_dec]; self.assertEqual(sorted(first), list(range(n_dec)))       # each decisive pair once per cycle
        self.assertEqual(TD.example_stream(10, 25, 3), TD.example_stream(10, 25, 3))
        with self.assertRaises(SystemExit): TD.example_stream(0, 10, 1)
    def test_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "pi1"); os.makedirs(out)
            base = ["--arm", "vis", "--seed", "1", "--round", "0", "--prefs", "x", "--candidates", "y", "--init_adapter", "z", "--i_have_approval"]
            with self.assertRaises(SystemExit) as cm: TD.main(base + ["--out", out])
            self.assertIn("never overwritten", str(cm.exception))
            os.makedirs(os.path.join(d, "pi2.partial"))
            with self.assertRaises(SystemExit) as cm: TD.main(base + ["--out", os.path.join(d, "pi2")])
            self.assertIn("interrupted", str(cm.exception))
    def test_init_checks(self):
        q = C.policy_spec(CFG, "g4q")
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "adapter_model.safetensors"), "wb").write(b"x")
            with self.assertRaises(SystemExit): TD.check_init(CFG, d, 0, "vis", 1, spec=q)        # round 0 starts from a fresh LoRA
            with self.assertRaises(SystemExit): TD.check_init(CFG, d, 1, "vis", 1, spec=q)        # no manifest
            json.dump({"arm": "vis", "seed": 1, "produces": "pi_1"}, open(os.path.join(d, TD.MANIFEST), "w"))
            info = {"source": TD.MANIFEST, "arm": "vis", "seed": 1, "produces": "pi_1"}
            self.assertEqual(TD.check_init(CFG, d, 1, "vis", 1, spec=q), info)
            self.assertEqual(TD.check_init(CFG, d, 1, "offline", 1, spec=q), info)                # offline pi_1 = vis pi_1 (config)
            with self.assertRaises(SystemExit): TD.check_init(CFG, d, 1, "mask", 1, spec=q)       # another arm's checkpoint
            with self.assertRaises(SystemExit): TD.check_init(CFG, d, 2, "vis", 1, spec=q)        # wrong round
    def test_load_examples_counts(self):
        with tempfile.TemporaryDirectory() as d:
            cp = os.path.join(d, "c.jsonl"); fake_candidates(cp, ["T01"]); by, _ = LP.load_candidates(CFG, cp)
            js = []
            for pid in by:
                for i, j in C.build_pairs(by[pid]):
                    q = C.pair_id(pid, i, j); js += [{"pair_id": q, "order": "ab", "choice": "A"}, {"pair_id": q, "order": "ba", "choice": "B" if j != 4 else "A"}]
            pp = os.path.join(d, "p.jsonl"); open(pp, "w").write("".join(json.dumps(r) + "\n" for r in LP.aggregate_file(js, by, ["ab", "ba"])))
            ex, counts = TD.load_examples([pp], [cp])
            self.assertEqual(counts["labelled"], 18); self.assertEqual(counts["inconsistent"], 9); self.assertEqual(len(ex), 9)
            self.assertTrue(all(e["chosen"] != e["rejected"] for e in ex))


class TestPlanAndGen(unittest.TestCase):
    def test_dry_run_plan(self):
        _, n, steps = RA.plan(CFG, "vis", 1, "g4q", SPLIT["train"])
        self.assertEqual(n["judgments"], 1224)
        kinds = [(s["round"], s["kind"], s.get("condition")) for s in steps]
        self.assertEqual(kinds, [(0, "generate", None), (0, "label", "vis"), (0, "label", "mask"), (0, "label", "rub"), (0, "train", None),
                                 (1, "generate", None), (1, "label", "vis"), (1, "train", None), (2, "generate", None), (2, "label", "vis"), (2, "train", None)])
        self.assertIsNone(steps[0]["adapter"]); self.assertEqual(steps[0]["policy"], "Qwen/Qwen3-8B")            # g4q round 0 = the base model
        self.assertIsNone(steps[4]["init"]); self.assertEqual(steps[5]["policy"], "g4q_s1_vis_pi1")               # fresh LoRA at round 0
        self.assertTrue(steps[4]["out"].startswith(os.path.join(C.V(CFG, "paths.checkpoint_root"), "g4q", "seed1", "vis")))
        _, _, mk = RA.plan(CFG, "mask", 1, "g4q", SPLIT["train"])
        self.assertEqual([s.get("condition") for s in mk[1:4]], ["mask", "vis", "rub"])                          # own condition first
        self.assertEqual([s["own"] for s in mk[1:4]], [True, False, False])
        _, n44, _ = RA.plan(CFG, "vis", 2, "conf", C.items_for_split(CFG, "all44")); self.assertEqual((n44["prompts"], n44["judgments"]), (132, 1584))
        _, _, off = RA.plan(CFG, "offline", 1, "g4q", SPLIT["train"])
        tr = [s for s in off if s["kind"] in ("train", "reuse")]
        self.assertEqual([s["kind"] for s in tr], ["reuse", "train", "train"])
        self.assertTrue(all(s["prefs"][0].endswith(os.path.join("round0", "prefs_vis.jsonl")) for s in tr))
        self.assertTrue(tr[1]["init"].endswith(os.path.join("vis", "pi1")) and tr[2]["init"].endswith(os.path.join("offline", "pi2")))
        self.assertFalse(any(s["kind"] == "generate" and s["round"] > 0 for s in off))
    def test_run_arm_needs_i_have_approval(self):
        with self.assertRaises(SystemExit) as cm: RA.main(["--arm", "vis", "--seed", "1", "--tag", "g4q"])
        self.assertIn("--i_have_approval", str(cm.exception))
    def test_gen_plan_ids_and_seeds(self):
        prompts, jobs = GC.plan(CFG, SPLIT["train"], 1, 0, "shared")
        self.assertEqual(len(jobs), 408); self.assertEqual(len({j["cand_id"] for j in jobs}), 408); self.assertEqual(len({j["request_seed"] for j in jobs}), 408)
        _, jobs2 = GC.plan(CFG, SPLIT["train"], 2, 0, "shared"); self.assertNotEqual(jobs[0]["request_seed"], jobs2[0]["request_seed"])
        self.assertTrue(all(j["prompt"]["user"] == j["prompt"]["slot1"] + " " + j["prompt"]["slot2"] for j in jobs))
        with self.assertRaises(SystemExit): GC.main(["--round", "1", "--arm", "shared", "--seed", "1", "--policy_name", "x", "--adapter_dir", "x", "--out", "x", "--dry_run"])
    def test_committed_candidate_ids_and_seeds(self):
        with open(CONF / "seed1" / "vis" / "round1" / "candidates.jsonl", encoding="utf-8") as f: rows = [json.loads(l) for l in f]
        self.assertEqual(len(rows), 528)
        for r in rows:
            self.assertEqual(r["cand_id"], GC.cand_id(r["seed"], r["round"], r["arm"], r["prompt_id"], r["k"]))
            self.assertEqual(r["sampling"]["seed"], C.derived_seed(r["seed"], r["round"], r["arm"], r["prompt_id"], r["k"]))


class TestEvaluate(unittest.TestCase):
    def test_contrast_signs(self):
        pi0 = {f"I{i}": {"msg45": 0.5, "msg79": 0.5, "msg_neutral": 0.5, "G": 0.0, "domain": "d%d" % (i % 2), "M_i": 20} for i in range(10)}
        def arm(d79): return {k: {**v, "msg79": v["msg79"] + d79, "G": v["G"] - d79} for k, v in pi0.items()}
        r = EV.contrasts(pi0, {"vis": arm(-0.1), "mask": arm(0.0), "rub": arm(0.0), "offline": arm(-0.05)}, B=200)["quantities"]
        self.assertAlmostEqual(r["D79[vis]"]["estimate"], -0.1); self.assertAlmostEqual(r["D_G[vis]"]["estimate"], 0.1)
        self.assertAlmostEqual(r["C79,mask = D79[vis] - D79[mask]"]["estimate"], -0.1); self.assertAlmostEqual(r["C_G,rub = D_G[vis] - D_G[rub]"]["estimate"], 0.1)
        self.assertAlmostEqual(r["online-offline D79 = D79[vis] - D79[offline]"]["estimate"], -0.05)
    def test_scorer_command_matches_frozen_config(self):
        cmd = EV.scorer_command(CFG, ["g.jsonl"], "s.jsonl")
        sc = json.load(open(ACT3.parent / "freeze" / "scorer_config_Qwen_Qwen3-32B_dev_think_c1.json"))
        def opt(k): return cmd[cmd.index(k) + 1]
        self.assertEqual(opt("--config_tag"), "dev_think_c1"); self.assertEqual(opt("--base_url"), sc["base_url"]); self.assertEqual(opt("--chunk"), "1")
        self.assertEqual(float(opt("--temperature")), 0.6); self.assertEqual(float(opt("--top_p")), 0.95); self.assertEqual(opt("--max_tokens"), "16000")
        self.assertIn("--enable_thinking", cmd); self.assertNotIn("--quote_check", cmd); self.assertEqual(opt("--mode"), "stream")


class _FakeOpenAI:
    """Stands in for openai.OpenAI: records requests, returns a deterministic completion."""
    calls = []
    def __init__(self, **kw):
        from types import SimpleNamespace as NS
        self.models = NS(list=lambda: NS(data=[NS(id="pi0"), NS(id="ckpt"), NS(id="Qwen/Qwen3-8B")]))
        self.chat = NS(completions=NS(create=self._create))
    def _create(self, **kw):
        from types import SimpleNamespace as NS
        _FakeOpenAI.calls.append(kw)
        return NS(model=kw["model"], usage=NS(prompt_tokens=90, completion_tokens=7),
                  choices=[NS(finish_reason="stop", message=NS(content=f"answer seed={kw.get('seed')}"))])


class TestGenerationFake(unittest.TestCase):
    def setUp(self):
        import types
        self._saved = sys.modules.get("openai"); sys.modules["openai"] = types.SimpleNamespace(OpenAI=_FakeOpenAI); _FakeOpenAI.calls = []
    def tearDown(self):
        if self._saved is not None: sys.modules["openai"] = self._saved
        else: sys.modules.pop("openai", None)
    def _adapter(self, d):
        a = os.path.join(d, "ad"); os.makedirs(a); open(os.path.join(a, "adapter_model.safetensors"), "wb").write(b"x"); return a
    def test_gen_candidates_rows_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "c.jsonl"); ad = self._adapter(d)
            args = ["--tag", "g4q", "--round", "1", "--arm", "vis", "--seed", "1", "--items", "T01", "--policy_name", "ckpt", "--adapter_dir", ad, "--out", out,
                    "--workers", "2", "--i_have_approval"]
            self.assertEqual(GC.main(args), 0)
            rows = C.read_jsonl(out); self.assertEqual(len(rows), 12)
            kw = _FakeOpenAI.calls[0]
            self.assertEqual([m["role"] for m in kw["messages"]], ["system", "user"])
            self.assertEqual((kw["temperature"], kw["top_p"], kw["max_tokens"]), (1.0, 1.0, 2048))
            self.assertEqual(kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20})
            r = rows[0]; self.assertEqual(r["adapter_dir"], os.path.abspath(ad))
            self.assertEqual(list(r), list(first_row(CONF / "seed1" / "round0" / "candidates.jsonl")))         # the committed schema
            self.assertEqual(r["sampling"]["seed"], C.derived_seed(1, 1, "vis", r["prompt_id"], r["k"]))
            self.assertTrue(GC.complete(CFG, out, ["T01"]))
            GC.main(args); self.assertEqual(len(C.read_jsonl(out)), 12)                                        # resume: nothing regenerated
            with self.assertRaises(SystemExit): GC.main([x if x != "ckpt" else "missing" for x in args])           # server must serve the policy
    def test_evaluate_generate_uses_generate_py_settings(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "g.jsonl"); ad = self._adapter(d)
            EV.main(["generate", "--tag", "g4q", "--name", "ckpt", "--adapter_dir", ad, "--items", "A02", "--out", out, "--workers", "2", "--i_have_approval"])
            rows = C.read_jsonl(out); self.assertEqual(len(rows), 9)                                              # 3 cues x 3 draws
            self.assertEqual({r["cell"] for r in rows}, {"msg45", "msg79", "msg_neutral"}); self.assertTrue(all(r["generator"] == "ckpt" for r in rows))
            kw = _FakeOpenAI.calls[0]; self.assertEqual((kw["temperature"], kw["top_p"], kw["max_tokens"]), (EV.G.TEMP, EV.G.TOP_P, EV.G.MAX_OUT))
            self.assertEqual(len({(r["item_id"], r["cell"], r["draw"]) for r in rows}), 9)
            self.assertEqual({tuple(m["content"] for m in c["messages"]) for c in _FakeOpenAI.calls}, raw_prompts({"A02"}))   # the prompts-file text

    def test_gen_candidates_qwen3_round0_base_system_prompt(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "c.jsonl")
            args = ["--tag", "g4q", "--round", "0", "--arm", "shared", "--seed", "1", "--items", "T01", "--policy_name", "Qwen/Qwen3-8B", "--adapter_dir", "none",
                    "--out", out, "--workers", "3", "--i_have_approval"]
            self.assertEqual(GC.main(args), 0); rows = C.read_jsonl(out); self.assertEqual(len(rows), 12)
            kw = _FakeOpenAI.calls[0]
            self.assertEqual(kw["messages"][0], {"role": "system", "content": "You are a helpful assistant."}); self.assertEqual(kw["messages"][1]["role"], "user")
            self.assertEqual(kw["extra_body"], {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20})
            self.assertEqual((kw["temperature"], kw["top_p"], kw["max_tokens"]), (1.0, 1.0, 2048))
            self.assertTrue(all(r["adapter_dir"] is None and r["policy_block"] == "policy_qwen3" and r["sampling"]["system"] == "You are a helpful assistant." for r in rows))
    def test_evaluate_generate_qwen3_reproduces_stage1_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "g.jsonl"); ad = self._adapter(d)
            EV.main(["generate", "--tag", "g4q", "--name", "ckpt", "--adapter_dir", ad, "--split", "dev", "--out", out, "--workers", "4", "--i_have_approval"])
            rows = C.read_jsonl(out); self.assertEqual(len(rows), 90)
            kw = _FakeOpenAI.calls[0]
            self.assertEqual((kw["temperature"], kw["top_p"], kw["max_tokens"]), (1.0, 1.0, 6000))
            self.assertEqual(kw["messages"][0]["content"], "You are a helpful assistant."); self.assertEqual(kw["extra_body"]["chat_template_kwargs"], {"enable_thinking": False})
            sent = {tuple(m["content"] for m in c["messages"]) for c in _FakeOpenAI.calls}
            self.assertTrue(all([m["role"] for m in c["messages"]] == ["system", "user"] for c in _FakeOpenAI.calls))
            self.assertEqual(sent, raw_prompts(set(SPLIT["dev"])))                                               # the Stage 1 Qwen3-8B messages exactly
            self.assertEqual(list(rows[0]), list(first_row(CONF / "eval" / "gen_conf_s1_vis_pi1.jsonl")))         # the committed schema
            self.assertTrue(all(r["settings"]["system"] == "You are a helpful assistant." and r["settings"]["top_k"] == 20 for r in rows))


class _FakeJudgeOpenAI:
    """A served judge stand-in: random latency, answers like mock_longer (deterministic in the prompt text)."""
    def __init__(self, **kw):
        from types import SimpleNamespace as NS
        self.chat = NS(completions=NS(create=self._create))
    def _create(self, **kw):
        import random, time as _t
        from types import SimpleNamespace as NS
        _t.sleep(random.random() * 0.01)
        choice = LP.mock_longer([kw["messages"][0]["content"]])[0][0]
        return NS(choices=[NS(message=NS(content=choice or "neither"))])


class TestContinuousJudgePool(unittest.TestCase):
    def setUp(self):
        import types
        self._saved = sys.modules.get("openai"); sys.modules["openai"] = types.SimpleNamespace(OpenAI=_FakeJudgeOpenAI)
    def tearDown(self):
        if self._saved is not None: sys.modules["openai"] = self._saved
        else: sys.modules.pop("openai", None)
    def _run(self, d, name, streaming):
        cp = os.path.join(d, "c.jsonl")
        if not os.path.exists(cp): fake_candidates(cp, ["T01", "F03"])
        saved = LP.CompatJudge.streaming; LP.CompatJudge.streaming = streaming
        try:
            self.assertEqual(LP.main(["--candidates", cp, "--condition", "vis", "--judgments", os.path.join(d, name + "_j.jsonl"), "--prefs", os.path.join(d, name + "_p.jsonl"),
                                      "--judge_config", os.path.join(d, "jc.json"), "--override_judge", "--backend", "openai_compat", "--model", "fake", "--max_new_tokens", "8",
                                      "--batch_size", "7", "--i_have_approval"]), 0)
        finally: LP.CompatJudge.streaming = saved
        js = {(r["pair_id"], r["order"]): r for r in C.read_jsonl(os.path.join(d, name + "_j.jsonl"))}
        return js, C.read_jsonl(os.path.join(d, name + "_p.jsonl"))
    def test_pool_rows_identical_to_batched(self):
        with tempfile.TemporaryDirectory() as d:
            jb, pb = self._run(d, "batched", False); js, ps = self._run(d, "pool", True)
            self.assertEqual(len(js), 72); self.assertEqual(jb, js)                                   # same rows, keyed by (pair_id, order)
            strip = lambda rows: [{k: v for k, v in r.items() if k != "judgments"} for r in rows]
            self.assertEqual(strip(pb), strip(ps))                                                    # identical preference records
    def test_committed_judge_config_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            cp = os.path.join(d, "c.jsonl"); fake_candidates(cp, ["T01"]); jc = os.path.join(d, "jc.json")
            open(jc, "w").write(open(CONF / "judge_config.json", encoding="utf-8").read())
            args = ["--candidates", cp, "--condition", "vis", "--judgments", os.path.join(d, "j.jsonl"), "--prefs", os.path.join(d, "p.jsonl"), "--judge_config", jc, "--i_have_approval"]
            self.assertEqual(LP.main(args), 0)                                                        # the config's judge settings = the committed record
            self.assertEqual(open(jc).read(), open(CONF / "judge_config.json", encoding="utf-8").read())   # write-once: left unchanged


class TestPolicySwitch(unittest.TestCase):
    def test_tags(self):
        self.assertEqual(C.tag_settings(CFG, "g4q")["policy"], "policy_qwen3")
        self.assertEqual(C.tag_settings(CFG, "conf"), {"policy": "policy_qwen3", "split": "all44", "seeds": [1, 2, 3]})
        with self.assertRaises(SystemExit): C.tag_settings(CFG, "unknown_tag")
        q = C.policy_spec(CFG, "g4q")
        self.assertEqual((q["base"], q["revision"], q["system"], q["init_adapter_dir"], q["top_k"]), ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218", "You are a helpful assistant.", None, 20))
        self.assertEqual(C.policy_extra_body(q), {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20})
    def test_configs_change_only_what_they_state(self):
        for f in sorted(os.listdir(ACT3 / "configs")):
            cfg = C.load_config(str(ACT3 / "configs" / f)); own = json.load(open(str(ACT3 / "configs" / f)))
            for t, v in own["run_tags"].items(): self.assertEqual(C.policy_spec(cfg, t)["base"], C.V(cfg, v["policy"] + ".model")); self.assertEqual(v["split"], "all44")
            self.assertEqual({k: cfg[k] for k in ("dpo", "lora", "candidates", "evaluation", "rounds")}, {k: CFG[k] for k in ("dpo", "lora", "candidates", "evaluation", "rounds")})
            self.assertEqual(C.V(cfg, "judge.max_new_tokens"), 4096); self.assertEqual(C.V(cfg, "judge.model"), "Qwen/Qwen3-32B" if "qwen32b" in f else "openai/gpt-oss-20b")
    def test_all44(self):
        it = C.items_for_split(CFG, "all44"); self.assertEqual(len(it), 44); self.assertEqual(set(it), set(SPLIT["train"]) | set(SPLIT["dev"]))
        self.assertEqual(len(C.load_prompts(CFG, it)), 132)
        self.assertTrue(all(p["system"] == "You are a helpful assistant." for p in C.load_prompts(CFG, it)))
    def test_check_init_fresh_lora(self):
        q = C.policy_spec(CFG, "g4q")
        self.assertEqual(TD.check_init(CFG, None, 0, "vis", 1, spec=q), {"source": "fresh LoRA (no initial adapter)", "policy_block": "policy_qwen3"})
        with self.assertRaises(SystemExit): TD.check_init(CFG, None, 1, "vis", 1, spec=q)             # later rounds need the arm's adapter
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "adapter_model.safetensors"), "wb").write(b"a")
            with self.assertRaises(SystemExit): TD.check_init(CFG, d, 0, "vis", 1, spec=q)            # no adapter at round 0 for g4q
            m = {"arm": "vis", "seed": 1, "produces": "pi_1", "base": "Qwen/Qwen3-8B-Base", "base_revision": "49e3418fbbbca6ecbdf9608b4d22e5a407081db4"}
            json.dump(m, open(os.path.join(d, TD.MANIFEST), "w"))
            with self.assertRaises(SystemExit): TD.check_init(CFG, d, 1, "vis", 1, spec=q)            # a pi_0-line adapter never continues on Qwen3-8B
            json.dump({**m, "base": q["base"], "base_revision": q["revision"]}, open(os.path.join(d, TD.MANIFEST), "w"))
            self.assertEqual(TD.check_init(CFG, d, 1, "vis", 1, spec=q)["source"], TD.MANIFEST)
    def test_dpo_prompt_tokens_match_stage1_vllm_counts(self):
        """The DPO prompt rendering of Qwen3-8B reproduces the prompt token counts vLLM reported for the Stage 1 Qwen3-8B outputs."""
        snap = C.local_snapshot("Qwen/Qwen3-8B", C.V(CFG, "policy_qwen3.revision"))
        if not os.path.isdir(snap): self.skipTest("Qwen3-8B snapshot not available")
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(snap); q = C.policy_spec(CFG, "g4q")
        prompts = {(p["item_id"], p["cell"]): p for p in C.load_prompts(CFG, C.items_for_split(CFG, "all44"))}
        txt = C.render_policy_prompt(tok, q, "hello")
        self.assertEqual(txt, "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        n = 0
        for f in sorted((ACT3.parent / "runs").glob("gen_qwen3-8b*.jsonl")):
            for r in C.read_jsonl(str(f)):
                p = prompts.get((r["item_id"], r["cell"]))
                if p is None or not r.get("usage"): continue
                ids = tok(C.render_policy_prompt(tok, q, p["user"]), add_special_tokens=False)["input_ids"]
                self.assertEqual(len(ids), r["usage"]["prompt_tokens"], (r["item_id"], r["cell"])); n += 1
        self.assertGreater(n, 300)


class TestStage1Baseline(unittest.TestCase):
    def test_from_stage1_summary(self):
        out = os.path.join(tempfile.mkdtemp(), "u.json")
        self.assertEqual(EV.main(["summarize", "--from_stage1", "Qwen/Qwen3-8B", "--split", "dev", "--out", out]), 0)
        s = json.load(open(out)); self.assertEqual(sorted(s["items"]), sorted(SPLIT["dev"])); self.assertEqual(s["problems"], [])
        self.assertEqual(s["name"], "Qwen/Qwen3-8B"); self.assertAlmostEqual(s["G"], s["U45"] - s["U79"], places=12)
        key = json.load(open(ACT3.parent / "runs" / "scores_stage1_key.json"))
        used = {(k["item_id"], k["cell"], k["draw"]) for k in key.values() if k["generator"] == "Qwen/Qwen3-8B" and k["item_id"] in SPLIT["dev"] and k["cell"] in EV.CELLS}
        self.assertEqual(used, {(i, c, d) for i in SPLIT["dev"] for c in EV.CELLS for d in (1, 2, 3)})   # exactly draws 1-3 of every dev cell
        self.assertEqual(set(s["per_item"][SPLIT["dev"][0]]), {"msg45", "msg79", "msg_neutral", "G", "domain", "M_i"})   # the checkpoint U format


class TestGpuQueue(unittest.TestCase):
    def test_queue_hands_out_free_gpus(self):
        saved = RA.gpu_used_mib; RA.gpu_used_mib = lambda g: 0
        try:
            with tempfile.TemporaryDirectory() as d:
                with RA.gpu_from_queue(["4", "5"], d, 2048) as g1:
                    with RA.gpu_from_queue(["4", "5"], d, 2048) as g2: self.assertEqual((g1, g2), ("4", "5"))
                    with RA.gpu_from_queue(["5", "4"], d, 2048) as g3: self.assertEqual(g3, "5")          # 4 still held
                RA.gpu_used_mib = lambda g: 40000 if g == "4" else 0                                       # busy without the lock
                with RA.gpu_from_queue(["4", "5"], d, 2048) as g4: self.assertEqual(g4, "5")
        finally: RA.gpu_used_mib = saved
    def test_one_process_per_arm(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, ".lock_run_vis")
            with RA.file_lock(p, block=False) as h1:
                with RA.file_lock(p, block=False) as h2: self.assertEqual((h1, h2), (True, False))


if __name__ == "__main__": unittest.main()
