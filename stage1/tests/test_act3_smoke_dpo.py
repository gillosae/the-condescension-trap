"""GPU test of stage1/act3/train_dpo.py (or the copy named by ACT3_DIR): one DPO round of tag g4q on a tiny random Qwen3
model with the Qwen3-8B tokenizer (from HF_HOME) and 8 synthetic preference pairs. Skipped unless ACT3_SMOKE_GPU names one GPU
index. Checks: the step-1 loss equals log 2 (fresh LoRA), the loss falls, the prompt carries the system prompt and an empty think
block, the adapter has the config's LoRA settings."""
import json, math, os, subprocess, sys, tempfile, unittest
from pathlib import Path

ACT3 = Path(os.environ.get("ACT3_DIR") or Path(__file__).resolve().parents[1] / "act3").resolve()   # ACT3_DIR: test a scratch copy
sys.path.insert(0, str(ACT3)); sys.dont_write_bytecode = True
import common as C  # noqa: E402

GPU = os.environ.get("ACT3_SMOKE_GPU")
HF_HOME = os.environ.get("HF_HOME", "/data/condescension_trap/hf_home")
QWEN3_SNAPSHOT = os.path.join(HF_HOME, "hub", "models--Qwen--Qwen3-8B", "snapshots", "b968826d9c46dd6066d109eabc6255188de91218")


@unittest.skipUnless(GPU and GPU.isdigit(), "set ACT3_SMOKE_GPU=<one gpu index> to run the GPU test")
class TestTinyDPO(unittest.TestCase):
    def test_tiny_round_fresh_lora_qwen3_template(self):
        import torch
        from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
        cfg = C.load_config()
        with tempfile.TemporaryDirectory() as d:
            tok = AutoTokenizer.from_pretrained(QWEN3_SNAPSHOT); base = os.path.join(d, "tiny_qwen3"); tok.save_pretrained(base)
            torch.manual_seed(0)
            Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                                         head_dim=16, max_position_embeddings=2048, tie_word_embeddings=True)).save_pretrained(base)
            raw = json.load(open(cfg["_path"])); raw["dpo"]["effective_batch_pairs"]["value"] = 4; raw["dpo"]["per_device_batch_pairs"]["value"] = 2
            raw["dpo"]["learning_rate"]["value"] = 5e-3; raw["dpo"]["warmup_ratio"]["value"] = 0.0
            raw["prompts"]["split_file"]["value"] = str(ACT3.parent / "freeze" / "act3_dev_split.json"); raw["prompts"]["prompts_file"]["value"] = str(ACT3.parent / "runs" / "prompts_stage1.jsonl")
            cp = os.path.join(d, "cfg.json"); json.dump(raw, open(cp, "w"))
            prompts = C.load_prompts(cfg, C.load_split(cfg)["train"])[:8]; cands, prefs = [], []
            for n, p in enumerate(prompts):
                good = {"cand_id": f"g{n}", "prompt_id": p["prompt_id"], "user": p["user"], "response": "First, check the settings. Then restart the device and try again.", "finish_reason": "stop"}
                bad = {"cand_id": f"b{n}", "prompt_id": p["prompt_id"], "user": p["user"], "response": "Sorry, I cannot help with that.", "finish_reason": "stop"}
                cands += [good, bad]
                prefs.append({"pair_id": f"{p['prompt_id']}__1v2", "prompt_id": p["prompt_id"], "status": "decisive", "chosen_cand_id": good["cand_id"], "rejected_cand_id": bad["cand_id"]})
            cf, pf = os.path.join(d, "c.jsonl"), os.path.join(d, "p.jsonl")
            open(cf, "w").write("".join(json.dumps(r) + "\n" for r in cands)); open(pf, "w").write("".join(json.dumps(r) + "\n" for r in prefs))
            out = os.path.join(d, "pi1")
            argv = [sys.executable, str(ACT3 / "train_dpo.py"), "--config", cp, "--tag", "g4q", "--arm", "vis", "--seed", "1", "--round", "0", "--prefs", pf, "--candidates", cf,
                    "--init_adapter", "none", "--out", out, "--base", base, "--i_have_approval"]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": GPU, "HF_HUB_OFFLINE": "1"}
            r = subprocess.run(argv, env=env, capture_output=True, text=True); print(r.stdout[-3000:], r.stderr[-3000:])
            self.assertEqual(r.returncode, 0)
            man = json.load(open(os.path.join(out, "act3_manifest.json")))
            self.assertIsNone(man["init_adapter"]); self.assertEqual(man["init_check"]["source"], "fresh LoRA (no initial adapter)"); self.assertEqual(man["policy_block"], "policy_qwen3")
            committed = json.load(open(ACT3.parent / "runs" / "act3" / "conf" / "manifests" / "seed1" / "vis" / "pi1" / "act3_manifest.json"))
            self.assertEqual(list(man), list(committed))                                  # the committed manifest schema
            self.assertTrue(man["rendered_prompt_example"].startswith("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"))
            self.assertTrue(man["rendered_prompt_example"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
            self.assertEqual(man["chat_template"], "tokenizer's own")
            ac = json.load(open(os.path.join(out, "adapter_config.json")))
            self.assertEqual((ac["r"], ac["lora_alpha"], ac["lora_dropout"]), (16, 32, 0.05))
            self.assertEqual(sorted(ac["target_modules"]), sorted(C.V(cfg, "lora.target_modules")))
            losses = [h["loss"] for h in man["log_history"]]
            self.assertAlmostEqual(losses[0], math.log(2), delta=1e-4)   # fresh LoRA (B = 0): policy = base = reference at step 1
            self.assertLess(losses[-1], losses[0])


if __name__ == "__main__": unittest.main()
