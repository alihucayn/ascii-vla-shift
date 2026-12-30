"""Closed-loop paired evaluation. Work is split into shards guarded by lock files, so any number of
jobs on any GPU type can share one queue and a preempted job loses at most one shard.
usage: run_eval.py --root DIR --backend vllm|hf --models Qwen3-0.6B,Qwen3-4B --category reachable-simple"""
import argparse, json, os, pickle, socket, time
from pathlib import Path
import shiftlib as S

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
p.add_argument("--backend", default="hf")
p.add_argument("--fmt", default="single", choices=["single", "multi"], help="user prompt as one turn or as four")
p.add_argument("--models", default="Qwen3-0.6B")
p.add_argument("--category", default="reachable-simple")
p.add_argument("--conds", default=",".join(S.CONDITIONS))
p.add_argument("--n", type=int, default=1000)
p.add_argument("--shard", type=int, default=100)
p.add_argument("--bs", type=int, default=16)
p.add_argument("--tag", default="main")
p.add_argument("--mem", type=float, default=0.88)
a = p.parse_args()


class VLLM:
    def __init__(s, base, lora):
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        s.llm = LLM(model=base, enable_lora=True, max_lora_rank=16, max_model_len=4096, dtype="bfloat16",
                    enable_prefix_caching=True, enforce_eager=True, max_num_seqs=64, gpu_memory_utilization=a.mem, seed=0)
        s.tok = s.llm.get_tokenizer()
        s.sp = SamplingParams(temperature=0.0, max_tokens=48)
        s.lora = LoRARequest("ascii", 1, lora)

    def __call__(s, prompts):
        ids = [{"prompt_token_ids": s.tok.encode(x, add_special_tokens=False)} for x in prompts]
        out = s.llm.generate(ids, s.sp, lora_request=s.lora, use_tqdm=False)
        return [o.outputs[0].text for o in out]


class HF:
    def __init__(s, base, lora):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        s.t = torch; s.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if s.dev == "cpu":
            torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", 8)))
            s.dtype = torch.float32
        else:  # bf16 as in the authors' runs; Volta and older have no native bf16
            s.dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
            if torch.cuda.get_device_properties(0).total_memory < 14e9:
                a.bs = min(a.bs, 8)
        print("device", s.dev, torch.cuda.get_device_name() if s.dev == "cuda" else "", s.dtype, flush=True)
        s.tok = AutoTokenizer.from_pretrained(base); s.tok.padding_side = "left"
        m = AutoModelForCausalLM.from_pretrained(base, dtype=s.dtype)
        s.m = PeftModel.from_pretrained(m, lora).merge_and_unload().to(s.dev).eval()

    def __call__(s, prompts):
        res = []
        for i in range(0, len(prompts), a.bs):
            x = s.tok(prompts[i:i + a.bs], return_tensors="pt", padding=True, add_special_tokens=False).to(s.dev)
            with s.t.inference_mode():
                o = s.m.generate(**x, max_new_tokens=48, do_sample=False, pad_token_id=s.tok.pad_token_id)
            res += s.tok.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return res


def rollout(gen, scenes, cond):
    dx, dy = S.CONDITIONS[cond]
    st = [dict(seed=r["seed"], env=S.make_env(S.shift_scene(r["scene"], dx, dy), a.category), hist=[], raw=[],
               done=False, success=False, reason="max_steps") for r in scenes]
    for _ in range(30):
        act = [x for x in st if not x["done"]]
        if not act:
            break
        pr = [gen.tok.apply_chat_template(S.messages(x["env"], x["hist"], S.ascii_of(x["env"]), a.fmt), tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False) for x in act]
        for x, raw in zip(act, gen(pr)):
            x["raw"].append(raw)
            try:
                action = S.extract_action(raw)
            except ValueError:
                x.update(done=True, reason="invalid_action"); continue
            x["hist"].append(action)
            if S.is_unreachable_action(action):
                x.update(done=True, reason="unreachable_incorrect"); continue
            _, done, info = x["env"].step(action)
            if done:
                r = "success" if info.get("success") else "collision" if info.get("collision") else "invalid_action"
                x.update(done=True, success=r == "success", reason=r)
    return [dict(seed=x["seed"], cond=cond, success=x["success"], reason=x["reason"], steps=len(x["raw"]),
                 actions=x["hist"], raw_first=x["raw"][0], raw_last=x["raw"][-1]) for x in st]


rows = pickle.load(open(a.root / f"data/scenes_{a.category}.pkl", "rb"))[:a.n]
for model in a.models.split(","):
    out = a.root / "runs" / a.tag / model / a.category
    out.mkdir(parents=True, exist_ok=True)
    # shard-major order: every condition of a seed block finishes before the next block starts
    todo = [(i, c) for i in range(0, len(rows), a.shard) for c in a.conds.split(",")]
    gen = None
    for i, c in todo:
        f, lock = out / f"{c}_{i:05d}.jsonl", out / f"{c}_{i:05d}.lock"
        if f.exists():
            continue
        try:  # only a stale lock may be removed, otherwise two workers can take the same shard
            if time.time() - lock.stat().st_mtime < 5400:
                continue
            lock.unlink(missing_ok=True)
        except FileNotFoundError:
            pass
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        try:
            if gen is None:
                gen = {"vllm": VLLM, "hf": HF}[a.backend](str(a.root / f"models/base/{model}"),
                                                          str(a.root / f"models/lora/{model}/stage_20/lora"))
            t = time.time(); res = rollout(gen, rows[i:i + a.shard], c)
            tmp = f.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text("".join(json.dumps(dict(r, backend=a.backend)) + "\n" for r in res)); tmp.rename(f)
            print(model, c, i, "success", sum(r["success"] for r in res), "/", len(res),
                  f"{time.time() - t:.0f}s", socket.gethostname(), flush=True)
        finally:
            lock.unlink(missing_ok=True)
    del gen
