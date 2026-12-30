"""Do the released simulator and encoder reproduce the released frames and prompts here?"""
import io, json, sys, urllib.request, zipfile
import numpy as np
from PIL import Image
import shiftlib as S

z = zipfile.ZipFile(sys.argv[1]); n = int(sys.argv[2])
url = "https://huggingface.co/datasets/cccat6/ASCII_Art_VLA/resolve/main/Qwen3-0.6B/stage_20/train.jsonl"
px = ch = 0
for seed in range(1, n + 1):
    ref = np.asarray(Image.open(io.BytesIO(z.read(f"reachable_simple/{seed}/0.png"))).convert("RGB"))
    env = S.make_env(S.generate_scene("reachable-simple", seed), "reachable-simple")
    im = env.get_frame_rgb()
    px += bool((im == ref).all()); ch += S.encode_ascii(ref, 96, 54) == S.ascii_of(env)
print(f"frames identical {px}/{n}; ascii identical {ch}/{n}")
req = urllib.request.Request(url, headers={"Range": "bytes=0-3000000"})
lines = urllib.request.urlopen(req).read().decode(errors="ignore").split("\n")[:-1]
ok = tot = 0
for l in lines:
    d = json.loads(l)
    if d["step"] or tot >= n:
        continue
    env = S.make_env(S.generate_scene(d["reachability"], int(d["episode_id"])), d["reachability"])
    tot += 1; ok += S.ascii_of(env) == d["ascii_art"] and env.instruction in d["prompt"]
print(f"released training prompts reproduced {ok}/{tot}")
print("message roles, released:", [m["role"] for m in d["messages"]], "| builder:", [m["role"] for m in S.messages(env, [], S.ascii_of(env))])
