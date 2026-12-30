import json, urllib.request, shiftlib as S
u="https://huggingface.co/datasets/cccat6/ASCII_Art_VLA/resolve/main/Qwen3-0.6B/stage_20/train.jsonl"
L=urllib.request.urlopen(urllib.request.Request(u,headers={"Range":"bytes=0-2000000"})).read().decode(errors="ignore").split("\n")[:-1]
n=ok=nd=0; ds=[]
for l in L:
    d=json.loads(l)
    if d["step"]: continue
    env=S.make_env(S.generate_scene(d["reachability"],int(d["episode_id"])),d["reachability"])
    m=S.messages(env,[],d["ascii_art"],"multi"); n+=1; ok+= m==d["messages"][:-1]
    mine=S.ascii_of(env); c=sum(a!=b for a,b in zip(mine,d["ascii_art"])); ds.append(c)
    if n>=25: break
print(f"multi-turn messages identical to released: {ok}/{n}; characters differing per 5184-char frame: {ds}")
