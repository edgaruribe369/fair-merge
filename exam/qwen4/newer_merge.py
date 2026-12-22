# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""Rule 62: turn it up, then round, on the real Qwen4-35B-A3B (114 GB). The original is read from the internet one layer at a time (program of rule 34), all streams run side by side, nothing big is stored.
For every adapter: truth (original + change in 32 bits), usual (rounded to bf16 as every tool does), coin (up or down by chance, right on average), loud (one factor per input column, so that 100% arrives), and fp16 (the usual merge stored in fp16 instead of bf16: same size, steps 8 times finer).
Measure as in rule 56: KL distance to the truth, in % of the distance of the untouched original. "Shows": how much of the true change of the answers is there. Plus: how often another set of experts is chosen.
Usage: newer_merge.py judge LIST.json gpu [smoke] | toy | show"""
import sys, os, re, json, time, numpy as np
import giant_clocks as C, mlx.core as mx, mlx.nn as nn; from mlx.utils import tree_flatten, tree_unflatten; import fair_exam as X; F=mx.float32; say=C.say; SMOKE=C.SMOKE; P16=X.GRID["bf16"]; ARMS=("truth","usual","coin","loud","fp16")
def make(v,g,B,A,seed):   # g: bf16 weights as 32-bit numbers, change = B A
    L=B@A; y=g+L
    if v=="truth": return y
    if v=="usual": return X.nearest(y,*P16)
    if v=="coin": return X.chance(y,*P16,seed)
    if v=="fp16": return X.nearest(y,*X.GRID["fp16"])
    assert v=="loud"; return X.loud(g,L,*P16)
def adapter(repo):   # name inside a layer -> (up, down with the strength inside), for every layer
    from swallow_kl import folder; d=folder(repo); c=json.load(open(d+"adapter_config.json")); assert not c.get("use_dora") and not c.get("rank_pattern") and not c.get("alpha_pattern"); Z=mx.load(d+"adapter_model.safetensors"); s=c["lora_alpha"]/(c["r"]**.5 if c.get("use_rslora") else c["r"]); O={}
    for k in Z:
        m=re.match(r"^.*?layers\.(\d+)\.(.+)\.lora_A(?:\.default)?\.weight$",k)
        if m: O.setdefault(int(m[1]),{})[m[2]+".weight"]=(Z[k.replace("lora_A","lora_B")].astype(F),Z[k].astype(F)*s)
    assert 2*sum(map(len,O.values()))==len(Z),(repo,len(Z)); return O
def stats(x,g,B,A): d=x-g; L=B@A; E=(L*L).sum(); return [float((d*L).sum()/E),float(((d-L)**2).sum()/E),float((d!=0).astype(F).mean())]
def judge(lst):
    names=json.load(open(lst))["use"]; AD={r:adapter(r) for r in names}; src=C.Qwen4("orig"); P=C.get_passages(src,"qwen4"); P=P[:8] if SMOKE else P[:len(P)//2*1]; streams=["original"]+[f"{r}|{v}" for r in names for v in ARMS]; t0=time.time(); src.prepare(P); C.TOPK[0]=src.K; BS=C.BS; last=4 if SMOKE else src.NL
    W=src.weights("embed",src.fetch("embed")); say("start"+src.guard("embed",W)); ids,j=np.unique(P,return_inverse=True); j=mx.array(j.reshape(P.shape)); e=W["weight"][mx.array(ids)].astype(F); h0=np.concatenate([np.array(src.start(e,j[i:i+BS])) for i in range(0,len(P),BS)]); H={s:h0 for s in streams}; del W,e; mx.clear_cache(); S={r:[] for r in names}; FL={s:[] for s in streams}; say(f"{len(P)} passages, {P.size} next tokens, {len(streams)} streams, {h0.nbytes*len(streams)/1e9:.1f} GB of states")
    for part,box in C.ahead(src,[*range(last),"head"]):
        t1=time.time(); m=src.module(part); W=src.weights(part,box.pop()); note=src.guard(part,W); want={k:v.shape for k,v in tree_flatten(m.parameters())}; assert want=={k:v.shape for k,v in W.items()},set(want)^set(W); W=W|src.exact
        for q,x in m.named_modules():
            if q.endswith("mlp.gate"): x.__class__=C.Spy
        C.fill(m,W,set(),None); src.V=src.rows.astype(F) if getattr(m,"ple",None) is not None else None; t2=time.time()
        if part=="head": break
        def go(h):
            C.SEEN.clear(); out=np.empty_like(h)
            for i in range(0,len(P),BS): o=src.run(m,mx.array(h[i:i+BS]),mx.array(P[i:i+BS])); mx.eval(o,C.SEEN); out[i:i+BS]=np.array(o)
            return out,np.concatenate([np.array(x) for x in C.SEEN]) if C.SEEN else None
        H["original"],r0=go(H["original"])
        for n,r in enumerate(names):
            ch=AD[r].get(part,{}); G={k:W[k].astype(F) for k in ch}
            for k,(B,A) in ch.items(): assert G[k].shape==(B.shape[0],A.shape[1]),(r,part,k,G[k].shape,B.shape,A.shape)
            rec={k:dict(layer=part,name=k[:-7],energy=float(((B@A)**2).sum())) for k,(B,A) in ch.items()}; rt=None
            for v in ARMS:
                s=f"{r}|{v}"
                if ch:
                    w={k:make(v,G[k],B,A,100000*n+100*part+i) for i,(k,(B,A)) in enumerate(ch.items())}; mx.eval(w); m.update(tree_unflatten(list(w.items())))
                    for k,(B,A) in ch.items():
                        if v!="truth" and rec[k]["energy"]>0: rec[k][v]=stats(w[k],G[k],B,A)
                    del w
                if not ch and H[s] is H["original"]: continue
                H[s],rv=go(H[s])
                if v=="truth": rt=rv; FL[s].append(float((rv!=r0).any(1).mean()) if rv is not None else 0.)
                elif rv is not None: FL[s].append(float((rv!=rt).any(1).mean()))
            if ch: m.update(tree_unflatten(list(G.items())))
            S[r]+=rec.values()
        del W,m; src.layer=None; mx.clear_cache(); say(f"layer {part+1:2} of {last}: {t2-t1:.0f}s to unpack, {time.time()-t2:.0f}s to run, {src.f.bytes/1e9:.1f} GB read, {mx.get_peak_memory()/1e9:.0f} GB peak, {(time.time()-t0)/60:.0f} min{note[:60]}")
    lp=lambda h:(lambda y:y-mx.logsumexp(y,axis=-1,keepdims=True))(src.logits(m,h).astype(F)); O={s:[] for s in streams if not s.endswith("|truth")}; T={r:[] for r in names}
    for i in range(0,len(P)):
        zo=lp(mx.array(H["original"][i:i+1])); mx.eval(zo)
        for r in names:
            zt=lp(mx.array(H[f"{r}|truth"][i:i+1])); p=mx.exp(zt); da=zt-zo; da=da-(p*da).sum(-1,keepdims=True); mx.eval(zt,p,da)
            for s in ["original"]+[f"{r}|{v}" for v in ARMS[1:]]:
                zv=zo if s=="original" else lp(mx.array(H[s][i:i+1])); dv=zv-zo; dv=dv-(p*dv).sum(-1,keepdims=True); o=[float(x) for x in ((p*da*dv).sum(),(p*da*da).sum(),(p*(zt-zv)).sum(),(zt.argmax(-1)!=zv.argmax(-1)).sum())]; (T[r] if s=="original" else O[s]).append(o)
        del zo; mx.clear_cache()
    out=dict(names=names,positions=int(P.shape[1]),texts=O|{f"{r}|original":T[r] for r in names},matrices=S,flips=FL,seconds=time.time()-t0,smoke=SMOKE); out["texts"].pop("original",None); json.dump(out,open(f"newer/merge{'_smoke' if SMOKE else ''}_{os.path.basename(lst)[:-5]}.json","w")); show(out)
def show(o):
    say(f"Qwen4-35B-A3B, {len(o['texts'][o['names'][0]+'|original'])} passages, {o['seconds']/60:.0f} min")
    for r in o["names"]:
        k0=np.array(o["texts"][r+"|original"])[:,2].sum(); M=o["matrices"][r]; E=np.array([q["energy"] for q in M]); n=len(o["texts"][r+"|original"])*o["positions"]; print(f"   {r}: {len(M)} changed matrices, the whole training is worth KL {k0/n:.2e}, changes the chosen experts in {np.mean(o['flips'][r+'|truth']):.2%}")
        for v in ("original",)+ARMS[1:]:
            z=np.array(o["texts"][f"{r}|{v}"]).sum(0); q=np.array([x.get(v,[0,0,0]) for x in M]); print(f"      {v:9} distance {100*z[2]/k0:8.2f}%, shows {z[0]/z[1]:7.1%}, other next word {z[3]/n:6.2%}"+(f" | weights: arrived {(q[:,0]*E).sum()/E.sum():6.1%}, noise {(q[:,1]*E).sum()/E.sum():7.2f}, moved {q[:,2].mean():6.2%} | other experts {np.mean(o['flips'][f'{r}|{v}']):6.2%}" if v!="original" else ""))
def toy():   # do the arms do what they say? Without the graphics chip
    mx.random.seed(0); g=X.nearest(mx.random.normal((2048,512))*.03*mx.exp(.5*mx.random.normal((1,512))),*P16); B=mx.random.normal((2048,16)); A=mx.random.normal((16,512))
    for c in (3e-6,1e-5,1e-4):
        for v in ARMS[1:]: x=make(v,g,B,A*c,5); s=stats(x,g,B,A*c); grid=X.GRID["fp16"] if v=="fp16" else P16; print(f"{c:g} {v:6} arrived {s[0]:6.1%} noise {s[1]:8.3f} moved {s[2]:6.2%}, on the grid {bool((X.nearest(x,*grid)==x).all())}")
if __name__=="__main__":
    a=[x for x in sys.argv[1:] if x not in ("gpu","smoke")]
    if a[0]=="judge": judge(a[1])
    elif a[0]=="toy": toy()
    else: [show(json.load(open(f))) for f in sorted(__import__("glob").glob("newer/merge_*.json"))]
