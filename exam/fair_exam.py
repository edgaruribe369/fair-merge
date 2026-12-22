# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""Rule 56: the fair merge ("turn it up, then round") in an exam. A small patch (LoRA) is merged into a model whose weights lie on the grid of a 16-bit format.
Which way of rounding keeps the behavior of the true fine-tune (patch added in 32 bits)? Every model runs layer by layer, so big ones fit too.
Usage: fair_exam.py check FILE.npz          (processor: same numbers as the torch version in fairmerge.py?)
       fair_exam.py judge BASE ADAPTER      (graphics chip, only through the queue)
       fair_exam.py report LIST.json"""
import sys, os, json, time, glob, numpy as np, mlx.core as mx; F=mx.float32; W="swallow_work"; say=lambda *a: print(time.strftime("%H:%M:%S"),*a,flush=True)
GRID=dict(bf16=(8,2.**-120),fp16=(11,2.**-24)); EXP=mx.array(0x7f800000,dtype=mx.uint32); TWO=mx.array(0x7f000000,dtype=mx.uint32)
def around(y,p,low):   # the grid numbers below and above y, the step and its inverse (a power of two, so nothing gets rounded here)
    a=mx.abs(y); u=mx.maximum((a.view(mx.uint32)&EXP).view(F)*2.**(1-p),low); iu=(TWO-u.view(mx.uint32)).view(F); lo=mx.floor(a*iu)*u; hi=mx.where(a==lo,lo,lo+u); s=y<0; return mx.where(s,-hi,lo),mx.where(s,-lo,hi),iu
def nearest(y,p,low): lo,hi,iu=around(y,p,low); md=(lo+hi)/2; return mx.where(y>md,hi,mx.where(y<md,lo,mx.where(mx.remainder(mx.abs(lo)*iu,2)==0,lo,hi)))   # a tie goes to the even neighbor
def chance(y,p,low,seed): lo,hi,iu=around(y,p,low); return mx.where(mx.random.uniform(shape=y.shape,key=mx.random.key(seed))<(y-lo)*iu,hi,lo)
def fair(g,L,p,low,per=128):
    """In every input column, numbers whose change is about equally big form classes of 128. Each class receives what nearest rounding would have swallowed, one whole step at a time, where the steps are finest. What's left over goes on to the next class."""
    y=g+L; lo,hi,_=around(y,p,low); x=nearest(y,p,low); s=mx.where(L<0,-1.,1.); e=(y-x)*s; to=mx.where(L<0,lo,hi); u=(to-x)*s; can=(e>0)&(u>0); m,n=L.shape; k=max(1,round(m/per)); c=-(-m//k)
    price=mx.where(can,mx.maximum(mx.abs(g),low*2.**(p-1))*2.**(1-p)-2*e,1e30); o=mx.argsort(mx.abs(L),axis=0); pick=mx.zeros(L.shape,mx.bool_); carry=mx.zeros((n,)); T=lambda a,i:mx.take_along_axis(a,i,axis=0)
    for a in range(0,m,c):
        ix=o[a:a+c]; q=mx.argsort(T(price,ix),axis=0); ix=T(ix,q); pr=T(price,ix); uu=T(u,ix)*(pr<1e29); bud=T(e,ix).sum(0)+carry; t=(mx.cumsum(uu,axis=0)-uu/2<=bud)&(pr<1e29); pick=mx.put_along_axis(pick,ix,t,axis=0); carry=bud-(uu*t).sum(0)
    return mx.where(pick,to,x)
def loud(g,L,p,low,shift=False):
    """Amplify, then round as usual: one factor k per input column, found by halving, so that the column carries exactly its share of the patch, sum(d*L) = sum(L*L).
    shift=True is the rival: |change| + mu instead of k * |change|, so that the column's sum of changes is right (least squares for a fixed total)."""
    s=mx.where(L<0,-1.,1.); a=mx.abs(L); t=s if shift else L; want=(L*t).sum(0); f=(lambda k:nearest(g+s*mx.maximum(a+k,0),p,low)) if shift else (lambda k:nearest(g+k*L,p,low)); got=lambda k:((f(k)-g)*t).sum(0)
    lo,hi=(-a.max(0),a.mean(0)+1e-30) if shift else (mx.full((L.shape[1],),.25),mx.ones((L.shape[1],)))
    for i in range(24):   # look for an upper end
        w=got(hi)<want; lo,hi=mx.where(w,hi,lo),mx.where(w,2*hi,hi); mx.eval(lo,hi,w)
        if not bool(w.any()): break
    for i in range(18): k=(lo+hi)/2; w=got(k)<want; lo,hi=mx.where(w,k,lo),mx.where(w,hi,k); mx.eval(lo,hi)
    return f(mx.where(want-got(lo)<got(hi)-want,lo,hi))
shift=lambda g,L,p,low: loud(g,L,p,low,shift=True)
def small(w,g):   # what a 4-bit file makes of these weights: one scale per 64 numbers, and the scales are those of the original (a new scale would shake all 64 numbers and hide what we want to see)
    _,s,b=mx.quantize(g,group_size=64,bits=4); s,b=s[...,None],b[...,None]; z=w.reshape(*w.shape[:-1],-1,64); return (mx.clip(mx.round((z-b)/s),0,15)*s+b).reshape(w.shape)
def root(g,L,p,low):   # the closed form: one step if the number is smaller than the square root of (1.7375 * 2^p * typical weight * |change|)
    y=g+L; x=nearest(y,p,low); lo,hi,_=around(y,p,low); q=g**2; sg=mx.sqrt(q.mean(1,keepdims=True)*q.mean(0,keepdims=True)/q.mean()); return mx.where((x==g)&(mx.abs(g)<mx.sqrt(1.7375*2.**p*sg*mx.abs(L))),mx.where(L<0,lo,hi),x)
def promise(g,L,p):   # noise of the fair merge per energy of the patch, from the theorem for small changes. Needs only the change and how many weights of a column are close to zero
    t=.25*mx.sqrt((g**2).mean(0)); f0=mx.maximum((mx.abs(g)<t).astype(F).mean(0),1e-6)/(2*t); rho=2.**p*f0/np.log(2); return ((8/(3*np.pi))*(mx.abs(L)**1.5).sum(0)/mx.sqrt(rho)).sum()/(L**2).sum()-1
VAR={"original":None,"truth":None,"bf16 nearest":("bf16",nearest),"bf16 random":("bf16",chance,1),"bf16 random 2":("bf16",chance,2),"bf16 random 3":("bf16",chance,3),"bf16 loud":("bf16",loud),"bf16 fair":("bf16",fair),"bf16 shift":("bf16",shift),"bf16 root":("bf16",root),"fp16 nearest":("fp16",nearest),"fp16 random":("fp16",chance,1),"fp16 loud":("fp16",loud),"fp16 fair":("fp16",fair)}
FOUR=("bf16 nearest","bf16 random","bf16 loud","bf16 fair")
def make(v,g,L,i):
    if v=="original": return g
    if v=="truth": return g+L
    q=VAR[v]; p,low=GRID[q[0]]; return q[1](g+L,p,low) if q[1] is nearest else chance(g+L,p,low,1000*q[2]+i) if q[1] is chance else q[1](g,L,p,low)
def texts(tok,n=48,S=192):   # passages from the test part and conversations that weren't used while the method was built
    from moe_lib import passages; P=passages(tok,n//4,"test"); X=[x[:S] for k in P for x in P[k]]; D=json.load(open("recipe/tulu.json")); C=[]
    for q in D[500:]:
        t=q["messages"] if "messages" in q else [dict(role="user",content=q["prompt"]),dict(role="assistant",content=q["completion"])]
        try: i=tok.apply_chat_template(t,tokenize=False); i=tok.encode(i,add_special_tokens=False)[:S]
        except Exception: i=tok.encode("\n\n".join(z["content"] for z in t))[:S]   # a base model without a chat format
        if len(i)==S: C.append(i)
        if len(C)==n: break
    return np.array([list(map(int,x)) for x in X]+C)
def judge(base,repo):
    mx.set_memory_limit(int(40e9)); mx.set_cache_limit(int(2e9)); from mlx_lm import load; from mlx.utils import tree_flatten, tree_unflatten, tree_map; from swallow_kl import folder; from revive_kl import adapter_mx
    t0=time.time(); m,tok=load(folder(base).rstrip("/"),lazy=True); AD=adapter_mx(repo); X=texts(tok); N=len(X); I=range(0,N,8); e=m.model.embed_tokens; e.update(tree_map(lambda a:a.astype(F),e.parameters())); h0=[e(mx.array(X[i:i+8])) for i in I]; mx.eval(h0); H={v:h0 for v in VAR}; mask="causal"; S=[]; seen=0
    for i,l in enumerate(m.model.layers):
        P=dict(tree_flatten(l.parameters())); ch=[k for k in P if f"model.layers.{i}.{k[:-7]}" in AD and k.endswith(".weight")]; assert all(P[k].dtype==mx.bfloat16 for k in ch); P={k:a.astype(F) for k,a in P.items()}; D={}; seen+=len(ch)
        for k in ch: B,A,s=AD[f"model.layers.{i}.{k[:-7]}"]; D[k]=mx.array((B@A*s).astype(np.float32))
        mx.eval(P,D); D={k:d for k,d in D.items() if float(mx.abs(d).max())>0}; R={k:dict(layer=i,name=k[:-7],steps=float(mx.sqrt((D[k]**2).sum()/(mx.maximum((mx.abs(P[k]).view(mx.uint32)&EXP).view(F),2.**-120)**2*2.**-14).sum())),energy=float((D[k]**2).sum()),promise=float(promise(P[k],D[k],8)),promise16=float(promise(P[k],D[k],11))) for k in D}
        Q0={}
        for v in VAR:
            w={k:make(v,P[k],D[k],10*i+j) for j,k in enumerate(D)}; mx.eval(w); l.update(tree_unflatten(list((P|w).items()))); H[v]=[l(h,mask,None) for h in H[v]]; mx.eval(H[v])
            if v=="truth" or v in FOUR:   # how much of the patch is left if somebody makes a 4-bit file out of it
                for k in D: q0=small(P[k],P[k]) if v=="truth" else Q0[k]; Q0[k]=q0; mx.eval(q0); R[k]["4 bits, "+v]=float(((small(w[k],P[k])-q0)*D[k]).sum()/(D[k]**2).sum())
            if v not in ("original","truth"):
                for k in D: d=w[k]-P[k]; E=(D[k]**2).sum(); R[k][v]=[float((d*D[k]).sum()/E),float(((d-D[k])**2).sum()/E),float((d!=0).astype(F).mean())]   # kept, noise, moved
        S+=R.values(); l.update(tree_map(lambda a:mx.zeros((1,)),l.parameters())); del P,D,w,Q0; mx.clear_cache()
    assert seen==len(AD),f"{seen} of {len(AD)} matrices found in the model"; m.model.norm.update(tree_map(lambda a:a.astype(F),m.model.norm.parameters())); tie=getattr(m.args,"tie_word_embeddings",False) or not hasattr(m,"lm_head")
    if not tie: m.lm_head.update(tree_map(lambda a:a.astype(F),m.lm_head.parameters()))
    head=(lambda h:e.as_linear(m.model.norm(h))) if tie else (lambda h:m.lm_head(m.model.norm(h))); lp=lambda h:(lambda z:z-mx.logsumexp(z,axis=-1,keepdims=True))(head(h)); O={v:[] for v in VAR if v!="truth"}
    for b in range(len(I)):
        for a in range(0,H["truth"][b].shape[0],2):
            zo,zt=lp(H["original"][b][a:a+2]),lp(H["truth"][b][a:a+2]); p=mx.exp(zt); da=zt-zo; da=da-(p*da).sum(-1,keepdims=True); mx.eval(zo,zt,p,da)
            for v in O: zv=lp(H[v][b][a:a+2]); dv=zv-zo; dv=dv-(p*dv).sum(-1,keepdims=True); o=mx.stack([(p*da*dv).sum((-1,-2)),(p*da*da).sum((-1,-2)),(p*(zt-zv)).sum((-1,-2)),(zt.argmax(-1)!=zv.argmax(-1)).sum(-1).astype(F)],-1); O[v]+=np.array(o).tolist()
    out=dict(base=base,adapter=repo,positions=X.shape[1],texts=O,matrices=S,seconds=time.time()-t0,peak=mx.get_peak_memory()/1e9); os.makedirs(W,exist_ok=True); json.dump(out,open(f"{W}/fair_{repo.replace('/','--')}.json","w")); show(out)
def kl(o,v,i=None): f=lambda v:np.array(o["texts"][v])[:,2]; z=np.mean([f(k) for k in o["texts"] if k.startswith("bf16 random")],0) if v=="bf16 random" else f(v); return float((z if i is None else z[i]).sum()/(len(z) if i is None else len(i))/o["positions"])
def show(o):
    say(f"{o['adapter']} on {o['base']}: {len(o['matrices'])} changed matrices, size {np.median([z['steps'] for z in o['matrices']]):.3f} steps (middle), {len(o['texts']['original'])} texts, {o['seconds']:.0f}s, peak {o['peak']:.1f} GB")
    for v in o["texts"]:
        z=np.array(o["texts"][v]).sum(0); M=np.array([q[v] for q in o["matrices"] if v in q]); E=np.array([q["energy"] for q in o["matrices"]]); print(f"   {v:14} KL from the true fine-tune {z[2]/len(o['texts'][v])/o['positions']:.3e}, behavior kept {z[0]/z[1]:7.1%}, other next token {z[3]/len(o['texts'][v])/o['positions']:.3%}"+(f" | matrices (weighted): kept {(M[:,0]*E).sum()/E.sum():6.1%}, noise {(M[:,1]*E).sum()/E.sum():6.2f}, moved {M[:,2].mean():.2%}" if len(M) else ""),flush=True)
    if "4 bits, truth" in o["matrices"][0]: print("   left in a 4-bit file made from it (weighted):",", ".join(f"{v} {np.dot([q['4 bits, '+v] for q in o['matrices']],E)/E.sum():.1%}" for v in ("truth",)+FOUR),flush=True)
def report(F):   # grades of rule 56
    D=json.load(open(F)); O={a:json.load(open(q)) for g in D for _,a in D[g] if os.path.exists(q:=f"{W}/fair_{a.replace('/','--')}.json")}; G=[a for _,a in D["gentle"] if a in O]; S=[a for _,a in D["strong"] if a in O]; I=np.random.default_rng(56).integers(0,96,(4000,96)); K=("bf16 nearest","bf16 random","bf16 loud","bf16 fair","bf16 shift","bf16 root","fp16 nearest","fp16 random","fp16 loud","fp16 fair"); T={}
    print(f"{'KL from the true fine-tune / KL of the original':61}"+"".join(f"{k:>13}" for k in K)+"   kept by bf16 loud")
    for a in G+S:
        o=O[a]; k0=kl(o,"original"); n=len(o["texts"]["original"]); I_=I%n; z=np.array(o["texts"]["bf16 loud"]).sum(0); E=np.array([q["energy"] for q in o["matrices"]]); T[a]={k:kl(o,k) for k in K}|dict(original=k0,kept=z[0]/z[1],size=float(np.median([q["steps"] for q in o["matrices"]])),four={v:float(np.dot([q["4 bits, "+v] for q in o["matrices"]],E)/E.sum()) for v in ("truth",)+FOUR}); T[a]["range"]={q:[float(v) for v in np.percentile([kl(o,"bf16 loud",j)/kl(o,q,j) for j in I_],[2.5,97.5])] for q in ("bf16 random","bf16 nearest","fp16 nearest")}; t=T[a]
        print(f"{a[:46]:46} size {t['size']:6.3f} "+"".join(f"{t[k]/k0:13.4f}" for k in K)+f"   {t['kept']:7.1%} | original {k0:.1e} | loud over random {t['bf16 loud']/t['bf16 random']:.2f} ({t['range']['bf16 random'][0]:.2f} to {t['range']['bf16 random'][1]:.2f}), over nearest {t['bf16 loud']/t['bf16 nearest']:.2f} ({t['range']['bf16 nearest'][0]:.2f} to {t['range']['bf16 nearest'][1]:.2f}), over fp16 {t['bf16 loud']/t['fp16 nearest']:.2f} | in 4 bits "+", ".join(f"{k} {v:.0%}" for k,v in t["four"].items()))
    r=lambda a,x,y: T[a][x]/T[a][y]; near=lambda L:[a for a in L if a.split("/")[0] in ("Hooshaai","kaiser0004","bimal2004","uygarkurt","usama10","NeelContractor")]; g6=near(G); g5=[a for a in g6 if not a.startswith("Neel")]
    a1=[r(a,"bf16 loud","bf16 random")<=2/3 for a in G]; b1=[r(a,"bf16 loud","bf16 nearest")<=2/3 for a in g6]; f2=[.95<=T[a]["kept"]<=1.05 for a in G]; f3=[r(a,"fp16 loud","fp16 nearest") for a in G+S]; h=[r(a,"fp16 loud","fp16 nearest")<=.5 for a in g5]; f4=[r(a,"bf16 loud","bf16 nearest") for a in G+S]
    M=[(m["bf16 loud"][1],m["bf16 random"][1]) for a in O for m in O[a]["matrices"] if m["steps"]<.3]; f5=[x<=.4*y for x,y in M]; ok=lambda L,x:sum(v<=x for v in L)
    print(f"F1 against random {sum(a1)} of {len(a1)} (10 needed), against nearest {sum(b1)} of {len(b1)} (5 needed): {sum(a1)>=10 and sum(b1)>=5}\nF2 {sum(f2)} of {len(f2)} (10 needed): {sum(f2)>=10}\nF3 at most 1.1 times: {ok(f3,1.1)} of {len(f3)} (17 needed), half: {sum(h)} of {len(h)} (4 needed): {ok(f3,1.1)>=17 and sum(h)>=4}\nF4 at most 1.1 times: {ok(f4,1.1)} of {len(f4)} (16 needed), worst {max(f4):.2f} (1.25 allowed): {ok(f4,1.1)>=16 and max(f4)<=1.25}\nF5 {sum(f5)} of {len(f5)} = {np.mean(f5):.1%}, middle ratio {np.median([x/y for x,y in M]):.2f}: {np.mean(f5)>=.95}"); json.dump(T,open("fair_exam.json","w"),indent=1)
if __name__=="__main__":
    if sys.argv[1]=="check":
        mx.set_default_device(mx.cpu); Z=np.load(sys.argv[2])
        for t in range(int(Z["n"])):
            for q in ("bf16","fp16"):
                g,L=mx.array(Z[f"g{t}"]),mx.array(Z[f"L{t}"]); p,low=GRID[q]; print(t,q,"nearest differs in",int((nearest(g+L,p,low)!=mx.array(Z[f"{q}n{t}"])).sum()),"| fair differs in",int((fair(g,L,p,low)!=mx.array(Z[f"{q}f{t}"])).sum()),"| loud differs in",int((loud(g,L,p,low)!=mx.array(Z[f"{q}l{t}"])).sum()) if f"{q}l{t}" in Z else "-","| shift",int((shift(g,L,p,low)!=mx.array(Z[f"{q}s{t}"])).sum()) if f"{q}s{t}" in Z else "-","of",g.size,"| moved",int((fair(g,L,p,low)!=g).sum()),flush=True)
            L=mx.array(Z[f"L{t}"]); g=mx.array(Z[f"g{t}"]); x=fair(g,L,*GRID["bf16"]); print("   promised noise",float(promise(g,L,8)),"measured",float(((x-g-L)**2).sum()/(L**2).sum()),"fp16",float(promise(g,L,11)),float(((fair(g,L,*GRID["fp16"])-g-L)**2).sum()/(L**2).sum()))
    elif sys.argv[1]=="judge": judge(*sys.argv[2:4])
    elif sys.argv[1]=="report": report(sys.argv[2])
    elif sys.argv[1]=="show": [show(json.load(open(f))) for f in sorted(glob.glob(f"{W}/fair_*.json"))]
