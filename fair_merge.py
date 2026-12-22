# Copyright 2026 Edgar Uribe
# SPDX-License-Identifier: Apache-2.0
"""Fair merge: bake a small change (a LoRA, or a whole fine-tune kept in 32 bits) into a 16-bit model without losing it.

Why: a gentle fine-tune changes most weights by less than half a step of the 16-bit format. Ordinary merging rounds each of those changes
back to zero. Rounding by coin flip keeps them on average, but adds a lot of noise. The fair merge turns the change up before rounding, with one
factor per input column, exactly so far that 100% of it arrives. Among all ways of rounding that bring 100% across, this is the quietest one.
No data, no training, no random numbers, no settings.

Usage:
  python fair_merge.py BASE ADAPTER OUT            BASE, ADAPTER: folders in Hugging Face format. OUT: new folder
  python fair_merge.py BASE FINETUNE32 OUT --full  FINETUNE32: the whole fine-tuned model saved in 32 bits
  python fair_merge.py BASE ADAPTER OUT --as-adapter   OUT: a louder copy of the adapter instead of a model. Any tool that merges LoRAs and
                         rounds to the nearest number turns it into the fair merge. Not for tools that round by chance (Unsloth does,
                         unless UNSLOTH_MERGE_ROUNDING=nearest). It's made for this original and this format, and only for merging
  --dtype bf16 | fp16    format of the output (default bf16). fp16 has steps 8 times finer. Take it if your model runs well in fp16,
                         and never convert that file to bf16 afterward, because this would round the change away after all
  --rule fair | nearest | random   nearest and random only for comparison
Needs torch and safetensors. Works on the processor, one matrix at a time."""
import argparse, glob, json, os, shutil, time, torch
from safetensors import safe_open
from safetensors.torch import save_file

GRID = {"bf16": (8, 2.0**-120, torch.bfloat16), "fp16": (11, 2.0**-24, torch.float16)}   # significant bits, smallest step, type

def around(y, p, low):
    """The two neighbors of y on the grid."""
    a = y.abs().contiguous(); step = ((a.view(torch.int32) & 0x7F800000).view(torch.float32) * 2.0**(1 - p)).clamp_min(low)
    lo = torch.floor(a / step) * step; hi = torch.where(a == lo, lo, lo + step); neg = y < 0
    return torch.where(neg, -hi, lo), torch.where(neg, -lo, hi)

def factors(g, change, dtype, rounds=20):
    """One factor k for every input column, just big enough that the rounded column carries exactly its share of the change:
    sum(stored * change) = sum(change * change)."""
    save = lambda k: (g + k * change).to(dtype).float(); want = (change * change).double().sum(0); got = lambda k: ((save(k) - g) * change).double().sum(0)
    lo, hi = torch.full((change.shape[1],), 0.25), torch.ones(change.shape[1])
    for _ in range(24):                                    # turn up until enough arrives
        low = got(hi) < want
        if not low.any(): break
        lo, hi = torch.where(low, hi, lo), torch.where(low, 2 * hi, hi)
    for _ in range(rounds):                                # then halve the gap
        k = (lo + hi) / 2; low = got(k) < want; lo, hi = torch.where(low, k, lo), torch.where(low, hi, k)
    return torch.where(want - got(lo) < got(hi) - want, lo, hi)

def fair(g, change, dtype):
    """Turn it up, then round. Of all ways to store a column that let as much of the change arrive, this one has the least noise."""
    return (g + factors(g, change, dtype) * change).to(dtype)

def merge(g, change, rule, name):
    p, low, dtype = GRID[name]
    if rule == "nearest": return (g + change).to(dtype)
    if rule == "random": lo, hi = around(g + change, p, low); return torch.where(torch.rand_like(g) * (hi - lo) < g + change - lo, hi, lo).to(dtype)
    return fair(g, change, dtype)

def lora(folder):
    """name of the weight -> function that returns the change"""
    c = json.load(open(f"{folder}/adapter_config.json")); f = safe_open(f"{folder}/adapter_model.safetensors", "pt"); keys = set(f.keys())
    for bad in ("use_dora", "alpha_pattern", "rank_pattern", "modules_to_save", "fan_in_fan_out"): assert not c.get(bad), f"{bad} isn't supported yet"
    assert all("lora_A" in k or "lora_B" in k for k in keys), "this adapter changes more than plain LoRA matrices"
    scale = c["lora_alpha"] / (c["r"]**0.5 if c.get("use_rslora") else c["r"])
    def change(key):
        """the change that this pair of matrices makes. With volume: every input column of it turned up by its own factor"""
        return lambda g, volume=1.0: f.get_tensor(key.replace("lora_A", "lora_B")).float() @ (f.get_tensor(key).float() * volume) * scale
    return {weight_name(k): change(k) for k in keys if "lora_A" in k}

def weight_name(key): return key.replace("base_model.model.", "").replace(".lora_A.weight", ".weight").replace(".lora_A.default.weight", ".weight")

def louder_copy(folder, out, volume, dtype):
    """The same adapter, with every column of its A matrices turned up by the factor of that column. Same size, same format."""
    with safe_open(f"{folder}/adapter_model.safetensors", "pt") as f: T = {k: f.get_tensor(k) for k in f.keys()}
    T = {k: (t.float() * volume[weight_name(k)]).contiguous() if "lora_A" in k and weight_name(k) in volume else t for k, t in T.items()}
    save_file(T, f"{out}/adapter_model.safetensors", metadata={"format": "pt"}); shutil.copyfile(f"{folder}/adapter_config.json", f"{out}/adapter_config.json")
    open(f"{out}/README.md", "w").write(f"A louder copy of a LoRA, made by fair_merge.py. Merge it the ordinary way into the {dtype} original it was made for, in {dtype}. "
                                        "The small changes then survive the rounding. The merge tool has to round to the nearest number: Unsloth rounds by chance unless UNSLOTH_MERGE_ROUNDING=nearest is set. Don't use it there, without merging, or with another original. It would be too loud.\n")

def full(folder):
    where = {k: f for f in sorted(glob.glob(f"{folder}/*.safetensors")) for k in safe_open(f, "pt").keys()}
    def change(name):
        def get(g):
            with safe_open(where[name], "pt") as h: x = h.get_tensor(name)
            assert x.dtype in (torch.float32, torch.float64), f"{name} is stored in {x.dtype}. The change has already been rounded there"
            return (x.double() - g.double()).float()
        return get
    return {k: change(k) for k in where}

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("base"); a.add_argument("change"); a.add_argument("out"); a.add_argument("--full", action="store_true"); a.add_argument("--as-adapter", action="store_true")
    a.add_argument("--dtype", default="bf16", choices=list(GRID)); a.add_argument("--rule", default="fair", choices=["fair", "nearest", "random"]); a = a.parse_args()
    assert not (a.as_adapter and (a.full or a.rule != "fair")), "--as-adapter needs a LoRA and the fair rule"
    P = full(a.change) if a.full else lora(a.change); todo = set(P); typ = GRID[a.dtype][2]; os.makedirs(a.out, exist_ok=False); t0 = time.time(); volume = {}
    n = 0; wanted = got = usual = noise = loudness = off_grid = numbers = 0.0
    for path in sorted(glob.glob(f"{a.base}/*.safetensors")):
        new = {}
        with safe_open(path, "pt") as f:
            meta = f.metadata()
            for k in f.keys():
                if a.as_adapter and k not in P: continue
                x = f.get_tensor(k)
                if k in P and x.is_floating_point():
                    g = x.float(); off = float((g.to(typ).float() - g).norm() / g.norm()); assert off < 1e-3, f"{k}: the original itself doesn't fit into {a.dtype} (it would change by {off:.1%})"; todo.discard(k); L = P[k](g)
                    if L.any():
                        plain = (g + L).to(typ); column = (L.double()**2).sum(0)
                        if L.ndim != 2 or a.rule == "nearest": x = plain
                        elif a.rule == "random": x = merge(g, L, "random", a.dtype)
                        else:
                            up = factors(g, L, typ); x = (g + up * L).to(typ); loudness += float((up * column).sum())
                            if a.as_adapter: volume[k] = up; off_grid += float(((g + P[k](g, up)).to(typ) != x).sum()); numbers += x.numel()   # what an ordinary tool will store
                        d = x.double() - g.double(); n += 1; wanted += float(column.sum()); got += float((d * L).sum()); noise += float(((d - L)**2).sum()); usual += float(((plain.double() - g) * L).sum())
                new[k] = x.to(typ).contiguous() if x.is_floating_point() else x
        if not a.as_adapter: save_file(new, f"{a.out}/{os.path.basename(path)}", metadata=meta)
        print(f"{os.path.basename(path)} done, {time.time()-t0:.0f}s", flush=True)
    assert not todo, f"not found in the original: {sorted(todo)[:3]}"
    if a.as_adapter: louder_copy(a.change, a.out, volume, a.dtype)
    else:
        for f in os.listdir(a.base):
            if f.endswith((".json", ".model", ".txt", ".jinja", ".tiktoken")): shutil.copyfile(f"{a.base}/{f}", f"{a.out}/{f}")
        c = json.load(open(f"{a.out}/config.json")); c.pop("torch_dtype", None); c["dtype"] = str(typ).split(".")[1]; json.dump(c, open(f"{a.out}/config.json", "w"), indent=2)
    print(f"{n} matrices changed with the rule '{a.rule}' in {a.dtype}. An ordinary merge would keep {usual/wanted:.1%} of the change.")
    print(f"This one carries {got/wanted:.1%} of it, with {noise/wanted:.2f} times its energy as noise" + (f", and turned it up {loudness/wanted:.2f} times on average." if a.rule == "fair" else "."))
    if a.as_adapter: print(f"Merged the ordinary way, the louder copy gives the same file except for {off_grid/numbers*1e6:.1f} numbers in a million.")

if __name__ == "__main__": main()
