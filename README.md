# fair-merge

**Merge a LoRA into a 16-bit model without losing the training.** No data, no settings, same file size.

Gentle training (reward training, preference training, small learning rates) changes most weights by less than half a step of the bf16 format. An ordinary merge rounds each of these changes back to zero. We counted this in 60 public adapters made with reward or preference training: in an ordinary bf16 merge, 33 of them lose more than a tenth of their change, and 10 lose more than four fifths of it. It isn't only a problem of small models: [Sandha et al., 2026](https://arxiv.org/abs/2611.32064) trained a model with 120 billion weights, and after an ordinary merge it scored 63.5 on a coding benchmark, no better than the original with 63.3.

**Not sure if this concerns you? [Test your adapter in the browser](https://edgaruribe369.github.io/weight-lab/check/).** It takes about 15 seconds and needs no login.

Rounding by coin flip saves the change on average, but it shakes every weight. This tool does something else. **It turns the change up a little before rounding, with one factor per input column, just far enough that 100% of it arrives.** Among all ways to store the column on the 16-bit grid that let this much arrive, it's the one with the least noise. The [proof](docs/PROOF.md) is short and holds for any number format.

## Use it

```
pip install torch safetensors
python fair_merge.py BASE ADAPTER OUT
```

`BASE` and `ADAPTER` are folders in Hugging Face format, `OUT` is a new folder. `--dtype fp16` writes fp16 instead of bf16. `--full` takes a whole fine-tuned model saved in 32 bits instead of a LoRA. It runs on the processor, one matrix at a time.

### Or keep your own merge tool

```
python fair_merge.py BASE ADAPTER OUT --as-adapter
```

This writes no model, only a **louder copy** of the adapter: an ordinary LoRA file of the same size and rank, in which every input column is already turned up by its own factor. Any tool that merges LoRAs the ordinary way, rounding every weight to the nearest number, then produces the fair merge without knowing about it. We checked this with PEFT 0.20.0 on the practice model: `merge_and_unload()` gave the same bf16 file as this program, except for 35 numbers in a million. (With `safe_merge=True` it's 1,353 in a million, because PEFT then rounds the change itself first.)

The louder copy is made for one original and one format, and only for merging. Used without merging, it's too loud.

**Look up how your tool rounds.** Some tools round by coin flip. That already keeps the training on average, so a louder copy merged there comes out too strong. Unsloth has rounded this way for `merged_16bit` since [November 17, 2026](https://github.com/unslothai/unsloth-zoo/pull/2578): give it the original adapter, or set `UNSLOTH_MERGE_ROUNDING=nearest` for the louder copy. ComfyUI has done it for merges into FP8 since [August 2024](https://github.com/Comfy-Org/ComfyUI/commit/bb222ceddb232aafafa99cd4dec38b3719c29d7d).

### Check it

Compare on your own model, against the true fine-tune in 32 bits:

```
pip install transformers huggingface_hub
python compare.py BASE ADAPTER
```

## The whole idea in a dozen lines

```python
def fair_merge(g, L, dtype):              # g: original weights, L: wanted change
    want = (L * L).sum(0)                 # what has to arrive, per column
    save = lambda k: (g + k * L).to(dtype).float()
    got  = lambda k: ((save(k) - g) * L).sum(0)
    lo, hi = torch.full_like(want, .25), torch.ones_like(want)
    while (got(hi) < want).any():         # turn up until it's enough
        hi = torch.where(got(hi) < want, 2 * hi, hi)
    for _ in range(20):                   # then halve the gap
        k = (lo + hi) / 2;  low = got(k) < want
        lo, hi = torch.where(low, k, lo), torch.where(low, hi, k)
    near = want - got(lo) < got(hi) - want    # take the end that is closer to 100%
    return torch.where(near, save(lo), save(hi)).to(dtype)
```

## Results

Practice model (Qwen3-0.6B with a small reward-trained LoRA, 96 texts): the usual bf16 merge shows 38% of the training, the fair merge 100.5%. Its distance from the true fine-tune is 11 times smaller than with the usual merge.

**The exam is finished: 18 of 18 models.** The marks were fixed before the first one was opened ([exam/MARKS.md](exam/MARKS.md)). The main mark was reached, two of the four others were missed:

| mark | asked | came out | |
|---|---|---|---|
| **main** | bf16: at most 2/3 as far from the true fine-tune as coin flips for 10 of the 12 gentle ones, and at most 2/3 as far as the usual merge for 5 of the 6 gentlest | 11 of 12, and 6 of 6 | **reached** |
| 2 | bf16: 95% to 105% of the training shows for 10 of the 12 gentle ones | 11 of 12 | reached |
| 3 | fp16: at most 1.1 times as far as the usual fp16 merge for 17 of 18, and at most half as far for 4 of the 5 gentlest | 17 of 18, but only 3 of 5 | **missed** |
| 4 | bf16: at most 1.1 times as far as the usual merge for 16 of 18, and never more than 1.25 times | 17 of 18, but one is 1.52 times as far | **missed** |
| 5 | noise in the weights at most 0.4 times that of coin flips in 95% of the matrices | 1,743 of 1,743 | reached |

How to read it: the numbers in the middle are distances from the true fine-tune (KL divergence of the predictions, everything computed in 32 bits). 100 would be the untrained original, 0 the true fine-tune. Coin flips are the mean of three tries. This says nothing about how good the adapters are, only how well a merge keeps them.

*Gentle training:*

| adapter | size in steps | bf16 usual | bf16 coin flips | **bf16 fair** | fp16 usual | fp16 fair | training that shows, usual | training that shows, fair |
|---|---|---|---|---|---|---|---|---|
| Hooshaai | 0.0003 | 91 | 1449 | **44** | 31 | 0.00 | 7% | 78% |
| kaiser0004 | 0.030 | 34 | 24 | **6.7** | 2.1 | 0.87 | 44% | 102% |
| bimal2004 | 0.039 | 19 | 16 | **4.6** | 0.85 | 0.40 | 62% | 103% |
| uygarkurt | 0.099 | 21 | 3.9 | **1.2** | 0.11 | 0.07 | 57% | 104% |
| usama10 | 0.098 | 7.9 | 1.7 | **0.67** | 0.05 | 0.05 | 74% | 102% |
| NeelContractor | 0.115 | 11 | 4.5 | **2.0** | 0.17 | 0.16 | 70% | 95% |
| mariklolik228 | 0.188 | 2.6 | 0.45 | **0.27** | 0.01 | 0.01 | 85% | 101% |
| Santhosh-14146 | 0.209 | 7.5 | 24 | **11** | 0.36 | 0.34 | 85% | 97% |
| ArmedHipster | 0.219 | 7.6 | 0.59 | **0.41** | 0.00 | 0.01 | 75% | 101% |
| khadija123it | 0.208 | 3.6 | 2.6 | **0.71** | 0.03 | 0.03 | 83% | 98% |
| mario-rc | 0.322 | 1.5 | 1.6 | **0.77** | 0.02 | 0.02 | 92% | 100% |
| tenediosI | 0.445 | 0.91 | 1.7 | **0.76** | 0.02 | 0.02 | 96% | 100% |

*Stronger training:*

| adapter | size in steps | bf16 usual | bf16 coin flips | **bf16 fair** | fp16 usual | fp16 fair | training that shows, usual | training that shows, fair |
|---|---|---|---|---|---|---|---|---|
| makireddyvighnesh | 0.681 | 0.07 | 0.11 | **0.05** | 0.00 | 0.00 | 99% | 100% |
| abdoul-A | 0.533 | 0.10 | 0.12 | **0.06** | 0.00 | 0.00 | 98% | 100% |
| vika11222 | 0.765 | 0.28 | 0.28 | **0.24** | 0.00 | 0.00 | 98% | 99% |
| tharunrega | 1.509 | 0.02 | 0.04 | **0.02** | 0.00 | 0.00 | 100% | 100% |
| ebisen1444 | 1.648 | 0.03 | 0.05 | **0.03** | 0.00 | 0.00 | 100% | 100% |
| mikan-research | 3.030 | 0.04 | 0.06 | **0.04** | 0.00 | 0.00 | 100% | 100% |

(Hooshaai's training is so gentle that the original and the fine-tune are almost the same model. Those numbers are close to the limit of what we can measure.) On 3 of the 18 (Santhosh-14146, tharunrega, mikan-research) the ordinary bf16 merge ended closer to the true fine-tune than the fair one: more of the training shows with the fair merge, but its extra noise costs more than that is worth.

### A large model with experts: the main mark was missed

We repeated the test on Qwen4-35B-A3B (114 GB, 256 experts per layer) with five adapters and its own marks ([exam/qwen4/MARKS.md](exam/qwen4/MARKS.md)). The fair merge was closer to the true fine-tune than the usual one for all five, but only by 3% to 38%. We had asked for at least a third for three of the four gentle ones. Against coin flips it was closer for three and farther for two.

| adapter | the usual merge keeps | bf16 usual | bf16 coin flips | **bf16 fair** | fp16 usual | training that shows, usual | training that shows, fair |
|---|---|---|---|---|---|---|---|
| AtomicChat | 60% | 38.7 | 24.3 | **23.8** | 2.0 | 62% | 81% |
| harness-hub | 71% | 62.0 | 58.9 | **52.4** | 26.3 | 63% | 72% |
| yanauto | 49% | 72.4 | 60.2 | **62.0** | 36.3 | 54% | 72% |
| habnix | 94% | 4.4 | 2.7 | **3.2** | 1.0 | 94% | 98% |
| dymoo (control) | 99% | 6.4 | 6.5 | **6.2** | 3.0 | 96% | 96% |

In the weights, everything arrives as the theory says. But such a model picks 8 of 256 experts for every word in every layer, and a hair's difference changes some of these picks. The picks then change the next layer, and so on. In the end, less noise in the weights hardly shows in the distance.

### Why one factor per column?

People have turned LoRAs up by hand for years, with one factor for the whole model. We computed that factor so that exactly 100% of the change arrives in the weights, and it overshoots badly. Distances from the true fine-tune as above, with the share of the training that shows in brackets, for two practice models:

| adapter | usual merge | one factor for the model | one per matrix | **one per column** | best single factor, picked with hindsight |
|---|---|---|---|---|---|
| ryosuke-kawashima-career | 41 (38%) | 327 (271%) | 288 (259%) | **3.5 (101%)** | 9.6 (86%) |
| phh | 0.38 (97%) | 3.9 (119%) | 3.0 (116%) | **0.22 (101%)** | 0.38 (97%) |

The reason: big inputs tend to meet small weights, and small weights have the finest steps. So a common factor puts too much of the change exactly where the model feels it most. Measured on real inputs of the first model, the middle matrix feels 189% of the change with one factor per matrix, and 99.7% with one per column. We then tested it on twelve other models, with four marks written down beforehand ([exam/COLUMN_MARKS.md](exam/COLUMN_MARKS.md), numbers in [exam/columns.csv](exam/columns.csv)). **Three were met and one was missed:**

- One factor per column ended at most half as far from the true fine-tune as one factor per matrix in 11 of 12 models, and at most half as far as one factor for the whole model in 11 of 12 (we had asked for 10).
- It was at least a tenth closer than the best single factor picked with hindsight in 11 of 12 (asked: 8). The exception, both times, is Santhosh-14146, where the ordinary merge did best.
- Extra factors for the rows hardly help: in 11 of 12 models they don't bring another tenth (asked: 9).
- **Missed: our reason.** We had written that one factor per matrix makes the middle matrix feel more than 110% of the change in at least 10 of 12 models. It was 7. So the column matters, but the reason above explains only a part of it.

## Do I need it? One number tells you

Let **s** be the share of the change that an ordinary merge keeps. `fair_merge.py` prints it. For small changes in any floating-point format, everything else follows from it:

| | formula | keeps 50% | 25% | 10% | 1% |
|---|---|---|---|---|---|
| how far to turn up | 1/√s | 1.4× | 2× | 3.2× | 10× |
| noise of the fair merge | (4/3)/√s − 1 | 0.9 | 1.7 | 3.2 | 12 |
| noise with coin flips | 2.08/s − 1 | 3.2 | 7.3 | 20 | 207 |

The noise is measured in units of the training itself, so 1 means as much noise as training. There's no fitted number in these formulas ([derivation](docs/PROOF.md)). On 2,392 matrices of public adapters in bf16 and fp16 that keep 3% to 80%, what the fair merge stored was within 15% of the formula in 98% of them. For Qwen4-35B-A3B we fixed a mark beforehand (90% of the matrices within 15%), and it was 283 of 284.

The formulas also say that the change stored by an ordinary merge points in the right direction with a cosine of ¾ of its relative length. That can be checked in the tables of [Sandha et al., 2026](https://arxiv.org/abs/2611.32064) for their model with 120 billion weights: relative length 0.341 in bf16, so the cosine should be 0.256. They report 0.26.

And no other merge can do better: whoever lets the whole change arrive in every column, without knowing the inputs, gets at least the noise in the second line. If that's too much, take a finer format or keep the adapter separate.

Rule of thumb: if your changes are bigger than a whole step, an ordinary merge is fine. You can compare with `--rule nearest`.

## What it can't do

- **fp16 is a strong, simple rival.** Its steps are eight times finer than those of bf16, in a file of the same size. An ordinary fp16 merge came closer than a fair bf16 merge on 18 of 18 exam models, and a fair fp16 merge beat the ordinary one on 9 of 18. So use `--dtype fp16` if your model runs well in fp16. The fair merge is for when the file has to be bf16, or when you want the most out of fp16. And never convert an fp16 file to bf16 afterward, because that would round the small changes away after all.
- **One merge, not thousands.** If you merge into the same file again and again, use random rounding or keep 32-bit weights.
- **Quiet outputs get less.** The rule is right for every input column, not for every output row. In one real matrix (uygarkurt, a feed-forward matrix in the middle of the model), the fifth of the rows with the smallest changes got 68% of its share and the loudest fifth 120%. A version with factors for rows *and* columns gave every fifth 100%, with 7% more noise. But on both practice models it ended farther from the true fine-tune than the simple rule, so we left it out ([docs/PROOF.md](docs/PROOF.md) has the math).
- **Later shrinking.** Changes that sit in tiny weights can vanish when somebody makes a 4-bit file out of the merged model ([Yuan and Yuan, 2026](https://arxiv.org/abs/2611.38614)). With an ordinary kind of 4-bit file (one scale per 64 numbers, scales of the original) this didn't happen in our exam: of the change, the ordinary merge had 7% to 97% left, coin flips 97% to 97%, the fair merge 97% to 105% (lowest and highest of 17 models, without Hooshaai). Other 4-bit formats may behave differently.
- **Models with experts.** On Qwen4-35B-A3B the gain is small (see above).
- Plain LoRA only for now (no DoRA, no extra trained layers). Tested on 18 small models (0.5 to 1.7 billion weights) and on Qwen4-35B-A3B.

## What was known before

- **Turning a change up so that it survives rounding.** People who run 8-bit picture models have raised the strength of their LoRAs by eye since 2023 ([example](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14031)). [Sandha et al., 2026](https://arxiv.org/abs/2611.32064) measured that FP8 needs a factor of about 4 to move as far as bf16 (the formulas above say why: four bits fewer keep 16 times less, and √16 = 4), and [Boer Abitante et al., 2026](https://arxiv.org/abs/2602.13151) turn a LoRA up so that unlearning survives 4-bit rounding. All of them use one factor for the whole model, found by trying. Here every input column gets its own, computed from the weights and the change.
- The proof is a classic argument (a Lagrange multiplier, [Everett, 1963](https://doi.org/10.1287/opre.11.3.399)). Close relatives exist for images ([Bonnet et al., 2020](https://hal.science/hal-02553006v2)) and for vector search ([Gao et al., 2024](https://arxiv.org/abs/2409.09913)).
- That bf16 swallows gentle training, and that rounding by coin flip brings it back on average: [Gao and Gao, 2026](https://arxiv.org/abs/2610.41073), and [Unsloth](https://github.com/unslothai/unsloth-zoo/pull/2578), which rounds this way when merging.
- That the surviving part of a small update grows with the square of its size: derived by [An et al., 2026](https://arxiv.org/abs/2605.04418) for normal weights and one common threshold. We found nobody who gives the constants of the real grid, the noise or the right volume.
- That coin flips have the least noise among all rules that are right on average for *every single number*: [White and Singal, 2026](https://arxiv.org/abs/2606.00289). Ours is right for every column instead. That's why it can be quieter.
- A related puzzle for equal steps, with a fixed number of moves per output row, during training: DUET, [Kim and Yun, 2026](https://arxiv.org/abs/2612.18371).
- That strong inputs tend to meet small weights: SINQ, [Müller et al., 2025](https://arxiv.org/abs/2509.22944). [Salmani et al., 2026](https://arxiv.org/abs/2610.13767) report the opposite for one model.

What we haven't found anywhere is one computed factor per column, or a louder copy of a finished adapter. If you know an earlier source, please open an issue, and we'll name it here.

## Files

| | |
|---|---|
| `fair_merge.py` | the tool |
| `compare.py` | how close does each way of merging come on your model? |
| `docs/PROOF.md` | the theorems and the law of the one number |
| `tests/test_fair_merge.py` | tests without a download, one of them tries out all choices for small columns |
| `exam/` | the marks we set beforehand, the 18 adapters, the program (a copy for reading, it needs other files of our lab), the results. The same for Qwen4 in `exam/qwen4/` |

In the exam's program and results, the rule is called `loud`. What is called `fair` there is an older, noisier version.

## Who made this

Edgar Uribe, independent researcher. Part of [weight-lab](https://edgaruribe369.github.io/weight-lab/). The [paper](paper/Turn-It-Up-Then-Round.pdf) is a working draft. **Nobody outside has reviewed this yet**, so please try to break it, and open an issue when you do.

## License

Programs: [Apache License 2.0](LICENSE). Texts, figures, papers and result files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

In short: use it, change it and build on it, also commercially. Just keep the name and a link to this page.
