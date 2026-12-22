# fair-merge

**Merge a LoRA into a 16-bit model without losing the training.** No data, no settings, same file size.

Gentle training (reward training, preference training, small learning rates) changes most weights by less than half a step of the bf16 format. An ordinary merge rounds each of these changes back to zero. We counted this in 60 public adapters made with reward or preference training: in an ordinary bf16 merge, 33 of them lose more than a tenth of their change, and 10 lose more than four fifths of it.

**Not sure if this concerns you? [Test your adapter in the browser](https://edgaruribe369.github.io/weight-lab/check/).** It takes about 15 seconds and needs no login.

Rounding by coin flip saves the change on average, but it shakes every weight. This tool does something else. **It turns the change up a little before rounding, with one factor per input column, just far enough that 100% of it arrives.** Among all ways to store the column on the 16-bit grid that let this much arrive, it's the one with the least noise. The [proof](docs/PROOF.md) is short and holds for any number format.

## Use it

```
pip install torch safetensors
python fair_merge.py BASE ADAPTER OUT
```

`BASE` and `ADAPTER` are folders in Hugging Face format, `OUT` is a new folder. `--dtype fp16` writes fp16 instead of bf16. `--full` takes a whole fine-tuned model saved in 32 bits instead of a LoRA. It runs on the processor, one matrix at a time.

Then check it on your own model, against the true fine-tune in 32 bits:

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

**The exam is still running: 9 of 18 models are done.** The marks were fixed before the first one was opened ([exam/MARKS.md](exam/MARKS.md)). This table grows, and misses will stay in it.

How to read it: the numbers in the middle are distances from the true fine-tune (KL divergence of the predictions, everything computed in 32 bits). 100 would be the untrained original, 0 the true fine-tune. Coin flips are the mean of three tries. This says nothing about how good the adapters are, only how well a merge keeps them.

*Gentle training:*

| adapter | size in steps | bf16 usual | bf16 coin flips | **bf16 fair** | fp16 usual | fp16 fair | training that shows, usual | training that shows, fair |
|---|---|---|---|---|---|---|---|---|
| Hooshaai | 0.000 | 91 | 1449 | **44** | 31 | 0.00 | 7% | 78% |
| kaiser0004 | 0.030 | 34 | 24 | **6.7** | 2.1 | 0.87 | 44% | 102% |
| bimal2004 | 0.039 | 19 | 16 | **4.6** | 0.85 | 0.40 | 62% | 103% |
| uygarkurt | 0.099 | 21 | 3.9 | **1.2** | 0.11 | 0.07 | 57% | 104% |
| usama10 | 0.098 | 7.9 | 1.7 | **0.67** | 0.05 | 0.05 | 74% | 102% |
| NeelContractor | 0.115 | 11 | 4.5 | **2.0** | 0.17 | 0.16 | 70% | 95% |
| mariklolik228 | 0.188 | 2.6 | 0.45 | **0.27** | 0.01 | 0.01 | 85% | 101% |
| Santhosh-14146 | 0.209 | 7.5 | 24 | **11** | 0.36 | 0.34 | 85% | 97% |
| ArmedHipster | 0.219 | 7.6 | 0.59 | **0.41** | 0.00 | 0.01 | 75% | 101% |

(Hooshaai's training is so gentle that the original and the fine-tune are almost the same model. Those numbers are close to the limit of what we can measure.) On 1 of the 9 (Santhosh-14146) the ordinary bf16 merge ended closer to the true fine-tune than the fair one: more of the training shows with the fair merge, but its extra noise costs more than that is worth.

### Why one factor per column?

People have turned LoRAs up by hand for years, with one factor for the whole model. We computed that factor so that exactly 100% of the change arrives in the weights, and it overshoots badly. Distances from the true fine-tune as above, with the share of the training that shows in brackets, for two practice models:

| adapter | usual merge | one factor for the model | one per matrix | **one per column** | best single factor, picked with hindsight |
|---|---|---|---|---|---|
| ryosuke-kawashima-career | 41 (38%) | 327 (271%) | 288 (259%) | **3.5 (101%)** | 9.6 (86%) |
| phh | 0.38 (97%) | 3.9 (119%) | 3.0 (116%) | **0.22 (101%)** | 0.38 (97%) |

The reason: big inputs tend to meet small weights, and small weights have the finest steps. So a common factor puts too much of the change exactly where the model feels it most. Measured on real inputs of the first model, the middle matrix feels 189% of the change with one factor per matrix, and 99.7% with one per column. An exam with twelve more models is set up ([exam/COLUMN_MARKS.md](exam/COLUMN_MARKS.md)).

## Do I need it?

Simulated with normal weights and normal changes. The noise is measured in units of the training itself, so 1 means as much noise as training.

| typical change, in steps of bf16 | the usual merge lets arrive | noise with coin flips | noise with the fair merge |
|---|---|---|---|
| 0.003 | 1% | 206 | 12 |
| 0.01 | 3% | 61 | 6.3 |
| 0.03 | 10% | 20 | 3.3 |
| 0.1 | 32% | 5.3 | 1.4 |
| 0.3 | 75% | 1.3 | 0.50 |
| 1 | 99% | 0.16 | 0.08 |

Rule of thumb: if your changes are bigger than a whole step, an ordinary merge is fine. `fair_merge.py` prints how much arrived and how much noise came along. You can compare with `--rule nearest`.

## What it can't do

- **fp16 is a strong, simple rival.** Its steps are eight times finer than those of bf16, in a file of the same size. So far, an ordinary fp16 merge comes closer than a fair bf16 merge on 9 of 9 exam models, and a fair fp16 merge beats the ordinary one on 6 of 9. So use `--dtype fp16` if your model runs well in fp16. The fair merge is for when the file has to be bf16, or when you want the most out of fp16. And never convert an fp16 file to bf16 afterward, because that would round the small changes away after all.
- **One merge, not thousands.** If you merge into the same file again and again, use random rounding or keep 32-bit weights.
- **Quiet outputs get less.** The rule is right for every input column, not for every output row. In one real matrix (uygarkurt, a feed-forward matrix in the middle of the model), the fifth of the rows with the smallest changes got 68% of its share and the loudest fifth 120%. A version with factors for rows *and* columns gave every fifth 100%, with 7% more noise. But on both practice models it ended farther from the true fine-tune than the simple rule, so we left it out ([docs/PROOF.md](docs/PROOF.md) has the math).
- **Later shrinking.** Changes that sit in tiny weights can vanish when somebody makes a 4-bit file out of the merged model ([Yuan and Yuan, 2026](https://arxiv.org/abs/2611.38614)). We measure this in the exam and will report it here.
- Plain LoRA only for now (no DoRA, no extra trained layers). Tested on small models so far (0.5 to 1.5 billion weights).

## What was known before

- **Turning a change up so that it survives rounding.** People who run 8-bit picture models have raised the strength of their LoRAs by eye since 2023 ([example](https://github.com/AUTOMATIC1111/stable-diffusion-webui/pull/14031)). [Sandha et al., 2026](https://arxiv.org/abs/2611.32064) measured that FP8 needs a factor of about 4 to move as far as bf16, and [Boer Abitante et al., 2026](https://arxiv.org/abs/2602.13151) turn a LoRA up so that unlearning survives 4-bit rounding. All of them use one factor for the whole model, found by trying. Here every input column gets its own, computed from the weights and the change.
- The proof is a classic argument (a Lagrange multiplier, [Everett, 1963](https://doi.org/10.1287/opre.11.3.399)). Close relatives exist for images ([Bonnet et al., 2020](https://hal.science/hal-02553006v2)) and for vector search ([Gao et al., 2024](https://arxiv.org/abs/2409.09913)).
- That bf16 swallows gentle training, and that rounding by coin flip brings it back on average: [Gao and Gao, 2026](https://arxiv.org/abs/2610.41073), and [Unsloth](https://github.com/unslothai/unsloth-zoo/pull/2578), which rounds this way when merging.
- That coin flips have the least noise among all rules that are right on average for *every single number*: [White and Singal, 2026](https://arxiv.org/abs/2606.00289). Ours is right for every column instead. That's why it can be quieter.
- A related puzzle for equal steps, with a fixed number of moves per output row, during training: DUET, [Kim and Yun, 2026](https://arxiv.org/abs/2612.18371).
- That strong inputs tend to meet small weights: SINQ, [Müller et al., 2025](https://arxiv.org/abs/2509.22944). [Salmani et al., 2026](https://arxiv.org/abs/2610.13767) report the opposite for one model.

What we haven't found anywhere is one computed factor per column. If you know an earlier source, please open an issue, and we'll name it here.

## Files

| | |
|---|---|
| `fair_merge.py` | the tool |
| `compare.py` | how close does each way of merging come on your model? |
| `docs/PROOF.md` | the two theorems |
| `tests/test_fair_merge.py` | tests without a download, one of them tries out all choices for small columns |
| `exam/` | the marks we set beforehand, the 18 adapters, the program (a copy for reading, it needs other files of our lab), the results |

In the exam's program and results, the rule is called `loud`. What is called `fair` there is an older, noisier version.

## Who made this

Edgar Uribe, independent researcher. Part of [weight-lab](https://edgaruribe369.github.io/weight-lab/). A paper is in the works. **Nobody outside has reviewed this yet**, so please try to break it, and open an issue when you do.

## License

Programs: [Apache License 2.0](LICENSE). Texts, figures, papers and result files: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

In short: use it, change it and build on it, also commercially. Just keep the name and a link to this page.
