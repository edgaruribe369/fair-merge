> Copied word for word from our lab log, committed on December 22, 2026 at 11:55:24 Pacific time, before the first of the twelve models ran. File names in the text belong to the lab.

# Rule 59: does the factor have to belong to a column?
Written 22 December 2026, right before the commit (the commit has the exact time). Program: 59_fair_col.py (3c6820c39a6a), uses 59_fair_more.py and 56_fair_exam.py.

Question. "Turn it up, then round" (rule 56) uses one factor per input column. People have turned up LoRAs by hand for years, with one factor for the whole model. Is the column really what matters, or would one factor per matrix or per model do just as well, if somebody computed it properly?
All ways below let 100% of the change arrive in the weights: **file** (one factor for the whole model), **matrix** (one per matrix), **loud** (one per input column), **both** (factors for rows and columns). In addition **by hand**: one factor for the whole model from a list (1.25 to 32), and the ordinary merge. The best of them is picked afterward by its distance from the true fine-tune, so by somebody who knows the answer. That's the best that turning one knob can do.
Reason to expect a difference (papers/notes/theory_fair.md): big inputs tend to meet small weights, and small weights have fine steps. A factor for the whole matrix therefore sends too much of the change into the columns with the big inputs. Measured as the **felt share**: on real inputs h of a matrix, <Dh, Lh> / <Lh, Lh>, with L = the wanted change and D = what was stored.

Practice (two adapters on Qwen3-0.6B; distance in % of the distance of the original, behavior in brackets):
| | ordinary | file | matrix | loud | both | best by hand | felt: matrix, loud |
|---|---|---|---|---|---|---|---|
| ryosuke-kawashima-career, size 0.015 | 40.6 (38%) | 327 (271%) | 288 (259%) | 3.5 (100.5%) | 5.4 (93%) | x1.75: 9.6 (86%) | 189%, 99.7% |
| phh TLDR, size 0.214 | 0.38 (97%) | 3.9 (119%) | 3.0 (116%) | 0.22 (100.5%) | 0.61 (95%) | ordinary: 0.38 | 115%, 99.9% |

Exam: the 12 adapters of group G ("gentle") in 56_list.json. What is known about them: rule 56 has been run on 8 of them (ordinary, loud, random and others). On one of them (Santhosh-14146) the ordinary merge came closer than loud, so mark C2 can't reach 12 of 12. File, matrix, both, by hand and the felt share have not been computed for any of the 12.
Same 96 texts, same arithmetic as in rule 56, bf16 only.

Marks:
- **C1 (main)**: loud is at most half as far from the true fine-tune as **matrix** in at least 10 of 12, and at most half as far as **file** in at least 10 of 12.
- C2: loud is at least a tenth closer than the **best by hand** in at least 8 of 12.
- C3 (the reason): in the middle matrix, the felt share of **matrix** is at least 110% in at least 10 of 12 models, and that of loud lies between 95% and 105% in at least 11 of 12.
- C4: **both** isn't even a tenth closer than loud in at least 9 of 12 (so the simple rule is enough).
Guess: C1 85%, C2 65%, C3 75%, C4 75%.
What would count against us: if **matrix** comes as close as loud, the columns are decoration. If **best by hand** wins, a knob and a bit of trying are good enough.
