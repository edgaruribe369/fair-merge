> Copied word for word from our lab log. There it was committed on December 22, 2026 at 10:51:21 Pacific time (the time inside the text is a minute late), before the first of the 18 models ran at 10:53:28. The first public copy was uploaded while the exam was running, after four of the 18. File names in the text belong to the lab.

# Rule 56: turn it up, then round (the fair merge)
First draft 22 December 2026, 10:33 (kept as 56_draft_1033.md, never used). This version: 10:52, after practice with ONE adapter (ryosuke-kawashima-career/qwen3-0.6b-grpo-gsm8k on Qwen3-0.6B) and made-up matrices. None of the 18 adapters in 56_list.json was given to the fair merge. Known about them from rule 50: three matrices each, how much nearest and random rounding keep there. The behavior of none of them was looked at.

Question. A model is stored on the grid of a 16-bit format, and a small patch L (a LoRA, or any other fine-tune minus its original) has to be added. Nearest rounding swallows small changes. Random rounding is right on average, but noisy. Is there a rule that is right on average and quiet?

The rule (`loud` in fair_exam.py): x = nearest(g + k_j * L), one factor k_j per input column, found by halving, so that the column carries exactly its share along the patch: sum_i (x_ij - g_ij) L_ij = sum_i L_ij^2. No data, no random numbers, no setting to choose, same file size.
Theorem (any grid, even a different one for each number): among all ways to store the column on the grid with that property, this one has the least sum (x - g - L)^2. Proof: with d = x - g, both sum (d - L)^2 and sum (d - kL)^2 equal sum d^2 plus a constant, because sum d*L is fixed. So they have the same winner, and the winner of the second is nearest rounding of g + kL, number by number. It holds in every column, so the error on inputs with uncorrelated entries is least for every strength of the inputs at once.

How it came about. Version 1 (one factor per matrix) and version 2 (fair by size, whole matrix) delivered 171 to 175% of the behavior: big inputs meet small weights, and small weights have the finest steps. Version 3 (classes of 128 per column, "fair" below) was right. Version 4 is this rule. It is simpler, and its noise is a quarter lower.

Practice, distance from the true fine-tune (KL, 32-bit arithmetic) and behavior kept, on 96 texts (48 passages and 48 conversations, the same texts as in the exam):
original 3.9e-5, 0% | bf16 nearest 1.58e-5, 38% | bf16 random 5.3e-6, 100% | **bf16 loud 1.38e-6, 100.5%** | bf16 fair 1.62e-6, 99.5% | bf16 shift 1.58e-6, 92% | bf16 root 3.1e-6, 116% | fp16 nearest 2.05e-6, 79% | fp16 random 4.8e-7, 100% | **fp16 loud 2.4e-7, 100%** | fp16 fair 2.6e-7, 100%.

Files. **Group G (gentle)**: 12 adapters on models with 0.5 to 1.5 billion weights that kept less than 90% in rule 50 (all such small models of that rule except one adapter that belongs to a picture model). **Group S (strong)**: 6 adapters that kept 90% or more. "Size" is the size of the changes in steps of bf16 (root mean square), in the middle matrix.
Ways to store: bf16 nearest (what PEFT does), bf16 random (what Unsloth does since November; mean of three seeds), bf16 loud. For information: bf16 fair (version 3), bf16 shift (|change| + mu per column, the least-squares rule for a fixed total, proposed by our literature search as the strongest rival), bf16 root (a closed formula), and nearest, random, loud and fair in fp16.

Marks:
- **F1 (main)**: the KL of bf16 loud is at most 2/3 of that of bf16 random in at least 10 of the 12 in group G, AND at most 2/3 of that of bf16 nearest in at least 5 of the 6 gentlest (Hooshaai, kaiser0004, bimal2004, uygarkurt, usama10, NeelContractor).
- F2: group G: bf16 loud keeps between 95% and 105% of the behavior in at least 10 of 12.
- F3: fp16 loud is at most 1.1 times as far away as fp16 nearest in at least 17 of 18, and at most half as far in at least 4 of the 5 gentlest (the six above without NeelContractor).
- F4 (no harm): bf16 loud is at most 1.1 times as far away as bf16 nearest in at least 16 of 18, and never more than 1.25 times.
- F5 (the theorem on real weights): the noise energy of bf16 loud is at most 0.4 times that of bf16 random in at least 95% of all matrices with a size below 0.3 steps.
Reported without a mark: bf16 loud against fp16 nearest (I expect that bf16 loud wins only for the gentlest patches, below about 0.03 steps), loud against fair and shift, 95% ranges over the texts, seconds per model, and how much of the patch is left if somebody makes a 4-bit file out of the merged one (2611.38614 warns that changes in near-zero weights vanish there).
Guess: F1 75%, F2 75%, F3 75%, F4 70%, F5 90%.
What would count against us: if KL(random) / KL(loud) stays near 1, the noise that we save doesn't matter for the behavior, and random rounding is good enough for everybody.

Program: 56_fair_exam.py (frozen copy of fair_exam.py), `judge BASE ADAPTER` for each pair, then `report rules/56_list.json`.
