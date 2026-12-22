> Copied word for word from our lab log, committed on December 22, 2026 at 12:52:20 Pacific time, before the first run on the whole model. File names and rule numbers in the text belong to the lab. Rule 56 is the exam with 18 small models.

# Rule 62: turn it up, then round, on the whole Qwen4
Written 22 December 2026, before any of the five trainings has run in the whole model (the commit has the exact time).

Question. In small models without experts, merging with one factor per input column brings gentle training back at the same file size (rule 56, still running). Does it also work in Qwen4-35B-A3B, a model with 256 experts per layer? There a tiny change can make the router pick other experts, and then the answers differ even if the merge was nearly perfect (rule 34: the original differs from itself in 4.0% of the next words when a few small sums are done in 16 instead of 32 bits). That noise could hide our gain. We don't know.

## The five trainings, chosen by a rule and not by result
From the list of rule 61: group "reward or preference", sorted by downloads, one per author, plain LoRA, all matrices found by name, no expert matrix changed. **Gentle:** the first four that lose more than a tenth in an ordinary bf16 merge. **Strong (control):** the first one that keeps at least 95%.
- AtomicChat/Qwen4-35B-A3B-Pi-LoRA (60% arrives, changes only the last layer)
- harness-hub/Qwen4-35B-A3B-pi-adapted (71%)
- yanauto/Qwen4-35B-A3B-Tenon (36%)
- habnix/Qwen4-35B-A3B-Austrian-German-Fix-LoRA (88%)
- dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA (99%, control)

The shares in brackets come from two layers of each file (rule 61). Nothing else about them has been measured.

## What is compared
All in 32-bit arithmetic, on the original of Qwen (114 GB, read layer by layer):
- truth: original plus change, not rounded
- usual: rounded to bf16, as every tool does
- coin: up or down by chance, right on average
- **loud: one factor per input column, so that 100% arrives, then the usual rounding (our method, exactly as in rule 56)**
- fp16: the usual merge, but stored in fp16 (same size, steps 8 times finer)

52 passages of 240 pieces (the first half of rule 34's texts). Distance = KL from the truth, in % of the distance of the untouched original. "Shows" = how much of the true change of the answers is there.

## Marks
- **M1 (main): loud has at most two thirds of the usual merge's distance in at least 3 of the 4 gentle trainings.**
- M2: loud has at most 0.8 times the coin's distance in at least 3 of the 4.
- M3: with loud, more of the training shows than with the usual merge, and at least 85%, in at least 3 of the 4.
- M4 (does no harm): control, loud at most 1.25 times the usual merge's distance.
- M5 (the experts are to blame if it fails): in the three gentle trainings that change more than the last layer, the usual merge picks another set of experts than the truth in at least 2% of all choices.

Guess: M1 55%, M2 60%, M3 55%, M4 85%, M5 70%.
If fp16 is closer than loud, that gets said in the same sentence, as in rule 56. In all exams so far fp16 was closer.

## Known limits
Two of the passage kinds are code and documentation, these trainings are for agents and for German. One text set, one run. The change of the experts themselves isn't tested (39 of the 171 adapters of rule 61 change them, none of these five).

Program: 62_newer_merge.py = newer_merge.py. The arms were checked on made-up matrices (loud arrives 100.0%, everything lies on its grid). A short run over 4 of 40 layers checks the plumbing first. If something crashes, the crash is fixed without touching the method and noted here.
