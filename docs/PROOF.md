# The proof

## The puzzle

A column of a weight matrix holds the numbers $g_1,\dots,g_m$. Every number can only be stored on its own grid $G_i$ (for a floating-point format, the grid is finer near zero). The $g_i$ are already on the grid. Training wants to add a small change $L_1,\dots,L_m$, and usually $g_i+L_i$ isn't on the grid. So we have to choose stored numbers $x_i\in G_i$.

Write $d_i=x_i-g_i$ for what really gets added. Two things matter:

- how much of the change **arrives**: $S(x)=\sum_i d_iL_i$. Everything arrives when $S=\sum_i L_i^2$.
- how much **noise** comes with it: $N(x)=\sum_i(d_i-L_i)^2$.

## The rule

Take one number $k$ for the whole column and round $g_i+kL_i$ to the nearest grid number. Call the result $x(k)$. The larger $k$ is, the more arrives. Take the $k$ at which 100% arrives.

## Theorem 1 (any grid)

> For every $k$, the column $x(k)$ has the least noise $N$ among **all** columns on the grid that let the same amount $S$ arrive. If $k\ge 1$, it also has the least noise among all columns that let at least as much arrive.

*Proof.* Multiply out:

$$\sum_i(d_i-L_i)^2=\sum_i d_i^2-2S+\sum_i L_i^2,\qquad \sum_i(d_i-kL_i)^2=\sum_i d_i^2-2kS+k^2\sum_i L_i^2 .$$

Among columns with the same $S$, both expressions are $\sum_i d_i^2$ plus a constant, so they have the same winner. The second one is a sum of separate terms, and each term is smallest when $x_i$ is the grid number nearest to $g_i+kL_i$. That's $x(k)$.

For the second sentence let $x$ be a column with $S(x)\ge S(x(k))$ and write $d^\*$ for the additions of $x(k)$. Since $x(k)$ minimizes the second expression over all columns, $\sum d_i^2-\sum d_i^{\*2}\ge 2k\,(S(x)-S(x(k)))$. So $N(x)-N(x(k))\ge 2(k-1)(S(x)-S(x(k)))\ge 0$. $\square$

Nothing was used about the format. The grid may be bf16, fp16, 8 bits, 4 bits, or a different one for every number.

## Theorem 2 (the last number)

$S(x(k))$ grows in jumps, so usually there's no $k$ with exactly 100%. There's a critical $k^\*$ at which two best columns meet, $x^-$ with a little too little and $x^+$ with a little too much. The program takes the closer one. If you want to be exactly right on average, flip one coin per column:

> Take $x^+$ with the probability $p$ that solves $(1-p)\,S(x^-)+p\,S(x^+)=\sum_iL_i^2$, otherwise $x^-$. Among all rules, random or not, that let 100% arrive on average in this column, this one has the least expected noise.

*Proof.* Let $x$ be the outcome of any such rule. Always $\sum d_i^2-2k^\*S(x)\ge M$, where $M$ is the least possible value, and both $x^-$ and $x^+$ reach it. Take averages: $\mathbb E\sum d_i^2\ge M+2k^\*\sum_iL_i^2$, with equality for our coin. And $\mathbb E N=\mathbb E\sum d_i^2-2\sum_iL_i^2+\sum_iL_i^2$. $\square$

Rounding every number by its own coin flip lets 100% arrive on average as well. So it can never be quieter than this. How much noisier it is depends on the size of the change, see the table in the README.

## Why one factor per column

A layer multiplies the matrix with an input $u$. If the entries of $u$ are uncorrelated and have the strengths $v_j=\mathbb E\,u_j^2$, the error of the output is

$$\mathbb E\,\lVert (X-G-L)\,u\rVert^2=\sum_j v_j\,N_j ,$$

where $N_j$ is the noise of column $j$. The rule makes every $N_j$ as small as possible, so the whole sum is as small as possible for **every** set of strengths at the same time. That's why the merge needs no data.

Our first two versions used one factor for the whole matrix. In a real model they let 171% and 175% of the behavior through, because strong inputs meet small weights, small weights have the finest steps, and so most of the turned-up change landed where the inputs are strongest. With one factor per column this can't happen.

## Rows and columns

The rule above is right for every column, but not for every row (an output of the layer). Rows with small changes get less than their share, rows with big ones more. The same argument repairs this. Give every row a number $a_i$ and every column a number $b_j$, and round $g_{ij}+(a_i+b_j)L_{ij}$.

> For all numbers $a_i,b_j$, this matrix has the least noise among **all** matrices on the grid with the same shares in every row and in every column.

*Proof.* As before. With the row shares $R_i=\sum_j d_{ij}L_{ij}$ and the column shares $C_j=\sum_i d_{ij}L_{ij}$,

$$\sum_{ij}\big(d_{ij}-(a_i+b_j)L_{ij}\big)^2=\sum_{ij}d_{ij}^2-2\sum_ia_iR_i-2\sum_jb_jC_j+\sum_{ij}(a_i+b_j)^2L_{ij}^2 ,$$

and for fixed shares only the first term can change. $\square$

The numbers are found by taking turns: halving for the columns, then for the rows, and again. We tried six turns on four real matrices. In two with ordinary gentle changes, every fifth of the rows and of the columns came to 100%, for 7% more noise. In two with extremely small changes the fifths came to 80% to 115%, because so few weights can move at all, for 12% and 45% more noise. But both practice models ended farther from the true fine-tune than with the simple rule. So the tool doesn't use it.

## How loud exactly?

Full arrival isn't always worth its noise. Suppose a missing share does $\kappa\ge1$ times as much harm as the same energy of scattered noise. With the arrival $a=S/\sum L_i^2$ and the noise $n=N/\sum L_i^2$, the harm is $H=n+(\kappa-1)(1-a)^2$.

> The least harm of **all** columns on the grid belongs to $x(k)$ with $k=1+(\kappa-1)(1-a(k))$ (up to a jump of a single number).

*Proof.* From the proof of theorem 1: $n-n^\*\ge2(k-1)(a-a^\*)$ for every column, where the star marks $x(k)$. A parabola lies above its tangent: $(1-a)^2\ge(1-a^\*)^2-2(1-a^\*)(a-a^\*)$. Multiply the second line by $\kappa-1$, use $(\kappa-1)(1-a^\*)=k-1$, and add: $H\ge H^\*$. The left side of the equation for $k$ grows, the right side falls, so there's exactly one crossing. $\square$

$\kappa=1$ gives the ordinary merge, very large $\kappa$ gives full arrival. In our exam with 18 small models $\kappa$ was between 22 and 553 for all models but one, where it was 9. That's the one on which the ordinary merge was clearly better. (Mathematically, $H$ is a loss known from vector search, [Guo et al., 2019](https://arxiv.org/abs/1908.10396), and the equation for $k$ is the multiplier estimate of the quadratic penalty method.)

## One number tells you everything

Let $s$ be the share that the ordinary merge ($k=1$) keeps. For changes that are small against the steps of a floating-point grid, even after they have been turned up,

$$k=\frac1{\sqrt s},\qquad n_{\text{fair}}=\frac4{3\sqrt s}-1,\qquad n_{\text{coins}}=\frac1{(\ln2)^2s}-1 .$$

*Why.* Next to zero, weights with half the step are half as frequent. Twice the volume moves twice as many weights, each twice as far. That makes four times the arrival, so $a(k)=k^2s$, and $a=1$ gives $k=1/\sqrt s$. From theorem 1, more arrival costs $dn=2(k-1)\,da$, so the stored energy $e=n+2a-1$ grows by $de=2k\,da$. With $a=k^2s$ this adds up to $e=\frac43k^3s$, and at $k=1/\sqrt s$ to $\frac43/\sqrt s$. The constant for coin flips belongs to normal weights and changes; real ones are a little worse. The full derivation, with its assumptions, will be in the paper. $\square$

The number of bits, the size of the weights and the size of the change aren't in the formula. They only matter through $s$.

*Known before:* that the surviving part grows with the square of the size of the change, for normal weights and one common threshold ([An et al., 2026](https://arxiv.org/abs/2605.04418)).

*A check on other people's numbers.* For the ordinary merge, $e=\frac43s$. So the stored change is $\sqrt{e}$ times as long as the wanted one, and the cosine between the two is $s/\sqrt e=\frac34\sqrt e$. [Sandha et al., 2026](https://arxiv.org/abs/2611.32064) publish both for a model with 120 billion weights in bf16. Lengths of 0.340, 0.321 and 0.369 in three groups of matrices give cosines of 0.255, 0.241 and 0.277. They report 0.24 to 0.28. For their two groups in FP8 the formula gets one length right (0.080, published 0.078) and one wrong (0.085, published 0.124).

## Where the argument comes from

It's a Lagrange multiplier, which works on any set, even on a grid ([Everett, 1963](https://doi.org/10.1287/opre.11.3.399)). We don't claim it as new mathematics. Close relatives: [Bonnet, Furon and Bas, 2020](https://hal.science/hal-02553006v2) find one multiplier by halving, so that a small change of an image survives rounding with the least distortion. [Gao et al., 2024](https://arxiv.org/abs/2409.09913) use that the grid vector with the best angle is the rounding of some rescaled vector.

## What the proof doesn't say

- Real inputs are correlated. For them the theorem gives no guarantee. That's what the [exam](../exam/MARKS.md) is for.
- "Least noise" compares ways to store **this** column on **this** grid. A finer grid (fp16, 32 bits) can always do better.
- It's about one merge. It says nothing about thousands of small updates in a row.
