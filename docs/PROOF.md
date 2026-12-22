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

## What the proof doesn't say

- Real inputs are correlated. For them the theorem gives no guarantee. That's what the [exam](../exam/MARKS.md) is for.
- "Least noise" compares ways to store **this** column on **this** grid. A finer grid (fp16, 32 bits) can always do better.
- It's about one merge. It says nothing about thousands of small updates in a row.
