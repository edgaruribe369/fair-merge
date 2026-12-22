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

The numbers are found by taking turns: halving for the columns, then for the rows, and again. We tried six turns on four real matrices. In two with ordinary gentle changes, every fifth of the rows and of the columns came to 100%, for 7% more noise. In two with extremely small changes the fifths came to 80% to 115%, because so few weights can move at all, for 12% and 45% more noise. Whether models like this better than the simple rule is being tested.

## Where the argument comes from

It's a Lagrange multiplier, which works on any set, even on a grid ([Everett, 1963](https://doi.org/10.1287/opre.11.3.399)). We don't claim it as new mathematics. Close relatives: [Bonnet, Furon and Bas, 2020](https://hal.science/hal-02553006v2) find one multiplier by halving, so that a small change of an image survives rounding with the least distortion. [Gao et al., 2024](https://arxiv.org/abs/2409.09913) use that the grid vector with the best angle is the rounding of some rescaled vector.

## What the proof doesn't say

- Real inputs are correlated. For them the theorem gives no guarantee. That's what the [exam](../exam/MARKS.md) is for.
- "Least noise" compares ways to store **this** column on **this** grid. A finer grid (fp16, 32 bits) can always do better.
- It's about one merge. It says nothing about thousands of small updates in a row.
