# Worked SVM mathematics

## From a line to a margin

Take $f(x)=3x_1+4x_2-5$. At (1,1), the score is 2. Move along the normal to reach the plane. Write $x'=x-tw$ and substitute into $f(x')=0$. This gives $t=f(x)/\|w\|^2=2/25$. The projection is (0.76,0.68) and the distance is $|t|\|w\|=2/5=0.4$. At (0,0) the score is −5 and the signed distance is −1.

For a point on $f=1$, moving by $-2w/\|w\|^2$ changes the score by −2. Its displacement length is $2/\|w\|$, the full distance between the margin planes. Maximizing this width with canonical signed margins at least one is equivalent to minimizing $\|w\|^2/2$.

## A complete hard-margin problem

Use $(-1,-1)$ and $(1,+1)$ as (input,label) pairs. The constraints are $w-b\ge1$ and $w+b\ge1$. Adding gives $w\ge1$. At minimum norm w=1 and both constraints force b=0. Width is 2. Additional correctly labeled inputs at ±2 have functional margin 2 and do not tighten the constraints.

## Slack and loss

For fixed scores the smallest feasible slack satisfies both $\xi_i\ge0$ and $\xi_i\ge1-y_if_i$. Positive C makes this minimum optimal. Substituting it gives the unconstrained hinge objective.

| Signed score | Hinge | Squared hinge | Interpretation |
|---|---|---|---|
| −1 | 2 | 4 | Wrong side |
| 0 | 1 | 1 | Boundary |
| 0.5 | 0.5 | 0.25 | Correct inside margin |
| 1 | 0 | 0 | Exactly on margin |
| 2 | 0 | 0 | Beyond margin |

With active set $A=\{i:y_if_i<1\}$ and objective $J=(\|w\|^2/2+C\sum_i L_i)/n$, differentiate the active affine piece $1-y_i(w^Tx_i+b)$. The inactive piece is constant. At equality choose zero. Thus

$$g_w=(w-C\sum_{i\in A}y_ix_i)/n,\qquad g_b=-C\sum_{i\in A}y_i/n.$$

For x=[−1,1], y=[−1,1], C=1, w=b=0, both are active. J=1, $g_w=-1$, $g_b=0$. A step of 0.5 gives w=0.5 and b=0. The two new losses are each 0.5, so $J=(0.125+1)/2=0.5625$. Dividing the entire objective by n preserves its minimizer. Dividing just the loss changes the meaning of C.

## Dual and KKT

Start from the unscaled primal $\min \|w\|^2/2+C\sum_i\xi_i$. Introduce nonnegative multipliers $\alpha_i$ for $1-\xi_i-y_if_i\le0$ and $\mu_i$ for $-\xi_i\le0$.

$$\mathcal L=\tfrac12 w^Tw+C\sum_i\xi_i+\sum_i\alpha_i(1-\xi_i-y_i(w^Tx_i+b))-\sum_i\mu_i\xi_i.$$

Stationarity in w gives $w=\sum_i\alpha_i y_i x_i$. Stationarity in b gives $\sum_i\alpha_i y_i=0$. Stationarity in each slack gives $C-\alpha_i-\mu_i=0$, so $0\le\alpha_i\le C$.

Substitute these equalities. The slack and intercept terms vanish. The remaining linear-in-w term is $-w^T\sum_i\alpha_i y_ix_i=-w^Tw$. Combining it with the regularizer leaves $-w^Tw/2$. Expand the dot product to obtain

$$\max_\alpha \sum_i\alpha_i-\tfrac12\sum_{i,j}\alpha_i\alpha_j y_i y_j K(x_i,x_j),\quad y^T\alpha=0,\quad 0\le\alpha_i\le C.$$

For the hard-margin problem omit slack and its multipliers. The upper bound C disappears. Along with primal and dual feasibility and stationarity, complementary slackness requires $\alpha_i(1-\xi_i-y_if_i)=0$ and $\mu_i\xi_i=0$.

- If $m_i>1$, then $\alpha_i=0$.
- If $0<\alpha_i<C$, then $\mu_i>0$, so slack vanishes and $m_i=1$. Recover $b=y_i-\sum_j\alpha_j y_j K(x_j,x_i)$.
- If $m_i<1$, positive slack implies $\alpha_i=C$. At equality a coefficient can also reach C. With no free support vector, use feasible intercept bounds instead of dividing by an empty count.

For the two points above, the equality forces both coefficients to equal a. Thus w=2a and the dual is $2a-2a^2$. Its derivative $2-4a$ vanishes at 0.5. With C=1 take a=0.5, giving w=1, b=0 and primal and dual value 0.5. With C=0.2 the maximum occurs at the bound. Then w=0.4, b=0 is feasible with slacks 0.6 each. The primal value $0.08+0.2(1.2)=0.32$ equals $0.4-0.08$ in the dual.

## Kernel construction

For two features expand $(1+x^Tz)^2$. Its terms are the inner product of the vectors $\phi(x)=(1,\sqrt2x_1,\sqrt2x_2,x_1^2,\sqrt2x_1x_2,x_2^2)$ and $\phi(z)$. Evaluating the polynomial directly avoids materializing the six columns. For any coefficients a, $a^TKa=\|\sum_i a_i\phi(x_i)\|^2\ge0$. Prediction becomes $f(x)=\sum_{i:\alpha_i>0}\alpha_i y_iK(x_i,x)+b$.

For x=(1,1) and z=(0,0) the Gram matrix has rows [9,1] and [1,1]. Its determinant is 8 and trace 10, so eigenvalues are $5\pm\sqrt{17}$, both positive. At squared distance 2 an RBF with gamma 0.5 gives $e^{-1}\approx0.368$. Multiplying the first coordinate by ten changes squared distance to 101, giving $e^{-50.5}$. This is why units affect neighbors in kernel space.

## SVR derivation

Write the residual $r_i=y_i-f_i$. Require $r_i\le\epsilon+\xi_i$ and $-r_i\le\epsilon+\xi_i^*$ with nonnegative slacks. Minimize $\|w\|^2/2+C\sum_i(\xi_i+\xi_i^*)$. The optimum slacks are the positive parts of $r_i-\epsilon$ and $-r_i-\epsilon$. At most one is positive, so their sum is $\max(0,|r_i|-\epsilon)$.

Assign multipliers a and a* to those inequalities. Differentiation in w gives $w=\sum_i(a_i-a_i^*)\phi(x_i)$. Differentiation in b gives $\sum_i(a_i-a_i^*)=0$. The slack derivatives again bound each multiplier between 0 and C. Substitution with $q=a-a^*$ gives the dual objective $-\tfrac12q^TKq-\epsilon\sum_i(a_i+a_i^*)+y^Tq$ to maximize. Prediction uses $q^TK(X,x)+b$.

At ε=0.5 and predictions [10,10,10], targets [10.2,12,9] have absolute errors [0.2,2,1] and tube losses [0,1.5,0.5]. MAE is 3.2/3, while mean tube loss is 2/3. Evaluation and optimization answer different questions.
