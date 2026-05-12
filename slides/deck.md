---
marp: true
theme: default
paginate: true
math: katex
html: true
title: How do you choose the best MEV strategy?
author: Daniele Maria Di Nosse
description: Theory and evidence from Uniswap v3
---

<style>
section {
  font-size: 20px;
}

h1 {
  font-size: 1.45em;
}

h2 {
  font-size: 0.95em;
  color: #555;
}

table {
  font-size: 0.72em;
}

.small {
  font-size: 0.82em;
}

.columns {
  display: flex;
  gap: 24px;
  align-items: center;
}

.columns > div {
  flex: 1;
}
</style>

# How do you choose the best MEV strategy?
## Theory and Evidence from Uniswap v3

Daniele Maria Di Nosse  
Scuola Normale Superiore  
March 2026

---

# Why This Matters

<div class="columns">
<div>

- Large swaps create predictable state changes in automated market makers.
- On Ethereum, ordering rights are sold through searcher-builder-proposer competition.
- The relevant object is therefore a profit ceiling: the maximum bid for priority that still leaves non-negative payoff.
- The practical question is not whether MEV exists, but which MEV strategy is optimal for a given trade.

</div>
<div>

![width:620px](assets/figures/pbs.png)

</div>
</div>

<!-- Speaker notes: The manuscript frames MEV as an explicit market for inclusion and ordering under PBS, not only as a mempool phenomenon. -->

---

# Question and Contributions

- Compare four canonical responses to one large $X \to Y$ swap: JIT liquidity, back-run arbitrage, sandwiching, and a mixed JIT+sandwich bundle.
- Derive tractable profit ceilings under a single-tick Uniswap v3 approximation.
- Show that user slippage tolerance caps the optimal front-run and creates sharp regime transitions.
- Test the theoretical ranking on realized MEV profits in the USDC-WETH 0.05% pool during 2023.

---

# Model Setup

- Within one active tick, Uniswap v3 is equivalent to constant-product trading on virtual reserves
$$
\tilde{x}=\frac{L}{\sqrt{P}},\qquad \tilde{y}=L\sqrt{P},\qquad \tilde{x}\tilde{y}=L^2.
$$
- Normalize the victim swap as $S=\sigma x_0$, the front-run as $s=\varepsilon x_0$, and net input after fees as $r=1-f$.
- A JIT mint scales active liquidity as $L\mapsto (1+\alpha)L$ without moving price.
- All main-text formulas assume no tick crossing; the appendix of the paper provides the tick-aware execution rules.

---

# Strategy Menu

| Strategy | Bundle | Profit source | User effect |
| --- | --- | --- | --- |
| JIT liquidity | mint $\rightarrow$ victim $\rightarrow$ burn | fee capture and inventory change | usually beneficial |
| Back-run arbitrage | victim $\rightarrow$ reverse swap | harvest transient price impact | neutral to victim |
| Sandwich attack | front-run $\rightarrow$ victim $\rightarrow$ back-run | amplify victim price impact | harmful |
| Mixed JIT+sandwich | front-run $\rightarrow$ mint $\rightarrow$ victim $\rightarrow$ burn $\rightarrow$ back-run | price impact plus fee capture | harmful |

---

# Two Benchmark Ceilings

- JIT ceiling:
$$
\Pi_{\mathrm{JIT}}
=x_0\left[
\frac{\alpha}{\alpha+1}\sigma
-\frac{\alpha r\sigma}{1+\alpha+r\sigma}
\right].
$$
- Optimal back-run ceiling:
$$
\Pi^*_{\mathrm{br}}(\sigma)
=x_0\frac{\left(\sqrt{r}(1+r\sigma)-1\right)^2}{r(1+r\sigma)}.
$$
- Back-running turns on only when the victim move exceeds the fee wedge:
$$
\sigma \ge \frac{1/\sqrt{r}-1}{r}\approx \frac{f}{2}
\qquad\Longleftrightarrow\qquad |I|>f.
$$

---

# Slippage Caps Classical Sandwiching

<div class="columns">
<div>

- Victim min-out constraints limit the feasible front-run:
$$
0\le \varepsilon \le \varepsilon_{\max}(\sigma,\gamma,r)
=
\frac{1}{r}\left[
\frac{-r\sigma+\sqrt{r^2\sigma^2+\frac{4(1+r\sigma)}{1-\gamma}}}{2}
-1
\right].
$$
- $\gamma=0$ implies $\varepsilon_{\max}=0$: no slippage room, no sandwich.
- Larger $\gamma$ expands feasible front-runs, but the searcher still cannot reach the unconstrained optimum.

</div>
<div>

![width:560px](assets/figures/epsilon_max_sand.png)

</div>
</div>

---

# Why Mixing JIT and Sandwiching Helps

<div class="columns">
<div>

- Adding temporary liquidity during the victim leg deepens the book.
- The feasible front-run becomes $\varepsilon \le \varepsilon_{\max}(\sigma,\gamma,r,\alpha)$, which is larger than in the classical sandwich whenever $\alpha>0$.
- The mixed bundle earns both the amplified price impact and a share of LP fees.
- This is the mechanism behind the regime switch from pure JIT to mixed attacks.

</div>
<div>

![width:560px](assets/figures/epsilon_max_jit_sand.png)

</div>
</div>

---

# Regime Transition

![width:1120px](assets/figures/regime_transition_subplots.png)

- For small victim size, the optimizer collapses to pure JIT: $\varepsilon^*\to 0$ and $\alpha^*\to \alpha_{\max}$.
- Once $\sigma$ becomes large enough, a mixed JIT+sandwich bundle emerges.
- In the manuscript's numerical experiments, the switch occurs around the fee scale, roughly $\sigma \approx f$, and is sharpest for 5 bps and 30 bps pools.

---

# Profit Ranking Across Fee Tiers

![width:760px](assets/figures/profits_comparison.png)

- JIT dominates the smallest trades because fee capture scales linearly in $\sigma$.
- Back-running activates when price impact is larger than the fee wedge.
- Mixed strategies dominate classical sandwiching at larger sizes, especially in higher-fee pools.
- A self-funded sandwich can underperform back-running because the slippage cap directly limits $\varepsilon$.

---

# Empirical Design

- Sample: USDC-WETH 0.05% Uniswap v3 pool, 2023-01-01 00:00:00 UTC through 2023-12-31 23:59:59 UTC.
- Events are classified into JIT, sandwich, mixed JIT+sandwich, and back-run arbitrage patterns.
- Arbitrages are filtered more strictly by requiring the reverse swap to move price back near the theoretical target $rP_0$.
- Realized profits are computed from observed token flows; gas costs are excluded.
- The goal is qualitative validation of thresholds and ranking, not an exact fit of every point.

<!-- Speaker notes: The paper explicitly warns that the arbitrage heuristic is noisy and that opposite-direction swaps can be coincidental. -->

---

# Empirical Profit Map

![width:980px](assets/figures/empirical_profits.png)

- JIT and sandwich profits broadly follow the theoretical shape.
- Positive profits start at slightly larger $\sigma$ than the single-tick theory predicts.
- Many negative sandwich outcomes cluster below the theoretical activation threshold.
- The main deviations are consistent with cross-tick execution and non-optimal parameter choices.

---

# Interpretation and Limits

- The theory delivers profit ceilings, so realized bids and profits can only be lower after gas, competition, and imperfect sizing.
- The main approximation is single-tick execution; crossing ticks changes active liquidity and weakens exact formulas.
- Back-run identification is inherently noisy because opposite-direction swaps can occur for unrelated reasons.
- The mixed bundle is analyzed mainly in its empirically common self-funded form.

---

# Conclusion

- Strategy choice in Uniswap v3 is governed by a small set of state variables: fee tier, normalized trade size, and user slippage tolerance.
- JIT is the natural small-trade response; back-running activates once price impact beats the fee wedge.
- Slippage constraints suppress classical sandwiching, but temporary liquidity can relax that constraint and make mixed bundles optimal.
- The 2023 USDC-WETH evidence supports the regime logic, with remaining gaps explained by multi-tick execution and implementation frictions.

---

# Appendix: Why Self-Funding Is a Reasonable Restriction

![width:900px](assets/figures/obs_vs_pred_backrun.png)

- Observed back-run size in mixed bundles lies close to the self-funded benchmark.
- This supports using the self-funded back-run condition as the paper's main mixed-strategy specification.

---

# Selected References

- Adams, H., Zinsmeister, N., Salem, M., Keefer, R., and Robinson, D. (2021). *Uniswap v3 Core Whitepaper*.
- Daian, P., Goldfeder, S., Kell, T., Li, Y., Zhao, X., Bentov, I., Breidenbach, L., and Juels, A. (2020). *Flash Boys 2.0: Frontrunning in Decentralized Exchanges, Miner Extractable Value, and Consensus Instability*.
- Wan, X. and Adams, A. (2022). *Just-in-Time Liquidity on the Uniswap Protocol*.
- Heimbach, L., Schertenleib, E., and Wattenhofer, R. (2022). *Risks and Returns of Uniswap V3 Liquidity Providers*.
