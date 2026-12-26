---
title: "{{paper_title}}"
author: "Victor Odhiambo Adero"
date: "{{date_text}}"
doi: "{{paper_doi}}"
---

# {{paper_title}}

**Victor Odhiambo Adero** · Independent statistician<br>
Working paper · {{date_text}} · Decision analysis and reproduction study<br>
[DOI {{paper_doi}}](https://doi.org/{{paper_doi}}) · [Interactive lab]({{lab_url}}) · [Code and data]({{repo_url}})

## Abstract

Storage limits can force a choice of records before a recording error is resolved. In the Audit Reserve lab, five test bays have three shift logs each, space for one log per bay, uncertain channel orders and three pooled miss-rate checks. Of {{ex_hist}} possible histories, the best fixed selection passes in {{ex_fixed}}. Choosing after the order is known covers {{ex_adaptive}}. Allowing a different plan for each check suggests {{ex_separate}}. I prove the ordering of these coverage counts and reproduce both study tables byte for byte in Python. Counting gives histories equal decision weights without establishing their likelihoods. With unequal swap probabilities across bays, the count-optimal plan remained optimal for {{e1b_share}}% of 2,000 priors in the example. The lab checks an observed rate. Under a binomial model, a process exactly at the 8% ceiling passes one prespecified {{oc_n}}-reading check {{oc_lim105}}% of the time. With a one-sided 95% confidence bound, mean coverage at 8% fell to {{st_cp8_fixed}} of 32 histories for fixed plans and {{st_cp8_adapt}} for adaptive plans. The gain from waiting peaks at a ceiling of {{e4_peak}}%, near the generator's median miss rate of {{gen_median}}%. It falls from {{st_gain8}} to {{e3_gain03}} histories when each log has a 30% chance of depending on channel order, and grows from {{e5_gain3}}% to {{e5_gain8}}% of histories as the number of bays rises from three to eight. All cases are synthetic.

**Keywords** · record retention, decision under uncertainty, value of information, wait-and-see, chance constraints, scenario optimisation, acceptance sampling, Clopper–Pearson bound, reproducibility

## 1. Introduction

Records are often deleted on a schedule set by storage, not by evidence. When a data-quality problem is discovered before the schedule runs, for example a migration that may have swapped two recorder channels, the operator must decide what to keep without knowing which version of the data is right. Deleting is irreversible. Keeping the wrong log means that a later audit can fail even though the right evidence once existed. Economists call the extra value of keeping options open under irreversibility the quasi-option value (Arrow and Fisher, 1974; Henry, 1974). Decision analysts call the value of learning the state before acting the expected value of perfect information (Raiffa and Schlaifer, 1961; Howard, 1966).

The Audit Reserve lab (Adero, 2026) makes this concrete in a form small enough to solve exactly. Five test bays each have three shift logs (dawn, noon and dusk). The archive can keep one log per bay. In each bay, the order of two recorder channels may have been swapped, so there are $2^5 = {{ex_hist}}$ possible histories. A plan, one log per bay, is one of $3^5 = {{ex_plans}}$ selections. A later audit pools misses and readings over the five kept logs for each of three checks (pressure, temperature and vibration). Each check passes if it has at least 90 readings and a miss rate at or below a ceiling, 8% by default. The lab enumerates all {{ex_pairs}} plan–history pairs and reports three numbers. The best plan chosen now passes all three checks in {{ex_fixed}} histories. Choosing after the channel order is known passes in {{ex_adaptive}}. Letting each check use its own plan, which the archive cannot do, suggests {{ex_separate}}. A sensitivity study repeats this for 100 generated cases at eight ceilings.

This article does three things.

1. **Formalisation.** I state the lab as a scenario-based two-stage decision and prove the ordering of its quantities. Under uniform probabilities, dividing coverage counts by the number of histories gives the here-and-now and wait-and-see values of stochastic programming (Madansky, 1960; Birge and Louveaux, 2011). Their difference is the expected value of perfect information. Separate checks relax the requirement that one plan pass every check. I show why maximin and minimax regret tie all plans in the example, while equal weighting distinguishes them.
2. **Reproduction.** An independent implementation in Python, written from the published description and source, reproduces every number the lab publishes: the example case draw for draw, its headline counts and conflict, the README's counterexample table, and both study tables byte for byte.
3. **Extensions.** Four exact analyses test what the headline depends on: weights on the histories, the pass rule viewed as a statistical test, how the generator places the ceiling and how different it makes the two channel orders, and the number of bays.

The lab's arithmetic is exact. The best plan depends on decision weights, the lab checks observed rates, and the size of the gain from waiting depends on the generator.

## 2. Related work

**Here-and-now and wait-and-see.** Madansky (1960) compared the optimal value of a stochastic programme solved before the uncertainty is resolved (here-and-now) with the expected value of solving it after (wait-and-see). The difference is the expected value of perfect information (EVPI) (Birge and Louveaux, 2011). Raiffa and Schlaifer (1961) and Howard (1966) developed the value of information in decision analysis more generally. The corresponding lab quantities are fractions of histories under a uniform probability model and a 0–1 objective.

**Chance constraints and scenarios.** Requiring constraints to hold with high probability goes back to Charnes and Cooper (1959). Prékopa (1995) distinguishes joint chance constraints, in which all constraints must hold together, from individual ones, imposed one at a time. Scenario methods often approximate uncertain constraints from a sample (Calafiore and Campi, 2006; Luedtke and Ahmed, 2008). Here, exact enumeration maximises joint coverage on a stipulated finite set. The separate-check count relaxes the shared-plan requirement within each history.

**Decisions under ignorance.** When no probabilities are assigned, the classical criteria are Wald's maximin (Wald, 1950), Savage's minimax regret (Savage, 1951), Hurwicz's index and Laplace's principle of insufficient reason, which weights all states equally (Luce and Raiffa, 1957). Counting covered histories is the Laplace criterion.

**Irreversibility.** Arrow and Fisher (1974) and Henry (1974) showed that when a decision cannot be undone, the prospect of learning raises the value of keeping options open. Dixit and Pindyck (1994) developed this as the option value of waiting. Deleting a log is such a decision. The lab's comparison of choosing now with choosing later is a discrete instance.

**Acceptance sampling.** A rule that passes a lot when the observed defect count is at most an acceptance number is a single-sampling plan. Its operating characteristic is the probability of acceptance as a function of the true defect rate (Dodge and Romig, 1959). Exact binomial confidence bounds are due to Clopper and Pearson (1934). Pooling counts across subgroups can reverse comparisons that hold within each subgroup (Simpson, 1951).

**Reporting simulation studies.** Morris, White and Crowther (2019) recommend stating the data-generating mechanism and the Monte Carlo standard error of every simulated quantity. I follow them in the reproduction and the extensions.

## 3. The decision problem

### 3.1 Setting

There are groups $g = 1, \dots, G$ (bays), each with a finite set of choices $\mathcal{C}_g$ (shift logs), and scopes $s = 1, \dots, S$ (checks). A plan $x = (x_1, \dots, x_G)$ keeps one choice per group, and $\mathcal{X} = \prod_g \mathcal{C}_g$ is the set of plans. A history $h \in \mathcal{H}$ fixes, for every group, choice and scope, a count of misses and of comparable readings, $(m_{hgcs}, n_{hgcs})$. In the lab, each bay's channel order takes one of two values, so $|\mathcal{H}| = 2^G$, and a history reuses its bays' counts in every plan. For plan $x$ in history $h$, the pooled counts of scope $s$ are

$$M_s(x, h) = \sum_{g=1}^{G} m_{h g x_g s}, \qquad N_s(x, h) = \sum_{g=1}^{G} n_{h g x_g s}.$$

Scope $s$ passes when $N_s \ge n_{\min}$ and $10^4 M_s \le \ell_s N_s$, where $\ell_s$ is the ceiling in basis points (800 for 8%). Integer arithmetic makes the rule exact, and equality passes. The plan passes in history $h$ when every scope passes:

$$J(x, h) = \prod_{s=1}^{S} \mathbf{1}\{N_s(x,h) \ge n_{\min},\ 10^4 M_s(x,h) \le \ell_s N_s(x,h)\}.$$

### 3.2 Four quantities

The lab reports, for one case and one ceiling,

$$U = \#\{h : J(x,h) = 1\ \forall x\}, \qquad F = \max_{x} \sum_{h} J(x,h),$$
$$A = \#\{h : \exists x,\ J(x,h) = 1\}, \qquad S^\ast = \#\{h : \forall s\ \exists x_s,\ \text{scope } s \text{ passes for } x_s \text{ in } h\}.$$

$U$ counts histories in which every plan works. $F$ is the coverage of the best fixed plan, chosen before the history is known. $A$ is the coverage when the plan may depend on the history but must be shared by all scopes. $S^\ast$ lets every scope use its own plan.

**Proposition 1.** $U \le F \le A \le S^\ast \le |\mathcal{H}|$.

*Proof.* Every plan passes in the $U$ histories counted by $U$, so every plan, and the best, covers at least $U$. The best fixed plan $x^\ast$ passes in $F$ histories, each of which has a passing plan, $x^\ast$, so $F \le A$. In a history counted by $A$, the shared passing plan passes every scope, so the history is also counted by $S^\ast$. The last inequality is trivial. $\square$

The lab's sensitivity study asserts these inequalities for every run. The proposition shows they cannot fail.

### 3.3 Weights and the value of waiting

Let $w$ be nonnegative weights on the histories, summing to one. The weighted coverage of plan $x$ is $\pi_w(x) = \sum_h w_h J(x,h)$, the probability that the kept logs pass the audit if $w$ is the distribution of the history. Choosing now achieves $F_w = \max_x \pi_w(x)$. Waiting achieves $A_w = \sum_h w_h \mathbf{1}\{\exists x: J(x,h) = 1\}$. Their difference

$$\mathrm{EVPI}_w = A_w - F_w \ \ge 0$$

is the gain in weighted coverage. Under a probability model for $w$, this is the expected value of perfect information for a 0–1 payoff (Raiffa and Schlaifer, 1961). Equal decision weights $w_h = 1/|\mathcal{H}|$ give $F_w=F/|\mathcal{H}|$ and $A_w=A/|\mathcal{H}|$. The lab assigns no probabilities. Counting gives each history equal weight, which yields the same ranking as a uniform prior but gives no evidence that histories are equally likely.

**Proposition 2.** Use the 0–1 payoff $J(x,h)$. (a) If $F < |\mathcal{H}|$, every plan has maximin value 0. (b) Define the regret $r(x,h) = \mathbf{1}\{\exists x': J(x',h) = 1\} - J(x,h)$. If $F < A$, every plan has maximum regret 1.

*Proof.* (a) A plan's maximin value is 1 only if it passes in every history, which would make $F = |\mathcal{H}|$. (b) Plan $x$ has maximum regret 0 only if it passes in every history where some plan passes. Its coverage would then be $A$, so $F \ge A$, which contradicts $F < A$. $\square$

In the lab's example, and in every case of its study where waiting helps, neither criterion can rank the plans. Both tie all {{ex_plans}} plans. Statewise dominance can eliminate some plans, and equal weighting ranks plans by coverage. Section 6.1 asks how much the answer depends on that choice.

### 3.4 Separate checks as a relaxation

$S^\ast - A$ counts histories in which every check can be passed by some plan, but no single plan passes them all. This is the gap between individual and joint constraints. The lab calls the one such history in its example, 01000, a conflict. Pairwise checks are not enough to rule these out: the lab's own tests include a three-way conflict that no pair of checks reveals. {{conflict_pairs_text}} $S^\ast$ is therefore an upper bound, useful as a diagnostic. When $S^\ast>A$, even an adaptive plan cannot attain the separate-check count.

### 3.5 Computation

There are $P = \prod_g |\mathcal{C}_g|$ plans. Exact enumeration costs $O(P\,|\mathcal{H}|\,G\,S)$ integer additions, which is trivial for the lab's {{ex_plans}} plans and {{ex_hist}} histories. With three choices and $2^G$ histories the cost grows as $6^G$. Eight bays already need 6,561 plans by 256 histories, or {{phgs8}} million units of work. The lab's solver refuses inputs above 25 million, so it could not run the largest case of Section 6.4. Larger instances would call for an integer programme with one binary variable per history, as in the scenario approach to chance constraints (Luedtke and Ahmed, 2008). I do not pursue that here.

## 4. Reproduction

### 4.1 Method

I reimplemented the lab in Python with numpy, from the published description and source, without running its JavaScript. The case generator is a Lehmer generator with multiplier 48271 and modulus $2^{31} - 1$, the "minimal standard" with the multiplier later recommended by its authors (Park and Miller, 1988; Park, Miller and Stockmeyer, 1993). For each bay, channel order, shift and check, it draws the number of comparable readings uniformly from 16 to 26 and then the number of misses uniformly from 0 to 4. The JavaScript and Python expressions for a draw evaluate identically in IEEE double precision, so the reimplementation can match the original draw for draw. The solver pools counts with array indexing and applies the integer rule. Ties among plans are broken by the lab's input order, a mixed-radix counter with the last bay changing fastest. I compared my outputs with fingerprints of the published files: SHA-256 hashes of the example's scenarios as JavaScript serialises them, and of `results/replicates.csv` and `results/sensitivity.csv` as published.

### 4.2 Results

{{table_reproduction}}

Every check passed (Table 1). The example's best fixed plan is unique: {{plan_count}} (bays A to E). The tile classes the lab shows for it are {{ex_cls_pass}} histories passing, {{ex_cls_alt}} passing with another plan, {{ex_cls_conf}} conflict and {{ex_cls_unr}} with no solution. Figure 1 shows the full picture. Only {{ex_cover_nonzero}} of the {{ex_plans}} plans pass all three checks in any history, and the next-best plans cover {{ex_second}}, well short of the best plan's {{ex_fixed}}.

![The example's plan–history table at an 8% ceiling.](../figures/fig1_example.png)

*Figure 1. The lab's example at an 8% ceiling. Rows are the {{ex_cover_nonzero}} plans that pass all three checks in at least one history, best first. The bottom rows show the histories that waiting covers ({{ex_adaptive}}) and those that separate checks would suggest ({{ex_separate}}). History 01000 is the conflict.*

{{table_study}}

The study's mean gain from waiting at 8% is {{st_gain8}} histories. Its Monte Carlo standard error is {{st_gain8_se}}: the across-case standard deviation, {{st_gain8_sd}}, divided by $\sqrt{100}$. The same 100 cases were run at each ceiling. The mean gain at 9% was {{st_gain9}}. The paired difference between the gains at 8% and 9% was {{paired_difference}} histories (nominal SE {{paired_se}}, Table 2). No history admitted every plan in any of the 800 runs ($U = 0$). In {{st_all_histories}} runs, one plan covered every history ($F = {{ex_hist}}$).

## 5. Extensions: design

All extensions are exact enumerations over plans and histories. Randomness enters only through the generated cases and, in Section 5.1, the randomly drawn weights. The study cases are the lab's, with starting states $104729\,i$ for $i = 1, \dots, 100$. Nominal Monte Carlo standard errors divide across-case standard deviations by $\sqrt{100}$ and assume independent cases. The deterministic seeds alone cannot establish independence.

### 5.1 Weights on histories

Suppose each bay's channels were swapped independently with probability $q$. Then $w_h = \prod_g q^{h_g}(1-q)^{1-h_g}$, and $q = 1/2$ gives the same weights as counting. For the example, I computed $F_w$, $A_w$, the EVPI and the optimal plan for $q = 0.01, 0.02, \dots, 0.99$. I also computed the weighted coverage of the plan that covers most histories, the "count-optimal" plan, which the lab recommends. To allow bays to differ, I drew 2,000 vectors $(q_1, \dots, q_5)$ uniformly from $[0.05, 0.95]^5$. For the example and for each study case at 8%, I recorded how often the count-optimal plan stays optimal and how much probability of passing it gives up when it does not.

### 5.2 The pass rule as a statistical test

The lab compares observed counts with a ceiling. For inference, consider one prespecified check on a fixed set of $N \ge n_{\min}$ independent readings with common miss probability $\pi$. The miss count is then binomial and the observed-rate rule accepts when $M \le \lfloor \ell N / 10^4 \rfloor$. Its operating characteristic is $P(\text{pass} \mid \pi) = \Pr\{\mathrm{Bin}(N, \pi) \le \lfloor \ell N/10^4 \rfloor\}$. I compare it with a rule that requires the one-sided 95% Clopper–Pearson upper bound for the miss rate to be at or below the ceiling. The per-check error guarantees do not extend to a plan selected using those same counts or to several checks jointly. I evaluate the rules at $N$ = 90 (the minimum), 105 (the generator's mean pooled count) and 130 (its maximum). I also find the smallest $N$ for which some acceptance number passes a process at the 8% limit at most 5% of the time and passes a better process, with $\pi_1$ = 2%, 4% or 6%, with probability at least 80% or 95%. Finally, I rerun the lab's coverage analysis with the confidence-bound rule, for the example and the 100 study cases, at ceilings of 8%, 10%, 12%, 15% and 20%.

### 5.3 The generator

**Where the ceiling sits.** I evaluated the 100 cases at ceilings from 3% to 15% in steps of 0.25 points, a finer grid than the lab's whole percentages. I compared the results with the distribution of pooled miss rates the generator produces, across every plan, history and check.

**How different the histories are.** In the lab's generator, the two channel orders of a bay have independently drawn counts for every shift and check. A swap of two channels would plausibly leave many readings unchanged. Each log (a bay–shift pair) has probability $\sigma \in [0, 1]$ of depending on the channel order. For each log, one uniform draw $u$ is shared across all values of $\sigma$. The log keeps the first order's counts under both orders when $u \ge \sigma$, so the set of logs that change is nested as $\sigma$ grows. At $\sigma = 1$ the cases are exactly the lab's, and at $\sigma = 0$ all histories coincide.

### 5.4 The number of bays

I generated 100 cases for each of $G$ = 3 to 8 bays, with three shifts and three checks. The minimum number of readings was scaled as $18G$, which is 90 at the lab's $G = 5$, keeping the minimum per bay constant. The ceiling was held at 8%. Results are reported as shares of the $2^G$ histories.

## 6. Results

### 6.1 How the best plan depends on the weights

On the tested grid of common swap probabilities $q$, two plans are optimal across the range (Figure 2, left). The lab's count-optimal plan, {{plan_count}}, is best for $q \le {{e1_switch_lo}}$. From $q = {{e1_switch_hi}}$ on, the best plan is {{plan_other}}. At $q = 0.5$ the EVPI is {{e1_evpi_half}} ({{ex_wait_gain}} of 32 histories). Its grid maximum is {{e1_evpi_max}}, at $q = {{e1_evpi_max_q}}$, the first tested value where the optimal plan changes. If swaps are likely, the count-optimal plan is a poor choice: at $q = {{e1_loss_q}}$ its probability of passing is {{e1_loss_max}} percentage points lower than the best plan's.

![The best fixed plan changes as assumed swap probabilities vary.](../figures/fig2_weights.png)

*Figure 2. Left: the probability that all three checks pass in the example, by the common swap probability $q$. The shaded gap is the value of waiting. Right: across {{e1s_cases}} study cases with at least one coverable history, the share of 2,000 bay-specific priors for which the plan that covers most histories is optimal.*

When the swap probabilities differ between bays, the count-optimal plan was optimal for {{e1b_share}}% of the 2,000 priors in the example, and {{e1b_nplans}} different plans were optimal for at least one prior. Using the count-optimal plan regardless cost a mean of {{e1b_mean_loss}} percentage points of passing probability (95th percentile {{e1b_p95}}, maximum {{e1b_max}}). Across the {{e1s_cases}} study cases in which some plan covers a history at 8%, the median share of priors for which the count-optimal plan was optimal was {{e1s_median_share}}%. It was optimal for every prior in {{e1s_always_text}}. The mean loss was {{e1s_mean_loss}} points, and in one case it reached {{e1s_max_loss}}. In {{e1s_ties}} of the 100 cases, several plans tie for the most histories, so the count alone does not single out a plan. The lab then picks the first in input order.

Under every bay-specific prior drawn, the example's EVPI was positive, ranging from {{e1b_min_evpi}} to {{e1b_max_evpi}} (mean {{e1b_mean_evpi}}). The gain can vanish if the weights put all mass on one history.

### 6.2 Observed rates and inference about the process

{{table_oc}}

With {{oc_n}} pooled readings, the generator's mean to the nearest reading, the lab's rule accepts up to {{oc_k105}} misses. Under the binomial model, a process at the 8% ceiling passes {{oc_lim105}}% of the time, one at 10% passes {{oc_10}}% and one at 12% passes {{oc_12}}% (Table 3, Figure 3). At this sample size the rule cannot reliably tell a compliant process from a non-compliant one. Requiring the 95% upper confidence bound to be at or below 8% limits acceptance at the ceiling to {{cp_lim105}}%. Because that rule accepts at most {{cp_k105}} misses, it passes a 4% process only {{cp_4}}% of the time and a 2% process {{cp_2}}%. To pass a process at the limit at most 5% of the time and a 4% process at least 80% of the time, a check needs {{ss_p4_80}} pooled readings. For 95% it needs {{ss_p4_95}}, and separating 6% from 8% with 80% power takes {{ss_p6_80}}. Even separating 2% from 8% with 80% power needs {{ss_p2_80}} readings, slightly more than the lab's minimum of 90.

![The pass rule as a statistical test.](../figures/fig3_rule.png)

*Figure 3. Left: probability that one check with {{oc_n}} pooled readings passes, by the true miss rate, for the lab's rule and for a rule that requires the one-sided 95% Clopper–Pearson upper bound to be at or below 8%. Right: histories covered, mean of the 100 study cases, under each rule.*

{{table_rules}}

Under the confidence-bound rule, coverage collapses (Table 4). At 8%, the example covers {{ex_cp8_fixed}} histories choosing now, {{ex_cp8_adapt}} after waiting and {{ex_cp8_sep}} with separate checks. The study averages are {{st_cp8_fixed}} for fixed plans, {{st_cp8_adapt}} for adaptive plans and {{st_cp8_sep}} for separate checks, out of 32 histories. Under this rule the gain from waiting is {{cp_gain8}} histories at 8% and is largest at {{cp_peak}}% ({{cp_peak_gain}}) among the ceilings tested. The generator's miss counts were drawn without reference to any true rate, so this is not a claim that the lab's archives are non-compliant. It shows that the lab's coverage counts measure agreement of observed counts with a threshold, and that a rule with stated error rates changes both the counts and the ceiling at which waiting matters.

### 6.3 The generator sets the size of the gap

Across all plans, histories and checks of the 100 cases, the pooled miss rate has median {{gen_median}}% (interquartile range {{gen_q25}}–{{gen_q75}}%) over a mean of {{gen_n_mean}} readings (range {{gen_n_min}}–{{gen_n_max}}). Only {{gen_n_below}}% of pooled counts fall below the 90-reading minimum. The lab's default ceiling of 8% therefore sits a little below the middle of the generated data, where small changes in the selection decide many checks.

![Coverage and the gap from waiting by ceiling.](../figures/fig4_ceilings.png)

*Figure 4. Left: mean histories covered by the three decision rules across the 100 study cases, by ceiling, in steps of 0.25 points. Right: the gain from waiting and the overstatement by separate checks, with 95% bands. Shading: the middle half of the pooled miss rates the generator produces. Dotted: their median.*

The gain from waiting peaks at a ceiling of {{e4_peak}}% ({{e4_peak_gain}} histories, standard error {{e4_peak_se}}; Figure 4). The overstatement by separate checks peaks earlier, at {{e4_relax_peak}}% ({{e4_relax}} histories). At strict ceilings, single checks can often be met but all three together rarely can. Waiting reaches half the histories at {{e4_half_adapt}}%, choosing now at {{e4_half_fixed}}%. The lab's observation that the gap "can therefore shrink at either end" is right. The location and height of the peak, however, follow from where the ceiling sits relative to the generated miss rates, not from anything about archives.

![Similarity of histories and number of bays.](../figures/fig5_design.png)

*Figure 5. Left: histories covered at 8%, by the per-log probability of dependence on channel order (100% is the lab's design). Right: shares of histories covered at 8%, by the number of bays, with the minimum readings scaled to 18 per bay. Bands: 95% Monte Carlo intervals for the gain.*

How different the two channel orders are matters as much (Figure 5, left). When no log depends on the order, all histories coincide and waiting gains nothing; choosing now then covers {{e3_fixed0}} histories on average. At a per-log probability of 30%, waiting gains {{e3_gain03}} histories (standard error {{e3_gain03_se}}). At 50% it gains {{e3_gain05}}, and at the lab's 100%, {{st_gain8}}. Waiting gains more as histories diverge because choosing now gets harder: choosing now covers fewer histories as $\sigma$ grows, while waiting stays between {{e3_adapt_min}} and {{e3_adapt_max}}.

### 6.4 Larger problems

{{table_bays}}

With more bays, a fixed plan covers about the same share of histories, {{e5_fixed_lo}}–{{e5_fixed_hi}}%, but waiting covers more: {{e5_adapt3}}% with three bays and {{e5_adapt8}}% with eight (Table 5, Figure 5 right). The gain from waiting grows from {{e5_gain3}}% of histories (standard error {{e5_gain3_se}}) to {{e5_gain8}}% ({{e5_gain8_se}}). The overstatement by separate checks shrinks as a share, because with more bays almost every check can be met by some plan. The lab's five bays sit in the middle of this range.

### 6.5 Criteria under ignorance

In the example, every plan has maximin value {{e6_maximin}} and maximum regret 1, as Proposition 2 requires. {{ex_cover_zero}} plans pass in no history at all. Statewise dominance rules out any plan whose covered histories form a strict subset of another plan's, for strictly positive weights. The remaining choice can depend on the weights (Section 6.1).

## 7. Discussion

**What the lab establishes.** The lab's arithmetic is exact and its ordering of decision rules is a theorem (Proposition 1). Its central qualitative point is robust in every analysis here. Choosing which records to keep before an error is resolved can lose most of the histories that a later choice would cover. Checking each audit separately overstates what a single archive can achieve. The conflict in history 01000, where each check can pass but never all three together, is a clean demonstration that joint feasibility must be checked jointly.

**What depends on choices.** Three things the lab presents as findings depend on modelling choices. First, changing decision weights can change the preferred plan. For most priors tested in the example, another plan outperformed the count-optimal choice (Section 6.1). Second, "passing" an audit with about 100 readings and a point threshold is close to a coin flip for a process at the threshold (Section 6.2). Third, the size of the value of waiting is set by where the generator places the ceiling relative to its own miss rates and by how different it makes the histories (Section 6.3).

**Recommendations for practice.** For an organisation facing this decision with real records:

1. **Declare the weights.** State the decision weights and their rationale. Show how the optimal plan changes across plausible alternatives.
2. **Use a pass rule with stated error rates, and plan the readings.** With a 95% bound, telling a 4% process from an 8% limit needs about {{ss_p4_80}} pooled readings per check for 80% power. Smaller samples fall short of these power and error targets.
3. **Model how different the alternatives are.** A channel swap that changes few readings leaves little to gain from waiting. One that changes all of them leaves a lot.
4. **Price the delay.** Choosing after reconciliation means keeping all candidate logs until then, which a fixed capacity may not allow. Under uniform probabilities, multiply the gain of {{ex_wait_gain}}/32 by the net value of passing, then compare with storage and delay costs.
5. **Consider per-bay limits.** Pooling misses over bays lets one bad bay hide behind four good ones (Simpson, 1951). A rule with a pooled limit and a per-bay limit may be closer to what an auditor means.

**Recommendations for the lab.** The lab could offer a weights option, with a common $q$ or one per bay, and report weighted coverage beside the count. It could add a confidence-bound rule and a sample-size calculator. Its generator could take a similarity parameter, and its study tables could report Monte Carlo standard errors.

## 8. Limitations

All cases are synthetic, as in the lab; no measured equipment data were used. The binomial model of Section 5.2 ignores overdispersion between logs and bays, which would make the point rule's operating characteristic flatter still. The bay-specific priors in Section 5.1 assume independent swaps across bays, and the range of $q$ is a choice. The similarity extension changes whole logs; a finer model would change individual readings. The bay-count extension scales the minimum readings linearly, which is one of several defensible choices. Exhaustive enumeration limits the analysis to eight bays; larger instances need integer programming, which I did not attempt. Finally, this is a single-author reanalysis of the author's own lab, and the reproduction, though independent in code, is not independent in authorship.

## 9. Conclusion

When records must be selected before a recording error is resolved, the Audit Reserve lab shows exactly how much later knowledge would help in a small, fully enumerated case. Under uniform probabilities, the gain as a fraction of histories is the expected value of perfect information. The two lab tables reproduce byte for byte. The magnitude of the value, the plan it recommends and the meaning of "pass" all depend on choices the lab makes implicitly: equal weights on histories, a point threshold on about 100 readings, and a generator whose miss rates sit near the ceiling. Making these choices explicit turns an instructive puzzle into a decision analysis an auditor could defend.

## Data and code availability

The [interactive lab]({{lab_url}}) and its [original source]({{lab_repo}}) are public. The [article repository]({{repo_url}}) contains the reimplementation, reproduction checks, extensions, result files and figures. `python repro/reproduce.py` runs the eight checks of Table 1 in about 3 seconds. `python experiments/extend.py` runs every extension in about {{ext_minutes}} minutes on one core.

**Use of AI tools.** An AI assistant helped draft the code, figures and text. The reproduction scripts compare the results with fingerprints of the published lab files.

## References

Adero, V. O. (2026). *Audit Reserve: an interactive decision experiment in choosing which records to keep under uncertainty*. Software and interactive lab. [Source code]({{lab_repo}})

Arrow, K. J., and Fisher, A. C. (1974). Environmental preservation, uncertainty, and irreversibility. *Quarterly Journal of Economics*, 88(2), 312–319.

Birge, J. R., and Louveaux, F. (2011). *Introduction to Stochastic Programming* (2nd ed.). Springer.

Calafiore, G. C., and Campi, M. C. (2006). The scenario approach to robust control design. *IEEE Transactions on Automatic Control*, 51(5), 742–753.

Charnes, A., and Cooper, W. W. (1959). Chance-constrained programming. *Management Science*, 6(1), 73–79.

Clopper, C. J., and Pearson, E. S. (1934). The use of confidence or fiducial limits illustrated in the case of the binomial. *Biometrika*, 26(4), 404–413.

Dixit, A. K., and Pindyck, R. S. (1994). *Investment under Uncertainty*. Princeton University Press.

Dodge, H. F., and Romig, H. G. (1959). *Sampling Inspection Tables: Single and Double Sampling* (2nd ed.). Wiley.

Henry, C. (1974). Investment decisions under uncertainty: the "irreversibility effect". *American Economic Review*, 64(6), 1006–1012.

Howard, R. A. (1966). Information value theory. *IEEE Transactions on Systems Science and Cybernetics*, 2(1), 22–26.

Luce, R. D., and Raiffa, H. (1957). *Games and Decisions: Introduction and Critical Survey*. Wiley.

Luedtke, J., and Ahmed, S. (2008). A sample approximation approach for optimization with probabilistic constraints. *SIAM Journal on Optimization*, 19(2), 674–699.

Madansky, A. (1960). Inequalities for stochastic linear programming problems. *Management Science*, 6(2), 197–204.

Morris, T. P., White, I. R., and Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. *Statistics in Medicine*, 38(11), 2074–2102.

Park, S. K., and Miller, K. W. (1988). Random number generators: good ones are hard to find. *Communications of the ACM*, 31(10), 1192–1201.

Park, S. K., Miller, K. W., and Stockmeyer, P. K. (1993). Another test for randomness: Response. *Communications of the ACM*, 36(7), 108–110.

Prékopa, A. (1995). *Stochastic Programming*. Kluwer Academic Publishers.

Raiffa, H., and Schlaifer, R. (1961). *Applied Statistical Decision Theory*. Harvard University, Graduate School of Business Administration.

Savage, L. J. (1951). The theory of statistical decision. *Journal of the American Statistical Association*, 46(253), 55–67.

Simpson, E. H. (1951). The interpretation of interaction in contingency tables. *Journal of the Royal Statistical Society, Series B*, 13(2), 238–241.

Wald, A. (1950). *Statistical Decision Functions*. Wiley.
