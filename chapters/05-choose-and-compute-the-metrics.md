---
chapter_id: choose-and-compute-the-metrics
---

# Choose and compute the metrics

One number rarely says everything a test did. This chapter fixes a test's primary metric, its guardrails and its analysis unit before the test starts. It then computes a ratio metric's interval by the delta method, checks it against a bootstrap and against tea-tasting, and shows why analysing a test per session makes false wins.

[Chapter 1](#test-one-change-on-the-app) read one number from the reorder button's test: orders per user. That number answered the question that the team asked, but it could hide what the button did to how often users opened the app and how much each order held. The free-delivery test that [chapter 4](#size-a-test-before-it-starts) sized has the same gap. Lowering the threshold for free delivery may raise orders per user, and it may also bring in smaller baskets. So the team needs a measure of basket size beside the count. Basket size is a ratio, the cents that a user spends divided by the orders that they place, and its interval needs a different calculation from the mean that [chapter 2](#tell-a-difference-from-noise) used.

The chapter follows the order in which a team meets the problem. It fixes which metric the decision rests on, computes each kind of metric the test can read, asks which unit the metric counts, and deals with the heavy tail that a few users' spending puts into the count. The last two sections cover metrics as code, and what goes wrong when two definitions of one metric disagree.

## Name one primary metric before the test {#one-primary-metric-decided-first}

A metric, in an experiment, is a number computed in the same way for every group, such as orders per user, so that the groups can be compared on it. Its definition is written down before the test, so that the results can't shape what is measured. A test needs one metric that the decision rests on, and it needs the metrics that could stop a launch. [Chapter 1](#what-the-first-readout-shows) gave the two roles: the primary metric is the one that the decision rests on, and a guardrail metric is one that must not get worse by more than its margin.

The free-delivery plan names orders per user as its primary metric, and three guardrails. These are the lines of the plan that set the metrics, with its comments left out:

```toml
primary_metric = "orders_per_user"
guardrail_metrics = ["delivery_minutes_per_order", "cancellation_rate", "revenue_cents_per_user"]
other_metrics = ["users_ordering", "sessions_per_user", "orders_per_session", "basket_cents_per_order"]

[guardrail_margins]
delivery_minutes_per_order = 1.0
cancellation_rate = 0.005
revenue_cents_per_user_relative = -0.02
```

A margin, in an experiment, is the largest worsening that a team will accept in a metric it watches for harm, such as page load time. It's set before the data arrive, so that the result can't influence it. The plan gives each guardrail one: delivery time may rise by one minute per order, the cancellation rate by 0.005 of placed orders, and revenue per user may fall by 2% of its control mean. The other metrics are read and reported, and the decision rule never reads them. They can explain a result, such as a rise in orders that came with fewer sessions, but they cannot ship or stop a test.

The margins matter because they are the part of a plan that a team is tempted to set after the readout. A margin chosen once the numbers are in is a choice made after seeing a result, and the readout has to say so.

**Working rule:** Write the primary metric, each guardrail and its margin into the plan, and freeze them before the first user is assigned. Read the other metrics, and report them as explanations, not as decisions. A metric added after the data arrive is a new plan, and its readout names it as one.

## Kinds of metric {#kinds-of-metric}

Chapter 1's [rough items](#what-is-still-rough) said that orders per user ignores how sessions and baskets moved. Measuring those needs three kinds of metric, and each kind is defined by what a user contributes to it. The table sets them out.

| Kind | What each user contributes | The arm's metric | Example here |
| --- | --- | --- | --- |
| Mean per user | One total, such as sessions | Total over all users, divided by users | Sessions per user |
| Ratio | Two totals, such as cents and orders | Sum of first total over sum of second | Basket cents per order |
| Rate | Yes or no, such as ordered or not | Users who said yes, divided by users | Users ordering |

A percentile, such as the median or the 99th percentile, is a fourth kind. It is not a ratio of sums, and no example in this chapter computes its interval. Every kind in the table is still a ratio of per-user sums in the book's code: a mean's denominator is one for each user, and a rate's numerator is one for a user with any order. One calculation then serves all three, and for a mean or a rate it reduces to chapter 2's standard error, which the example uses.

The reorder button's test, over its 14 test days, is the first place to see the three kinds in one run.

[Example: reorder-button-metrics](../examples/reorder-button-metrics.py)

The run cannot say which way the button moved sessions. Sessions per user moved by {{out:reorder-button-metrics:difference sessions_per_user (mean)}}, the opposite sign to the simulator's true effect of {{out:reorder-button-metrics:true effect (simulator), sessions_per_user}}, and the interval covers both zero and that effect.

On basket size the difference is {{out:reorder-button-metrics:difference basket_cents_per_order (ratio)}}, and the simulator's true effect is {{out:reorder-button-metrics:true effect (simulator), basket_cents_per_order}}. Its interval comes from [the delta method](#ratio-metrics-and-the-delta-method), which the next section builds. The interval is wide enough to hold a change in basket size in either direction, so this test cannot tell a small change from none.

The share of users who ordered rose from {{out:reorder-button-metrics:control users_ordering (rate)}} to {{out:reorder-button-metrics:treatment users_ordering (rate)}}, a difference of {{out:reorder-button-metrics:difference users_ordering (rate)}}. The interval excludes zero, and the simulator's true effect, {{out:reorder-button-metrics:true effect (simulator), users_ordering}}, lies inside it. Of the three kinds, only the rate has an interval that excludes zero in this run.

## Ratio metrics and the delta method {#ratio-metrics-and-the-delta-method}

A ratio metric is a metric that divides one total by another, such as revenue by orders. Because both amounts vary from user to user, its uncertainty can't be computed as if it were a plain average per user. So the standard error that [chapter 2](#standard-error-and-the-welch-test) used does not apply to it directly. Chapter 2 gave each user one number and took the standard error of the mean of those numbers. Basket cents per order gives each user two numbers, the cents they spent and the orders they placed, and the metric is the first total over the second. The spread of the ratio depends on how each user's two numbers move together, and the usual formula ignores that.

The delta method handles this with a straight-line approximation. For each arm it takes the arm's ratio, R, and gives each user a residual: the user's cents, c, minus R times the user's orders, d. The residuals average to zero, and their variance, scaled by the number of users and the average orders per user, gives the variance of the ratio:

```text
Var(R) ≈ var(e) / (n × mean(d)²), with e_i = c_i - R × d_i
```

[Deng, Knoblich and Lu's KDD 2018 paper](https://arxiv.org/abs/1803.06336) derives this per-user linear form for a ratio of two metrics. This book uses that form, and takes nothing from the paper's simulations. The difference between two arms' ratios has the two arms' variances added together, and its interval is the normal interval of chapter 2, with the delta-method standard error.

Basket cents per order on the free-delivery test is the ratio to compute.

[Example: delta-method](../examples/delta-method.py)

The formula gives the interval. A bootstrap then checks that interval by resampling users with replacement and recomputing the difference in ratios each time. The bootstrap resamples users, never sessions or orders within a user, the same rule that [Evaluating LLM Applications gives for its bootstrap](https://rollingedition.com/evaluating-llm-applications/s/bootstrap-over-items). Both basket cents per order and orders per session are other metrics in the plan, so the readout reports them and the decision rule never reads them.

Before the free-delivery numbers, [the split check](#check-the-split) runs on the two arms' counts, and the split passes with a p-value of {{out:delta-method:split check (SRM), p}}.

Control's basket is {{out:delta-method:control basket cents per order (ratio)}}, and treatment's is {{out:delta-method:treatment basket cents per order (ratio)}}.

The difference, treatment minus control, is {{out:delta-method:difference, delta method}}. Its delta-method interval is {{out:delta-method:difference, delta-method 95% interval}}, which excludes zero. The simulator's true effect is {{out:delta-method:true effect (simulator)}}, and the delta-method interval covers it.

The bootstrap interval is {{out:delta-method:difference, bootstrap 95% interval}}. It agrees with the delta-method interval on the direction and on the exclusion of zero, and its two ends sit within a few cents of the delta method's.

A bootstrap is itself an approximation, so the example also checks the by-hand bootstrap against scipy's percentile method, on a subsample of 5,000 users per arm. The check uses scipy's percentile method because the by-hand bootstrap is a percentile bootstrap, and scipy's default, BCa, would compare a different interval.

For control's ratio, the two intervals are {{out:delta-method:control ratio, hand bootstrap 95% interval}} by hand and {{out:delta-method:control ratio, scipy percentile 95% interval}} from scipy. The largest gap between their ends is {{out:delta-method:control largest end gap as a share of the width}} of the width.

For treatment the gap is {{out:delta-method:treatment largest end gap as a share of the width}} of the width. The example asserts a gap under a tenth of the width, and both pass.

**Working rule:** Compute a ratio metric's interval by the delta method, and check it once against a bootstrap that resamples users. Run the check on the full arms when the run allows it, and on a percentile subsample when it does not, and say which the readout relies on.

## The unit of analysis {#the-unit-of-analysis}

Chapter 3 settled the unit that is randomised, which for the reorder button and the free-delivery test is the user. The analysis unit is a separate choice. It is the unit whose values the analysis treats as independent observations. Usually it is the same as the randomisation unit, or a coarser one; the data often come in finer rows, such as sessions, and the analysis can be tempted to count those rows.

Two sessions of one user are not independent draws of that user's behaviour, because the user's habits and spending appear in both. A test that counts each session as a separate observation has more observations than it has independent users. Its intervals are then too narrow, and it flags differences that are not there more often than its level promises.

An A/A test is an experiment in which both groups get the same version, so any difference it finds comes from chance or from a fault in the setup. Repeated, it shows how often the setup reports a winner when there is none. Here the fault to look for is an analysis in the wrong unit, and a run of A/A splits counts the false wins that it causes. Guess first how many of every 1,000 A/A splits a per-session analysis will call a win, when a 5% test should call about 50.

[Example: wrong-unit-aa](../examples/wrong-unit-aa.py)

The 4,000 A/A splits of the `aa-split` population each assign users by a fair coin, and every split is analysed twice on the same metric, orders per session. The first analysis takes users as the units, by the delta method on each user's sums. The second treats every session as an independent observation. The metric and the splits are the same, so the difference between the analyses is the unit.

Analysed per user, the A/A splits gave {{out:wrong-unit-aa:analysed per user}}. A 5% test should flag about 5% of its splits, and the per-user interval contains that rate. Analysed per session, the same splits gave {{out:wrong-unit-aa:analysed per session}}, several times the per-user rate. The simulator's true effect is {{out:wrong-unit-aa:true effect (simulator), orders per session}}, so every one of those wins is false. The per-session analysis calls more than four times the number a 5% test should call.

The simulator explains why the per-session test fails. It gives each user one order rate, which all of that user's sessions share, so a user's sessions move together. Counting each session as a fresh observation gives the test far more independent observations than it has users, and the false wins follow from that. Each split's users average more than twenty sessions over the 14 test days, and the gap grows with both the sessions per user and how alike one user's sessions are. Analysed per user, the estimate's variance, as a multiple of what the per-session analysis assumes, is {{out:wrong-unit-aa:variance ratio, per-user (delta method) over per-session}}.

This is a different problem from [split by session](#split-by-session), where the session is the unit that is randomised and most users see both arms. Here every user sees one arm, and the analysis is what breaks. Chapter 3's [split by session](#split-by-session) assigned sessions, so a per-session analysis there counts the units that were assigned. What it estimates is the effect on a session, for users most of whom met both arms, not the effect on a user who sees one app, which is what the team's decision is about. One user's sessions are still alike there, so its interval has to resample users with all their sessions, for the reason this section gave. `wrong-unit-aa` is the other case: it assigned users and then analysed sessions.

**Working rule:** Analyse a test in the unit it randomised, with one row of sums per randomisation unit. Aggregate finer rows to that unit before the test, as the per-user sums do. A per-session analysis of a test that randomised users is a false-win generator, and a readout should not contain one.

## Capping heavy tails {#capping-heavy-tails}

Some users spend far more than others. The simulator gives its office accounts a heavy tail of basket sizes, and a single large order can move a mean per user. This book's fix is capping. It replaces each value over a threshold with the threshold, for every user-day, before the values are summed. Values at or below the threshold are unchanged.

The threshold is set from history, before the test. Here it is the 99th percentile of user-days with an order in the 28 days before the test, rounded up to a whole cent. That history comes before any exposure, so neither arm can move it.

The cap is set for the free-delivery test and applied to its test days.

[Example: capping](../examples/capping.py)

Revenue per user is computed with and without the cap, with the interval for the difference both ways. The cap is {{out:capping:cap}}. In the test, the example counts user-days over the cap as {{out:capping:user-days above the cap in the test}}, and office accounts are a minority of those. So the cap is a rule about the size of a user-day, not a list of users.

Uncapped, the difference is {{out:capping:uncapped difference}} against a true effect of {{out:capping:uncapped true effect on these users (simulator)}}, with an interval width of {{out:capping:uncapped interval width}}.

Capped, it is {{out:capping:capped difference}} against a true effect of {{out:capping:capped true effect on these users (simulator)}}, with a width of {{out:capping:capped interval width}}. The capped interval is {{out:capping:width of the capped interval as a share of the uncapped one}} as wide as the uncapped one. The point estimate barely moves, and the interval narrows.

Each interval covers its own truth, and both estimates sit below their truths by about the same amount, so on this run the cap narrows the interval without moving the estimate away from its truth.

Capping changes what the metric counts, so the simulator's truth changes too. A capped metric is a different metric with its own truth, and its estimate estimates the capped effect.

The 99th percentile is a judgement, made here, and the example does not test any other percentile. A lower cap would usually narrow the interval further and move the metric further from the uncapped one, and a higher cap would do the reverse. The choice belongs in the plan, with the reason for it.

**Working rule:** Cap a heavy-tailed metric only at a threshold fixed from history before the test. Name the capped metric in the plan as a different metric from the uncapped one, with its own definition, and report the uncapped metric beside it.

## Metrics as code {#metrics-as-code}

A metric's definition should live in one place, and every analysis should read it from there. This book keeps eight of its metrics in `lib/metrics.py`, in a registry named `METRICS`: orders per user, users ordering, sessions per user, orders per session, basket cents per order, revenue cents per user, delivery minutes per order and cancellation rate. Each is one `MetricSpec`, which gives its name, its kind, the columns that it sums and its unit. The ratio analyses in this chapter read the spec rather than re-typing its formula.

[Business Intelligence with Agents](https://rollingedition.com/business-intelligence-with-agents/s/semantic-layer) makes the same argument for a company's queries. A semantic layer is a shared set of definitions, kept between a data warehouse and the tools that query it, that states each metric, dimension and join once. Every report or agent then computes the same metric the same way. The layer also settles each metric's grain and how its ratio is computed. The registry plays that role for a test's analysis.

A second implementation is a useful check on the first. The tea-tasting package, at version {{version:tea-tasting}}, has a ratio metric of its own, `RatioOfMeans`, and it can be run on the same data as the delta method.

[Example: ratio-of-means-check](../examples/ratio-of-means-check.py)

`RatioOfMeans` runs on orders per session for the free-delivery test, and its interval is printed beside the delta method's.

At about 25,000 users per arm the two intervals agree to the printed digits. Tea-tasting's is {{out:ratio-of-means-check:tea-tasting RatioOfMeans 95% interval}}, and the delta method's is {{out:ratio-of-means-check:delta method 95% interval}}. The largest gap between their ends is {{out:ratio-of-means-check:largest gap between the interval ends}}.

Neither interval shows a change in orders per session, yet the simulator planted one. Its true effect is {{out:ratio-of-means-check:true effect (simulator), orders per session}}, inside the interval, close to its upper end: the test is too small to detect a change of that size.

That agreement checks the code, not the method. The two implementations use the same per-user sums and the same delta-method variance, as the example's docstring says, so the check that tests the method is the bootstrap in [the delta-method section](#ratio-metrics-and-the-delta-method).

**Working rule:** Define each metric once, as a registry entry or a semantic-layer definition that every analysis imports. Check any second implementation against the first, and read a match as evidence about the code, not about the metric.

## When metrics disagree in production {#when-metrics-disagree-in-production}

In production a metric is often computed twice. A dashboard computes it from the event log, with its own joins and filters, and the readout of a test computes it from the test's per-user sums. When the two definitions differ in which users count, which orders count as completed or which days fall in the window, the dashboard and the readout report different numbers for what the team takes to be one metric. Nobody has done anything wrong in that case, but the team is now deciding from a number that its dashboard does not show.

The unit can cause the same split. A team that reads sessions in its analysis and users on its dashboard has two metrics under one name. The per-session analysis in [the unit of analysis](#the-unit-of-analysis) is the clearest case, because it also makes false wins at several times the rate that a 5% test promises.

Three habits keep the two together. The plan names the unit and the window of each metric, so the analysis and the dashboard can be compared on the same definition. The arm counts from the dashboard and from the readout are compared for one test before the readout is read, and a difference in counts is a split problem first. And a change to a metric's definition during a test is a new plan, because the metric that the arms were compared on has changed.

## Decisions on metrics {#decisions-on-metrics}

- **Orders per user stays the primary metric of both tests.** This chapter reads no decision from either; [chapter 8](#test-many-metrics-and-variants) reads the reorder button's guardrails.
- **The free-delivery guardrails are delivery minutes per order, cancellation rate and revenue per user, with margins of one minute, 0.005 and minus 2%.** Each margin is fixed in the plan before the test's data arrive.
- **Basket cents per order and orders per session are other metrics, read and reported, never decided on.** A team that wanted to decide on either would make it a guardrail in the plan before the data arrive.
- **The analysis unit is the user, the unit that was randomised.** One row of sums per user enters each interval.
- **A ratio's interval comes from the delta method, and a bootstrap over users checks it.**
- **The cap is the 99th percentile of user-days with an order in the history before the test.** It is a judgement, and the capped metric is named as a different metric from the uncapped one.

A metric's kind sets how its interval is computed, and its analysis unit sets which observations count as independent. The guardrails and their margins are the plan's to fix before data, and a team that does so can read a ratio's interval, check it, and keep its readout to the unit that was randomised. [Chapter 6](#reduce-variance-with-what-you-knew) shrinks these intervals with what the team knew before the test.
