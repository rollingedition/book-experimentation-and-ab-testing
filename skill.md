---
description: Runs an online controlled experiment (an A/B test) from plan to call. Assigns users by hash and checks the split, sizes the test, computes intervals for ratio, capped and CUPED-adjusted metrics, corrects for many metrics, variants and early looks, and ends in a ship, iterate or stop decision. Use when designing, analysing or reading a product experiment.
---

## Plan the test before any data arrive

1. Write the question, the unit that is randomised, one primary metric, each guardrail with its margin and the direction in which it gets worse, the decision rule, and the date of the one read into a plan file. Follow [Decisions for the first test](#decisions-for-the-first-test) and [Name one primary metric before the test](#one-primary-metric-decided-first).
2. Write the salt, the users per arm, the minimum detectable effect and the duration in whole weeks into the same plan, as the sizing procedure below computes them.
3. Write every covariate with its window, every planned look with its spending method, and the correction for each family of metrics into the plan.
4. Write what each user is told, the harm the team checks for during the test, and who reviews the design, as [Experiments on people](#experiments-on-people) sets out.
5. Check the plan: it names one primary metric, one rule with a line for every outcome, a read date, and the three ethics items in step 4. If any is missing, fix the plan and do not assign a user.

## Assign users by hash and check the split

1. Pick the unit that the decision is about, following [Pick the unit of randomisation](#pick-the-unit-of-randomisation).
2. Assign each user by a salted SHA-256 hash of the user ID into 10,000 buckets, control in the lower half, as [Hash users into arms](#hash-users-into-arms) and [assign-by-hash](examples/assign-by-hash.py) show. Keep the salt fixed for the life of the test.
3. If the test shares users with other tests, put it in a layer: give each layer one salt and each experiment in it its own range of the layer's buckets, as [Who counts as in the test](#who-counts-as-in-the-test) sets out. Never give two layers the same salt.
4. Count the assigned users per arm, and the exposed users per arm if exposure is logged. Compute a chi-square test of the counts against the planned shares, as [srm-check](examples/srm-check.py) does, following [Check the split](#check-the-split).
5. If the p-value is below 0.001, stop the read. Find the cause, as [The planted crash](#the-planted-crash) does: count assigned against exposed users per platform, app version and arm, and look at the cell with the largest gap. Write the cause into the readout first.
6. Estimate on all assigned users, not only exposed ones, as [Decisions on assignment](#decisions-on-assignment) requires.
7. To ramp up, ramp on one salt with nested thresholds that grow into the treatment range, as [Ramp up in steps](#ramp-up-in-steps) sets out. At each step, check the exposed split and count treated users' exposure by platform and app version. Hold the ramp when p is below 0.001 or when a cell of treated users logs no exposure, as [ramp-catches-crash](examples/ramp-catches-crash.py) shows.

## Size the test and compute its minimum detectable effect

1. Take the planning mean and standard deviation of the metric from history, over the planned window.
2. Compute users per arm with [Sample size by formula](#sample-size-by-formula): two-sided 5% level, 80% power, with the standard deviation and the effect to detect.
3. Check the formula against a second library once, as [sample-size-by-hand](examples/sample-size-by-hand.py) does: pass it the planning mean and standard deviation, not the test's data. If the two disagree, use neither number until the cause is found.
4. State the minimum detectable effect as a relative effect of the planning mean, to one decimal place, as [What a test must detect](#what-a-test-must-detect) does.
5. Round the duration up to whole weeks and write it in the plan. A longer window changes the planning mean and standard deviation, so size the test again from a pre-period window of the new length, as [Whole weeks and the plan](#whole-weeks-and-the-plan) sets out. A metric with no weekly cycle may run in days if the plan says so. If the users are short, lengthen the window and size again, or widen the population; do not change the effect to detect.
6. Read a significant result from a small test with its interval and its size, as [Underpowered tests exaggerate](#underpowered-tests-exaggerate) shows, using [underpowered-wins](examples/underpowered-wins.py).

## Compute a ratio metric's interval with the delta method

1. Check the split on this analysis's counts, as [Check the split](#check-the-split) sets out; stop if p is below 0.001.
2. Set the analysis unit to the randomised unit, and sum the numerator and the denominator per user, as [The unit of analysis](#the-unit-of-analysis) requires.
3. Define the metric once, in a registry that every analysis imports, as [Metrics as code](#metrics-as-code) sets out.
4. For each arm, take the ratio of the summed numerator to the summed denominator, and compute its variance by the delta method, as [Ratio metrics and the delta method](#ratio-metrics-and-the-delta-method) and [delta-method](examples/delta-method.py) show.
5. Take the difference of the two ratios and its 95% interval from the delta method.
6. Check the interval once with a percentile bootstrap that resamples users, never sessions or orders within a user, on the full arms or a subsample. Say which the readout relies on. If the two intervals disagree on direction or on whether zero is excluded, report both and decide from neither until the cause is found.
7. Cross-check the ratio with [ratio-of-means-check](examples/ratio-of-means-check.py), if a library computes it. A match shows that the code agrees, not that the method is right.

## Cap heavy tails

1. Check the split on this analysis's counts, as [Check the split](#check-the-split) sets out; stop if p is below 0.001.
2. Compute the cap from history before the test only: the 99th percentile of user-days with an order, as [Capping heavy tails](#capping-heavy-tails) sets out.
3. Apply the same cap to both arms, and recompute the difference and its interval, using [capping](examples/capping.py).
4. Name the result as a different metric from the uncapped one in the plan. Write the percentile into the plan with its reason, since choosing it is a judgement. Report the uncapped metric beside the capped one, each with its interval.

## Reduce variance with a pre-test covariate

1. Check the split on this analysis's counts, as [Check the split](#check-the-split) sets out; stop if p is below 0.001.
2. Use a covariate measured before the first day of assignment, with its window ending the day before the test, as [A covariate measured before the test](#a-covariate-measured-before-the-test) sets out.
3. Compute θ, the slope of the outcome on the covariate. Centre the outcome and the covariate on each arm's own mean, then take one slope over both arms together: the covariance over the variance of the centred covariate. The difference between arms then cannot enter θ. Subtract θ times the covariate centred on its mean over all users, following [Adjust with CUPED](#adjust-with-cuped) and [cuped-by-hand](examples/cuped-by-hand.py).
4. Compute the adjusted difference and its interval, and keep the unadjusted estimate with its interval beside it. When the two differ a lot, look at the covariate's gap between the arms and report it with the result.
5. Cross-check with the regression in [Check the adjustment with a regression](#regression-adjustment), using robust errors. Say whether the arms share one slope, and centre the covariate on its overall mean.
6. If the covariate could have moved after the change began, drop it. Run [post-assignment-covariate](examples/post-assignment-covariate.py) to see the bias, and follow [What must never be a covariate](#what-must-never-be-a-covariate).

## Stop early with planned looks or an always-valid test

1. Choose one rule in the plan. If the days to look are known, use planned looks; if a read may come on any day, use an always-valid test.
2. For planned looks, spend the level across the looks with an O'Brien-Fleming-type or Pocock-type spending, and find each boundary from the test's own correlation, as [Planned looks and alpha spending](#planned-looks-and-alpha-spending) and [group-sequential](examples/group-sequential.py) show.
3. For reads on any day, use a mixture always-valid test, as [Always-valid tests](#always-valid-tests) and [msprt](examples/msprt.py) show. Accept its lower power and its wider interval at the planned end. Retuning the prior scale does not close the gap, so fix the scale at the planned effect in the plan and do not change it. Size the test with the power that [What each rule costs](#what-each-rule-costs) gives, or choose planned looks if that power is too low.
4. Check the rule before the data. Before the data arrive, simulate A/A paths with the planned looks and the chosen boundaries or bound, as [group-sequential](examples/group-sequential.py) and [msprt](examples/msprt.py) do. Check that the false-win share's interval contains or lies under the level. If it lies above, fix the boundaries, not the data.
5. Do not change the looks or the rule after the data arrive.

## Read a Bayesian posterior without excusing peeking

1. Check the split on the counts this analysis reads, following [Check the split](#check-the-split). If p is below 0.001, stop and find the cause before any posterior.
2. Write the prior into the plan, from earlier tests where they exist, as [A prior from many tests](#a-prior-from-many-tests) and [upworthy-prior](examples/upworthy-prior.py) show. A prior from many earlier tests also pulls the largest raw effects back, as the winner's curse predicts.
3. Compute the chance that the treatment is better and the expected loss with [beta-binomial](examples/beta-binomial.py), reading them as [Reading the odds](#reading-the-odds) explains.
4. If a chance threshold, such as 95%, is to stop the test, it is a stopping rule. Do not read the chance every day and stop at the first pass: read daily, it stops far more A/A tests than the level. Plan its looks, or use the always-valid bound above, and check its A/A rate with [bayesian-peeking](examples/bayesian-peeking.py), following [Stopping at a 95% chance](#stopping-at-95-percent-chance).

## Correct for many metrics and variants

1. Check the split on this analysis's counts, as [Check the split](#check-the-split) sets out; stop if p is below 0.001.
2. Name each family in the plan: every metric where any one win would change the decision, and every variant against control.
3. Correct each family with Bonferroni, Holm or Benjamini–Hochberg, named in the plan, as [Correcting for many tests](#correcting-for-many-tests) sets out. Bonferroni and Holm control the chance of any false win; Benjamini–Hochberg controls the share of false wins among the wins.
4. Adjust the family's p-values as [correction-checks](examples/correction-checks.py) does, and compare the corrected count of wins with the uncorrected count.
5. For several variants, report each comparison with Bonferroni intervals beside Holm-adjusted p-values. A variant that Holm cannot separate from control is not shown to be the same as control; write that into the readout with its interval. Divide the level by the number of comparisons when sizing, as [Three variants at once](#three-variants-at-once) and [three-variants](examples/three-variants.py) show.
6. Do not report a metric outside the plan's families as a win. Read it as the reason for the next test. If it is later used to decide, it joins a family and is corrected.

## Pass guardrails by non-inferiority

1. Set each guardrail's margin in the plan before the data arrive, with the direction in which the metric gets worse.
2. Take the bad end of the guardrail's two-sided 95% interval for treatment minus control: the upper end where higher is worse, the lower end where lower is worse. Compare it with the margin. That is a one-sided test at 2.5%, as [Guardrails as non-inferiority](#guardrails-as-non-inferiority) sets out.
3. A guardrail passes when its bad end lies inside the margin written in the plan. Check the arithmetic with [guardrail-non-inferiority](examples/guardrail-non-inferiority.py), and for a lower-is-worse guardrail, [readout](examples/readout.py).
4. A failed guardrail gives stop when the primary's interval is above zero, as [A decision rule for many metrics](#a-decision-rule-for-many-metrics) shows. Do not drop the guardrail or widen its margin afterwards.

## Check segments

1. Check the split on this analysis's counts, as [Check the split](#check-the-split) sets out; stop if p is below 0.001.
2. Name the segments in the plan before the data, and test each at the plan's level, as [Effects in segments](#effects-in-segments) sets out.
3. If you search across segments, correct the search with Holm before you report any segment, as [segment-search](examples/segment-search.py) does.
4. Treat each segment finding that survives as a hypothesis for a new test, not a result.

## Decide when a bandit fits

1. Use a bandit only where the orders lost during the test are the cost that matters, as [Bandits against a fixed split](#bandits-against-a-fixed-split) explains.
2. Compare the orders lost and the bias of the naive estimate under both designs, as [bandit-vs-fixed](examples/bandit-vs-fixed.py) does.
3. Do not read a bandit's usual (Wald) interval as a 95% interval, and do not report its estimate as a fixed split's. Label both as naive.
4. If the decision must be defended, run a fixed split and decide from its interval.

## Handle novelty and long-run effects

1. Name the test window in the readout. Report the estimate under that window, counting days from each user's first exposure, as [effect-by-exposure-day](examples/effect-by-exposure-day.py) does. Single days are too noisy to show a novelty or primacy shape ([Novelty and primacy](#novelty-and-primacy)).
2. If the effect may differ over the long run, name a holdout or a surrogate in the plan before the test, and check it as [Holdouts and surrogates](#holdouts-and-surrogates) describes. For a surrogate, write its condition into the plan: the primary outcome must be independent of the treatment once the surrogates are known.
3. Say in the readout that the two-week estimate is a read of that fortnight and that the long run may differ. Do not extrapolate it. For the long run, use the holdout or surrogate from step 2. [two-week-vs-long-run](examples/two-week-vs-long-run.py) shows that a longer window of the same users is no separate check.
4. Label a user-level estimate as the user-level effect, and read a ship decision against the global effect, with [user-level-vs-global](examples/user-level-vs-global.py).

## Design a cluster or switchback test with a wash-out

1. For a market-wide change, randomise cities and count them. Compute the design effect and the cities per arm with [cluster-power](examples/cluster-power.py), following [Cities as clusters](#cities-as-clusters). More weeks do not add cities.
2. For a switchback, draw blocks of city and day, analyse them within city and day, and take the randomisation p-value from re-drawing the schedule, as [Switchbacks](#switchbacks) and [switchback](examples/switchback.py) show.
3. If a block's arm can act on the next block, drop the start of each block that follows a switch, from the analysis, following [Carryover and wash-out](#carryover-and-wash-out). This removes carryover bias at a cost in data. Write the length of the drop into the plan, and print the share of orders it removes beside the estimate. [carryover](examples/carryover.py) shows the bias on a model with a known truth.
4. Report the block count, the interval and the randomisation p-value together.

## Trigger the analysis and correct for dilution

1. Check the split on the assigned and the triggered counts, as [Check the split](#check-the-split) sets out; stop if p is below 0.001 on either.
2. Define the trigger, the event that puts a user into the analysis, in the plan. Build it only from events the change cannot alter, logged in control too. Analyse the triggered users, and analyse all assigned users beside them, as [Trigger the analysis on the stock-out](#trigger-on-the-stock-out) sets out.
3. Dilute an absolute per-user effect by multiplying it by the triggered share. Do not multiply a relative effect by that share, because its base changes. [triggered-vs-all](examples/triggered-vs-all.py) prints both.
4. Give a ratio metric its own dilution formula, not the share.
5. Never report the triggered effect as the product's effect. The effect on all assigned users is the diluted one.

## Read the readout and make the call

1. Run the split check with [srm-check](examples/srm-check.py) first. If p is below 0.001, stop the read, as the assignment procedure above says.
2. Check covariate balance by printing the standardised difference for each covariate. If one stands out, report it with the result; the adjustment the plan fixed still decides. Then read the adjusted primary with its interval and n, following [The readout](#the-readout) and [readout](examples/readout.py).
3. Read each guardrail against its margin, and the primary against zero.
4. Apply the decision rule line by line, in order: ship if the primary's interval is above zero and every guardrail is inside its margin; iterate if the primary is positive but its interval includes zero; stop otherwise. A primary whose interval is above zero with a guardrail outside its margin gives stop, as [A decision rule for many metrics](#a-decision-rule-for-many-metrics) shows.
5. Record the word the rule gives, even when it is stop. Name what the readout cannot see before any decision to ship.
6. Do not choose the adjustment, the line or the read date after the numbers are in. If the unadjusted and adjusted readings give different words, record the word from the adjustment the plan fixed.

## Test a model-backed feature

1. Carry refunds, serving cost and latency as guardrails, each with the metric that measures it and its margin, written into the plan, as [Guardrails for model features](#guardrails-for-model-features) sets out. A model whose primary is clear does not ship while a guardrail fails its margin.
2. Read the offline gain beside the online effect, each with its interval and n, and name what each measures, as [Offline accuracy against online effect](#offline-accuracy-against-online-effect) shows with [offline-vs-online](examples/offline-vs-online.py). An offline gain is a reason to run the test, not to ship.
3. Read the triggered effect and the effect on all assigned users, as the trigger procedure above sets out.
