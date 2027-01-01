---
chapter_id: size-a-test-before-it-starts
---

# Size a test before it starts

Before a test starts, a team can compute the users it needs, by formula and by simulation, check that number against two libraries, say what a given size can detect, and see why a small test's wins are exaggerated.

Chapter 1's reorder-button test ran on 40,000 users, and it was never sized. Those users were drawn before the test from people with a session in the 28 days before it, and [what is still rough](#what-is-still-rough) says that 40,000 is "a number set without a calculation". Nobody had asked what those users could detect. Without that answer, a team learns whether its test could have seen the change only after the test has run.

This chapter answers the question before the test, and then sizes the next test the team plans, `free-delivery-threshold`, which lowers the basket value for free delivery from 3,500 to 2,500 cents and has no users yet. It needs three quantities that trade against each other: the users per arm, the smallest true effect the test is sized to detect, and how often the test detects that effect when it is there. The first sections take each in turn. The later ones show what a test does when it is smaller than its plan, and what a team should write down before the data arrive.

## What a test must detect {#what-a-test-must-detect}

The reorder button's question has two parts. How large a change would matter to the team? And could a test with 40,000 users see a change of that size if it were there?

Think of an estimate as a number that moves from one run of the same test to the next, as [chapter 2](#tell-a-difference-from-noise) shows. A change that is large compared with that movement stands out. A change that is small compared with it does not stand out, however carefully the test is run. A sizing fixes how many users it takes for a change of a given size to stand out.

Three terms carry the argument. Power, in statistics, is the chance that a test detects a real effect of a given size. It grows with the number of independent observations, and a test with low power will often miss an effect that is there. It is one minus β, where β is the type II error rate that [chapter 2](#tell-a-difference-from-noise) defines.

The minimum detectable effect (MDE) is the smallest real effect that a test, given its size and significance level, has a good chance of detecting, usually 80%. Choosing it first lets a team work out how many users the test needs. The level, written α, is also defined in chapter 2. This chapter keeps it at 5% and sizes at 80% power.

The third term is what a sizing usually solves for. The sample size is the number of users or items in an experiment, given for each group or in total, so check which. It should be chosen beforehand, large enough to give the test a good chance of detecting the smallest effect that would matter. In this book's sizing, it is the number of users per arm that gives the test that power at that MDE.

Fix any two of the three and the third follows. A test with 80% power and a 5% level has an MDE that, for a given metric's spread and mean, depends only on its users per arm. A team that wants a particular MDE gets its users from the formula in the next section.

The MDE is often misread, so two misreadings are worth naming. The MDE is not the effect the team expects. It is the smallest effect the test can see at its size, and a plan that sizes for a 5% effect has not predicted a 5% effect. And power is not a single number for all effects. It is defined at one true effect, and a smaller true effect gives less power at the same size.

The `reorder-button` test's 40,000 users are 20,000 per arm, which is the size this chapter's first example checks. The next section computes what that size detects.

## Sample size by formula {#sample-size-by-formula}

A team that has an effect to detect needs the users per arm for it, and for a difference in means the formula gives that directly.

The reason the formula looks the way it does is the spread of one user's outcome. More spread means more users to see the same change. A smaller change also needs more users, and the change enters squared: halving the effect needs four times the users per arm. The formula writes both facts in one line:

```
n = 2 × (z_(α/2) + z_β)² × σ² / Δ²
```

Here σ is the standard deviation of one user's outcome, Δ is the absolute effect to detect, and z_(α/2) and z_β are the upper normal quantiles for the two-sided level and for the power, 1.96 and 0.84 here. The 2 comes from the two arms. Each arm's mean has variance σ² divided by its users, so the difference of two arms has variance 2σ² divided by the users per arm, and its square root is the standard error that [chapter 2](#tell-a-difference-from-noise) builds. The book states its MDE as a relative effect, so Δ is that relative effect times the planning mean: the control mean expected before the test, here the pre-period's.

Two books the reader may know write this formula in other forms. [A Primer on Search Relevance](https://rollingedition.com/primer-on-search-relevance/s/size-tests-with-power) gives Kohavi and colleagues' rule of thumb for two groups at 95% confidence and 80% power: about 16 σ² over Δ², with σ and Δ written as here. Its 16 is this formula with the quantile terms rounded into one coefficient, so the two agree. The paired case is different. [Evaluating LLM Applications](https://rollingedition.com/evaluating-llm-applications/s/how-many-questions) sizes a comparison in which each question is scored in both arms. There the variance is that of one question's paired difference, which already counts both arms, so no 2 appears; pairing saves questions only as far as a question's two scores move together. It answers a different design. This chapter's arms are unpaired: each user is in one arm, and so the formula carries the 2.

The formula's answer for the reorder button's metric, its check against a second library, and the sizes of the other tests in the case all come out of one example.

[Example: sample-size-by-hand](../examples/sample-size-by-hand.py)

The plan's mean and standard deviation come from the 28 days before any test, split into two 14-day windows so that each matches the 14 days the test reads. The two halves give one mean and one standard deviation of orders per user over a 14-day window. The mean is {{out:sample-size-by-hand:pre-period, orders per user over 14 days, mean}} orders per user and the standard deviation is {{out:sample-size-by-hand:pre-period, orders per user over 14 days, SD}}. A 5% relative effect is {{out:sample-size-by-hand:effect to detect, orders per user}} orders per user.

For means, a 5% relative effect at 80% power needs {{out:sample-size-by-hand:means, users per arm, formula}} users per arm. Solving the same equation with statsmodels' `NormalIndPower`, which works in the standardised effect (the effect divided by σ), gives {{out:sample-size-by-hand:means, users per arm, statsmodels}} per arm. The example asserts that the two agree, so a change to either fails the run.

The same question for a rate uses the share of users with at least one order in the window. That share is {{out:sample-size-by-hand:rate, users ordering in 14 days, before the test}} before the test, and a 5% relative effect on it needs {{out:sample-size-by-hand:rate, users per arm for a 5% relative effect}} users per arm. The formula for a rate uses the rates' binomial variances, pooled under no effect and separate under the effect, not a single standard deviation, so its number is not a like-for-like comparison with the mean's.

`free-delivery-threshold` is planned at {{out:sample-size-by-hand:free-delivery-threshold, users planned, both arms}} users, both arms together. At 5% and 80% power, the formula needs {{out:sample-size-by-hand:free-delivery-threshold, users needed for 5% at 80% power, both arms}} users in total, so the plan's users cover it, with the formula's figure rounded up to the next thousand, because a random split rarely puts exactly half the users in each arm. [Chapter 5](#choose-and-compute-the-metrics) starts from that plan.

The `reorder-button` test is the case that was never sized. Its 20,000 per arm can detect a relative effect of {{out:sample-size-by-hand:reorder-button, minimum detectable effect at 20,000 per arm, relative}} at 80% power. Its power for a 5% effect on the planning mean is {{out:sample-size-by-hand:reorder-button, power for a 5% effect on the planning mean at 20,000 per arm}}, so a test this size would find that effect in most runs but not in all of them. The [decisions for the first test](#decisions-for-the-first-test) rested on a number nobody had computed, and this is the number.

The library check runs the other way. tea-tasting's `Experiment.solve_power`, asked for the relative effect that 80% power detects on the users of `free-delivery-threshold`, returns {{out:sample-size-by-hand:tea-tasting, relative effect detectable at 80% power}}. That is not the 5.0% this chapter plans on, and the gap is not a disagreement. tea-tasting computes the relative effect against the mean of the data it is given, here both arms of the test, whose mean is {{out:sample-size-by-hand:tea-tasting, test data (both arms), orders per user over 14 days, mean}} against the planning mean given above, so the same absolute effect is a smaller relative one. The test's SD, {{out:sample-size-by-hand:tea-tasting, test data (both arms), orders per user over 14 days, SD}}, is a little higher than the plan's, which on its own would raise the figure. Given the pre-period's data for the same number of users, the library returns {{out:sample-size-by-hand:tea-tasting, relative effect detectable at 80% power, pre-period data at 50,000 users}}, the formula's figure.

Later chapters reuse this equation. [Chapter 6](#reduce-variance-with-what-you-knew) shrinks σ with pre-test history, which is how it saves users. [Chapter 7](#stop-early-without-fooling-yourself) reports each stopping rule's power at these users and this MDE. [Chapter 8](#test-many-metrics-and-variants) applies it at half the level, and [chapter 9](#cities-as-clusters) with a design effect, for a test that assigns whole cities.

## Power by simulating the app {#power-by-simulating-the-app}

The formula gives an answer under an assumption that the difference in means is close to normal. A simulation answers the question directly: of many tests of a given size, how many come out significant when the change is there?

Each simulated test draws its users with replacement from the population of [the reorder button's test](#test-one-change-on-the-app). Control draws come from every sampled user's simulated orders without the change, and treatment draws from their orders with it. Every test is therefore a fresh sample of that population, and the spread of the estimates is the sampling spread of a test with that many users. The simulator's own randomness is fixed in the pool, so the runs differ only by which users the draws pick.

The share of 1,000 simulated tests that come out significant, at three sizes, sits beside the formula's power at the same sizes.

[Example: power-by-simulation](../examples/power-by-simulation.py)

The printed truth is the effect the simulator was built with, its expected value: {{out:power-by-simulation:true effect (simulator)}}, which is {{out:power-by-simulation:true effect (simulator), relative}} relative.

The share of significant tests rises with the users per arm, from {{out:power-by-simulation:significant at 20,000 per arm, share of 1,000 simulated tests}} at 20,000 per arm to {{out:power-by-simulation:significant at 40,000 per arm, share of 1,000 simulated tests}} at 40,000. The formula gives {{out:power-by-simulation:formula power at 20,000 per arm}} and {{out:power-by-simulation:formula power at 40,000 per arm}} at those sizes. Each simulated share lies within five points of the formula, which the example asserts. The middle size, 25,000 per arm, is the planned size of `free-delivery-threshold`.

{{fig:power-against-users}} draws the formula's curve from 5,000 to 50,000 users per arm, the three simulated shares, and a dashed line at the planned {{out:power-by-simulation:planned size, free-delivery-threshold, users per arm}} per arm. The formula's power rises from {{out:power-by-simulation:formula power at 5,000 per arm}} at 5,000 users per arm to {{out:power-by-simulation:formula power at 50,000 per arm}} at 50,000, climbing fastest below 20,000 and flattening as it nears full power.

![Power against users per arm: a formula curve rises with users, and three simulated shares lie near it, with the planned size marked.](../examples/figures/power-against-users.svg "Power against users per arm, with the planned size marked")

For this pool the simulation and the formula agree. The simulation needs no assumption about that shape, so it can size a test whose analysis has no formula, provided the test inside the loop is the one the real test will use.

## Variances from real metrics {#variances-from-real-metrics}

The simulator gives one set of spreads, and they are its own. A team sizing a test needs spreads from metrics that real apps measure. The ASOS Digital Experiments Dataset is a public archive of such metrics. [Liu and colleagues (2021)](https://arxiv.org/abs/2111.10198) describe it: results from real online experiments run by ASOS.com, the online fashion retailer. The archive holds {{out:asos-variances:series (experiment, variant, metric)}} series, each one an experiment's variant and one of four metrics, across {{out:asos-variances:treatments (experiment and variant)}} treatments. The dataset's documentation gives each metric's type (binary, count, count, non-negative real) but not its name or unit, so this chapter numbers them 1 to 4.

Each series is a sequence of checkpoints. The paper describes the checkpoints as cumulative from the start of the experiment, but not every series behaves that way. In {{out:asos-variances:series where the treatment count falls at a time point}} of the {{out:asos-variances:series (experiment, variant, metric)}} series the treatment count falls at a checkpoint. So the example never adds rows down a series. It reads each series at its own final checkpoint, and it says so in its docstring.

For each metric, the example gives the median of the control arm's per-user variance across its series, and the users per arm that a 1% relative effect would need at 80% power from that variance.

[Example: asos-variances](../examples/asos-variances.py)

Some series lose their variance, and the example counts how many before it reads any series. The dataset has {{out:asos-variances:series (experiment, variant, metric)}} series in all, and the counts here are of series, with treatments in brackets. Empty variance cells at some checkpoint leave {{out:asos-variances:series with a missing variance at some time point}} with a gap. Read only at the final checkpoint, the example skips {{out:asos-variances:series skipped, no control variance at the final time point}}, because their control variance is empty there. That leaves {{out:asos-variances:series used}} series at their final checkpoint. The datasheet's own count is 5 of its treatments with missing variances. The final-checkpoint skips touch 5 treatments and the gaps at any checkpoint touch 12, and the datasheet does not say which of the two it counts, so this chapter reports both.

The spreads differ by metric, and so do the users they need. The median variance for metric 1 is {{out:asos-variances:metric 1, median per-user variance over 99 series}}, and the median of the series' users per arm for a 1% relative effect is {{out:asos-variances:metric 1, median users per arm for a 1% lift at 80% power}}. For metric 4 the median variance is {{out:asos-variances:metric 4, median per-user variance over 94 series}}, and the same effect needs {{out:asos-variances:metric 4, median users per arm for a 1% lift at 80% power}}. The effect is relative, so these counts depend on each metric's mean as well as its spread; a plan takes the variance and mean of its own metric.

The archive has no known true effect for any of its series, so nothing here checks a test. These are planning spreads. They tell a team what a metric like these costs in users, and they do not say that any treatment in the archive worked or failed.

## Whole weeks and the plan {#whole-weeks-and-the-plan}

A test's length is the last sizing decision, and it is the one most often set by the calendar. The book's convention is whole weeks, and we recommend it for a reason that comes from the app rather than from the formula. In the simulator's app, the busiest weekday is {{out:sample-size-by-hand:pre-period, busiest weekday, orders per user per day}} orders per user per day and the quietest {{out:sample-size-by-hand:pre-period, quietest weekday, orders per user per day}} orders per user per day, so a test that ends mid-week reads a different mix of weekdays from one that ends on a Sunday. Whole weeks give an estimate that describes a full week of the app.

The planning window in [the sample-size example](#sample-size-by-formula) is also whole weeks. Its two 14-day halves of the pre-period give the standard deviation and the mean, and each half holds every weekday twice, as the test does, so the planning mean and the test's mean describe the same mix of days. The planning halves and the test both start on a Monday (checked: {{out:sample-size-by-hand:planning halves and test start on a Monday}}), so the plan's MDE and its users refer to one window.

A longer test changes the window, so the plan reads its mean and standard deviation over a pre-period window of the new length and sizes again. To get more users, the team widens the population.

**Working rule:** Choose the duration in whole weeks, at least one, and write it into the plan with the users, the MDE and the power, for every plan. A metric with no weekly cycle may run in days, but the plan says so. Then check the users with the formula.

## Underpowered tests exaggerate {#underpowered-tests-exaggerate}

A test with too few users for its MDE can still come out significant, and when it does, its estimate is likely to be too large. Make a guess first: among the significant results from 2,500 users per arm, how far past the true effect will the average one land?

Two errors name what happens. A type M error, where M stands for magnitude, is a statistically significant estimate that exaggerates the true effect. The lower a test's power, the larger the exaggeration tends to be, so a win from a small test usually promises too much. The exaggeration is measured as the mean significant estimate, using the signed estimates, divided by the true effect, so a value of 2 means that the significant estimates average twice the effect.

A type S error, where S stands for sign, is a statistically significant estimate that points the wrong way, such as a gain from a change that does harm. It's rare when a test has enough users, and becomes more likely as the test's power falls.

[Gelman and Carlin (2014)](https://doi.org/10.1177/1745691614551642) define both errors for significant results and show that exaggeration grows as power falls. Their exaggeration ratio averages the estimates' absolute values, so it differs from this book's only when some estimates have the wrong sign. The [Primer](https://rollingedition.com/primer-on-search-relevance/s/size-tests-with-power) quotes Kohavi and colleagues to the same effect: a significant finding from a low-power test is likely to highly exaggerate the effect's size.

The mechanism is short. A small test is significant only when its estimate happens to be large, so the estimates that clear the threshold are the large ones. The simulation shows how large.

[Example: underpowered-wins](../examples/underpowered-wins.py)

The smaller the test, the further its significant estimates overshoot. The run has 1,000 simulated reorder-button tests at each of 2,500, 5,000, 10,000 and 25,000 users per arm, measured against the effect the simulator was built with, {{out:underpowered-wins:true effect (simulator)}}. At 2,500 per arm, the significant tests number {{out:underpowered-wins:significant at 2,500 per arm, of 1,000 tests}}, and their mean is {{out:underpowered-wins:mean exaggeration, significant tests at 2,500 per arm}}, as a multiple of the true effect. At 25,000 per arm the mean is {{out:underpowered-wins:mean exaggeration, significant tests at 25,000 per arm}}. The small tests' wins are the ones to distrust, because they overstate the effect by the most.

The sign is the other error. Among the significant estimates at 2,500 per arm, the wrong sign is {{out:underpowered-wins:wrong sign among significant tests at 2,500 per arm}}. At 5,000 per arm it is {{out:underpowered-wins:wrong sign among significant tests at 5,000 per arm}}, and at 25,000 per arm it is {{out:underpowered-wins:wrong sign among significant tests at 25,000 per arm}}. These runs have one true effect and one pool, so the counts describe this effect and not a general rate for small tests.

The 25,000 line is the free-delivery plan's per-arm size, and the smaller sizes show what an underpowered test looks like. The run shows the effect of size.

## When a test is sized too late {#when-a-test-is-sized-too-late}

The sizing so far assumes the plan is written before the data arrive. In practice it is often written after. A team that has a result in hand is tempted to choose its MDE from the result, so that the test appears to have been sized for the effect it found.

That turns the MDE from a plan into a description of the test that happened. A test with 20,000 users per arm has an MDE of {{out:sample-size-by-hand:reorder-button, minimum detectable effect at 20,000 per arm, relative}} on the `reorder-button` test, as [the sample-size example](#sample-size-by-formula) computes, and a team that writes a target below the MDE after the data is claiming a power that the test did not have when it started. The result that clears its threshold in a small test then looks like a win that the team designed, when [the section on underpowered tests](#underpowered-tests-exaggerate) shows that the significant results of small tests are the ones most overstated.

The fix is in the order of work. Write the users, the MDE and the power in the plan before the test starts, and when the data arrive, read the test's interval together with its size. The readout reports the MDE that the plan wrote down, not one computed from the result.

## Decisions on sizing {#decisions-on-sizing}

The chapter makes five decisions, and the book uses them throughout.

- Size every test before it starts, from the planning standard deviation and mean taken from history, and write the users, the power and the MDE in the plan. The book sizes two-sided at a 5% level and 80% power.
- State the MDE as a relative effect of the planning mean, to one decimal place, as the sized plans do.
- Compute the users with the formula, and check it against a second library once for each plan. Give the library the planning data, because a library that reads the test's own data divides by a different mean.
- Choose the duration in whole weeks, and write it in the plan.
- Do not read an MDE as the effect the team expects, and do not take a significant result from a small test at face value. Read its interval with its size.

A test is sized for the smallest effect that would change the decision, before any data arrive, and a test too small for the true effect overstates the effects it finds significant. The next chapter picks and computes the metrics that the decision rests on, for the test this chapter sized.

**Working rule:** Before the test starts, compute the users for the smallest effect that would change the decision. If the users are not there, lengthen the window, which changes the planning mean and SD, or widen the population, and leave the MDE as it was written.
