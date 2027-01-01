---
chapter_id: stop-early-without-fooling-yourself
---

# Stop early without fooling yourself

The product lead has asked for a dashboard that shows every running test's p-value each morning, so that a winner can ship the day it appears. Each morning's read is a look at the test, and each look is a chance to stop it. This chapter measures what that does to a test with no change in it, and sets out ways to look that keep the false wins at the level the team chose. Each way is a rule written before the data arrive, and each has a cost that the chapter prints. The last part reads a Bayesian posterior as a probability, and shows that a stopping rule built on it still needs the same care.

## Peeking at an A/A test {#peeking-at-an-a-a-test}

If a team reads a running test every day and stops at the first significant result, how often does it stop on a difference that isn't there? An A/A test answers that question. Both of its arms get the same app, so every significant result in it is a false win.

A test read once, at its planned end, is significant by chance about as often as the level allows, as [chapter 2](#a-a-tests-and-the-level) showed. [Chapter 1](#what-is-still-rough) named the gap that this chapter fills: its own test was read once, after its last day, and nothing yet said what an earlier look would cost. Peeking is checking an experiment's results while it is still running and stopping as soon as they look significant, with a test planned for a single look. Each extra look is another chance to be fooled by noise, so false positives become more common. A test read every day for two weeks gets fourteen such chances, and the question is how far they add up. Peeking is one form of optional stopping, in which the decision to stop depends on what the looks showed. The [Primer on Search Relevance](https://rollingedition.com/primer-on-search-relevance/s/aa-tests-with-peeking) has a section on A/A tests with peeking. This section counts the looks and the share of tests that stop on them, in a run of simulated tests.

Before you read the run, predict two shares. Out of many A/A tests, what share is significant at the end of a fourteen-day test? And what share is significant at any of its fourteen daily looks? Are the two the same, and if they differ, which one is larger?

Simulation starts from the covariance of users' running totals in one run of `aa-split`, the A/A test with no planted change, at 20,000 users per arm. Each simulated test then draws its fourteen daily differences together, from that covariance, as Normal draws. They are drawn together because a user who orders on one day is more likely to order on another, so the days are not independent: a user's fourteen-day orders have a variance of {{out:peeking-aa:variance of a user's 14-day orders}}, against {{out:peeking-aa:sum of the 14 daily variances}} for the days' variances added up. The Normal draw is an approximation, close here because with 20,000 users per arm the arms' running means are close to jointly Normal. Simulating every user's orders for every test would take far longer than the example's time budget, so this section uses the shortcut and checks it. The check resamples the run's users 200 times, runs each resample as a full test with both arms drawn from the same pool, and compares those shares with the shortcut's.

[Example: peeking-aa](../examples/peeking-aa.py)

Reading every day multiplies the false wins. Read at its planned end, the test flagged {{out:peeking-aa:false wins at the end, day 14}} of its A/A tests, close to the level, and read at any of the fourteen daily looks the same tests flagged {{out:peeking-aa:false wins at any of 14 daily looks}}; the two intervals do not overlap. The simulator planted no change, {{out:peeking-aa:true effect (simulator), relative}}, so every flag is false.

The full-user check gives {{out:peeking-aa:full-user check, false wins at the end, day 14}} at the end and {{out:peeking-aa:full-user check, false wins at any daily look}} at any daily look. The example asserts that each of the shortcut's two shares lies inside the check's interval. The check has only 200 tests, so its intervals are wide, and the shortcut agrees with full-user tests only to within those intervals.

## Planned looks and alpha spending {#planned-looks-and-alpha-spending}

A team that has to look during a test, but not every day, can fix its looks before the data arrive. Each look is a chance to stop, and the chances add up, so the test has to share its level across the looks. The level, written α (alpha), is the share of false wins the team accepts when nothing has changed. A group-sequential test is a statistical test whose results are read at a few planned times, and that stops early if a reading passes the limit set for it. The limits keep the chance of a false positive, over all the readings together, at the chosen level. Each limit is called a boundary: a critical value that the test statistic has to pass at that look for the test to stop there.

Alpha spending is a rule for experiments whose results are checked more than once: it divides the allowed false positive rate among the checks. Each look uses up a share, so looking early doesn't raise the overall chance of a false positive. The share of the level that a look uses is its spend.

Two spending shapes appear in the simulation, and they differ in how much they leave for the end. O'Brien-Fleming-type spending is a rule for sharing out a test's false positive rate when results are checked several times. It makes early stopping hard and keeps most of the rate for the final look, which stays close to an ordinary test.

Pocock-type spending is a rule for dividing a test's false positive rate among several checks of its results. It sets a similar bar at every look, so stopping early is easier, but the final look is stricter than an ordinary test.

The spend at each look comes from the Lan–DeMets spending function of each type, written in the book's `sequential` module as `spent`. Simulation then finds the boundaries: Normal statistics are drawn with the correlation that the planned looks have in the A/A run, and each look's boundary is the value at which the share of draws that have crossed by then equals the spend allowed by then.

Three planned looks are read. Their information, the share of the test's final precision that each look carries, is {{out:group-sequential:information at each look, share of the last}}. These shares are larger than the days' own shares of the test, {{out:group-sequential:information at each look if every day added the same, share of the last}}, because a user's orders are correlated across days, as [the first section](#peeking-at-an-a-a-test) printed, so the later days add less precision than the early ones. The O'Brien-Fleming-type boundaries are {{out:group-sequential:boundary, O'Brien-Fleming-type spending}}, in the order of the looks. The Pocock-type boundaries are {{out:group-sequential:boundary, Pocock-type spending}}. The O'Brien-Fleming-type boundary at the first look is high, so an early look has to show a very large statistic to stop, and the last one is close to the 1.96 that a fixed test uses. The Pocock-type boundaries stay near one another, and each one is lower than the O'Brien-Fleming-type boundary at the first look.

[Example: group-sequential](../examples/group-sequential.py)

The spending keeps the level. On A/A tests, with no change planted, the three looks flagged {{out:group-sequential:false wins, any of 3 looks, spending}}, and the level lies inside its interval. The power runs, which plant a 5% effect, are reported in [what each rule costs](#what-each-rule-costs), next to the mixture test.

## Always-valid tests {#always-valid-tests}

Planned looks fix the looks in advance. A team that wants to read on any day, including days that it did not plan, needs a guarantee that holds whatever days it picks. Johari and colleagues' work on always-valid inference (2022), in its [arXiv version](https://arxiv.org/abs/1512.04922), gives a p-value with such a guarantee. An always-valid p-value is a p-value that stays correct however often you look at a running test and whenever you stop. If there's no real effect, the chance that it ever falls to 0.05 or below is at most 5%. The same holds at any level s: if the change does nothing, then for any day on which the reader stops, the chance that the p-value has fallen to s or lower is at most s. That covers a day chosen because the p-value looks good, which is the case a dashboard creates.

The condition matters. When the change does have an effect, the p-value is meant to fall, and the guarantee puts no limit on how often it does. How often it falls far enough to stop the test is the test's power, which [what each rule costs](#what-each-rule-costs) prints.

The first test here is the mixture sequential probability ratio test, mSPRT. At each day it takes the likelihood of the data under a relative effect, divides it by the likelihood under no effect, and averages that ratio over a Normal prior on the effect. The prior is centred on no effect and scaled to {{out:msprt:mixture prior scale (tau), relative}}, the size of the planned effect. The test rejects when the averaged ratio reaches one over α. Johari and colleagues write the averaged ratio as an integral over the prior. The computation runs on the test's running totals, with the same covariance as [the first section](#peeking-at-an-a-a-test) uses.

The second is a confidence sequence, the interval version of the same idea. Its limits cover the true effect, zero or not, at every look at once, with the chance the level allows. [Howard and colleagues (2021)](https://doi.org/10.1214/20-AOS1991) give the normal-mixture form of this interval for a mean with a known spread, and they call the normal mixture "preferable in many practical situations". The price of covering every look is width. A confidence sequence is wider at the planned end than the fixed interval that a team reading once would report, and [what each rule costs](#what-each-rule-costs) prints by how much.

[Example: msprt](../examples/msprt.py)

The mixture stays under the level on A/A tests: it flagged {{out:msprt:false wins, any of 14 daily looks}}, and its interval lies entirely under the level. The bound the mixture keeps holds for a test with no effect that is read at every moment, and fourteen daily looks use only part of it, so its share falls short of the level. The same prior drives the detection share on the runs with the planned effect, and the next section sets that share beside the other rules.

## What each rule costs {#what-each-rule-costs}

A rule's false-win share is one cost. Three others matter to a team choosing a rule: how often it detects a real effect of the size the team planned for, how wide its interval is at the planned end, and when, on average, it stops once it does stop. The size comes from [chapter 4](#sample-size-by-formula). The free-delivery test plans {{out:sample-size-by-hand:free-delivery-threshold, users planned, both arms}} users, so each arm has half of them. The simulation uses {{out:group-sequential:users per arm}} users per arm, for a true effect of {{out:group-sequential:true effect (simulator), relative, power runs}}.

- The fixed test, read once at day 14, detects {{out:group-sequential:power, fixed test at day 14}} of the runs. Its half-width at day 14 is {{out:group-sequential:half-width at day 14, relative, fixed test}}, as a relative effect, and it stops at its end by design.
- The [planned looks](#planned-looks-and-alpha-spending) detect {{out:group-sequential:power, any of 3 looks}}. Their half-width at day 14, with the last look's boundary, {{out:group-sequential:boundary at the last look, O'Brien-Fleming-type}}, in place of 1.96, is {{out:group-sequential:half-width at day 14, relative, last planned look's boundary}}, as a relative effect. Their mean stopping day is {{out:group-sequential:stopping day, runs that stop early or at day 14}}.
- The [mixture](#always-valid-tests) detects {{out:msprt:detected, any of 14 daily looks}} of the runs. Its confidence sequence has a half-width at day 14 of {{out:msprt:half-width of the confidence sequence at day 14, relative}}, as a relative effect, and its mean stopping day is {{out:msprt:stopping day, runs that stop early or at day 14}}.

The planned looks give up little power for their early looks. Their detection share and the fixed test's have intervals that overlap. The mixture's share is lower, and its interval lies wholly under theirs. Its width at day 14 is wider than the fixed test's, too. Across the prior scales tried, {{out:msprt:prior scales tried (tau), relative}}, the mixture detects {{out:msprt:detected at each prior scale tried, share and 95% interval}}, so its lower power is not a matter of tuning the prior. On the runs with the planned effect, counting a run that never stops as day 14, the mean stopping days of the two rules have intervals that overlap, so on these runs they stop on about the same day. At day 14 the mixture needs a z of {{out:msprt:z the mixture needs at day 14, at the prior scale used}}, where the planned looks' last boundary is {{out:group-sequential:boundary at the last look, O'Brien-Fleming-type}}, and that gap is the price of being free to read on any day.

This is the cost of being able to look at any time: lower power, and a wider interval at the planned end, for a share of false wins that is under the level in this run. [Chapter 6's adjustment](#adjust-with-cuped) can pay back part of that width, because it narrows the spread that the intervals here are built from.

## Replaying real series {#replaying-real-series}

A simulated test has a truth, and a real archive doesn't. A team needs to know what these rules do to tests that real apps ran. The ASOS Digital Experiments Dataset, which [chapter 4](#variances-from-real-metrics) used for its variances, holds checkpointed series of real experiments that ASOS.com ran, one series for each variant and metric. This section reads those series three ways.

Each series is read at its own checkpoints. The peeking rule flags it at the first checkpoint where a fixed two-sided test is significant at the level. The planned looks read three checkpoints, nearest to one third, two thirds and the end of the series' count, with [O'Brien-Fleming-type boundaries](#planned-looks-and-alpha-spending). [The mixture](#always-valid-tests) reads every checkpoint. Its prior scale is a tenth of the control's standard deviation at the series' first checkpoint, so no read uses data from a later one. The planned looks' boundaries are those for looks at exactly one third and two thirds of the count, so they are approximate for a series whose checkpoints fall elsewhere. Not every series can be read this way. Three conditions skip a series: one whose treatment count falls from one checkpoint to the next, which a running count should never do, one with a missing variance at some checkpoint, and one with fewer than three distinct looks. Each skip is counted.

[Example: asos-three-ways](../examples/asos-three-ways.py)

The archive holds {{out:asos-three-ways:series in the archive}} series, and {{out:asos-three-ways:series used}} of them are used. They come from {{out:asos-three-ways:experiments behind the series used}} experiments, and series from one experiment share its users and its control, so the counts below are of series, not of independent tests. The skips remove the rest:

- {{out:asos-three-ways:series skipped, treatment count falls}}, with a treatment count that falls;
- {{out:asos-three-ways:series skipped, missing variance}}, with a missing variance;
- {{out:asos-three-ways:series skipped, fewer than three looks}}, with fewer than three looks.

Peeking at every checkpoint flags far more series than any other rule. Among the series used, the rules flag these:

- peeking, at any checkpoint: {{out:asos-three-ways:flagged by peeking, every checkpoint}};
- the planned looks: {{out:asos-three-ways:flagged by three planned looks}};
- the always-valid mixture: {{out:asos-three-ways:flagged by always-valid mixture}}.

Read once, at its end, the final test flagged {{out:asos-three-ways:flagged by the final test alone}}.

The mixture flags fewer series than the final test read alone. The rules differ in their looks and in their cut-offs, and one archive can't say which difference causes that. The archive has no truth, so these counts don't say which flags are real.

{{fig:asos-series-and-sequence}} draws one of these series: the first, by ID, that peeking flags and the final test does not. The upper panel plots its z-statistic at each checkpoint, between the two lines of a fixed 5% test. The lower panel plots its mixture ratio on a log scale, against the reject line. Read the upper panel as the peeking rule reads it, and the lower as the mixture reads it. The series is {{out:asos-three-ways:figure series}}, picked by ID, not as typical. Its mixture ratio rises to {{out:asos-three-ways:figure series, highest mixture ratio}} at most, under the reject line at one over α, so the mixture never flags it.

![One ASOS series crosses the fixed 5% lines at some checkpoint and ends inside them, and its mixture ratio stays under the reject line, at one over alpha, which is 20](../examples/figures/asos-series-and-sequence.svg "One ASOS series: its z-statistic at each checkpoint, and its mixture ratio against the reject line")

## Reading the odds {#reading-the-odds}

A p-value answers a question about a fixed threshold: how often would a test with no effect give a gap this large? The question changes: how likely is the treatment to be the better arm? A Bayesian posterior answers that question directly, once a prior is written down.

The posterior is what a Bayesian analysis concludes about an unknown quantity after seeing the data. It is a probability distribution that combines the prior, what was believed beforehand, with the evidence. For a share of users, such as the share who ordered, the prior is a Beta distribution. The uniform prior is a Beta distribution with both parameters set to one. After some users order out of the users in an arm, the posterior is again a Beta distribution, with the orders added to the first parameter and the users who did not order added to the second. [Russo and colleagues (2018)](https://arxiv.org/abs/1707.02038), in their tutorial on Thompson sampling, describe this beta posterior for a success probability. The tutorial is about bandits, which [chapter 8](#bandits-against-a-fixed-split) takes up, and this section uses only the posterior. Chapter 8's bandit draws from the same Beta posterior.

From the two arms' posteriors, the difference of the shares is drawn, and three things are read from those draws. The first is an interval for the difference. The second is a probability. Chance to beat control is the probability, given the data and a prior belief, that the treatment in an experiment is better than the control. It comes from a Bayesian analysis, and a p-value doesn't measure it. Here it is the posterior probability that the treatment's share is higher than control's.

The third is what a wrong choice would cost. Expected loss, in a Bayesian test, is the average amount by which the chosen version would turn out worse than the other, given the data and a prior belief. Where the chosen version is the better one, the loss counts as zero. Here the choice is the treatment, and the average is taken over the posterior's draws.

The run uses `reorder-button`, the test from chapter 1, and the share of users who ordered, the same metric that [chapter 5](#kinds-of-metric) printed with its frequentist interval.

The split is checked first, as [chapter 3](#check-the-split) taught. A sample-ratio mismatch (SRM) is a split whose counts differ from the planned shares by more than chance allows, and the SRM p-value is printed before any estimate, with an assertion that it is at least 0.001.

[Example: beta-binomial](../examples/beta-binomial.py)

The split's p-value is {{out:beta-binomial:split check (SRM), p}}, and the two arms hold {{out:beta-binomial:n}} users. The true effect on this metric is {{out:beta-binomial:true effect (simulator), absolute}}.

The two readings of the difference agree at this size: {{out:beta-binomial:difference, normal approximation}} from the normal approximation, and {{out:beta-binomial:difference, posterior}} from the posterior, with the same interval to the printed digits.

The chance the treatment beats control is {{out:beta-binomial:chance the treatment beats control}}, and the expected loss of choosing the treatment is {{out:beta-binomial:expected loss of choosing the treatment, users per 100,000}} users per 100,000. The loss is small because the posterior puts little weight on control being the better arm.

A chance of this size reads as a probability, given the prior and the data. It is not a level, and it does not tell a team when to stop. This section makes no decision from it. [Chapter 8](#test-many-metrics-and-variants) returns to the button's readout, with its guardrails.

## A prior from many tests {#a-prior-from-many-tests}

A single test's effect is noisy, and a team that has run many tests has a record of effects that one estimate can borrow from. The Upworthy archive, which [chapter 3](#a-mismatch-in-real-data) introduced, holds {{out:upworthy-prior:tests with two or more arms}} tests with two or more arms, of which {{out:upworthy-prior:tests with exactly two arms}} have exactly two, each run on packages and reporting the clicks and impressions of each arm. Chapter 3 flagged {{out:upworthy-prior:flagged for an uneven split, p < 0.001, dropped}} of them for an uneven split, and this section drops those flagged tests.

Each test contributes one contrast, its second arm by position minus its first, in click-through rate, and a test's other arms are not used. Position is not chosen by result, so the contrast is not picked because it did well. The archive has no control arm, so each effect is a difference between two packages. The contrast also rests on the equal split that chapter 3 assumed, an assumption of this book, since the archive does not state the impressions it meant to give each arm. The archive's team advises against cause-and-effect research on the window from June 2013 to January 2014, and says, "we discourage people from doing statistical research about cause and effect from this portion of the Archive." Only the flagged tests are dropped, so unflagged tests from that window stay in the prior.

A normal prior is fitted to the contrasts by the method of moments, which matches its mean and spread to the contrasts and their standard errors. Each test's raw effect is then pulled toward the prior mean, by an amount set by its own standard error. A test with a large standard error moves further, because its own number tells less about its effect. The pulled value is the posterior mean, and the pull is called shrinkage.

[Example: upworthy-prior](../examples/upworthy-prior.py)

The prior's mean is {{out:upworthy-prior:prior mean, points of click-through rate}} points of click-through rate, and its spread is {{out:upworthy-prior:prior spread (SD), points}} points. The mean is a little below zero, so the first arm by position tends to do slightly better; the archive doesn't say why. The median standard error of a test's contrast is {{out:upworthy-prior:median standard error of a test's contrast, points}} points. A test at the median standard error keeps {{out:upworthy-prior:weight on a test's own estimate, median standard error}} of its distance from the prior mean, and a noisier test keeps less.

Shrinkage matters most for the largest raw effects. The winner's curse is the tendency of the best of many measured results to look better than it is, because the one that came out on top was probably also helped by luck. Measured again on new data, it usually drops. Among many tests, the largest raw effects are, on average, too large, since a large raw effect is often one whose noise was also large. This is the exaggeration that [chapter 4](#underpowered-tests-exaggerate) measured as a type M error among significant results, seen here at the top of a ranking. The archive has no truth, so the run cannot show that the shrunken values are closer to the truth. It shows how far the prior pulls the top of the list. The output lists the ten largest raw effects beside their shrunken values, by test ID only. The mean pull on the top 1% of tests is {{out:upworthy-prior:raw minus shrunk, top 1%, points}} points.

## Stopping at a 95% chance {#stopping-at-95-percent-chance}

A team that has read a posterior may think a Bayesian rule can be read every day without the cost of looks. Consider a rule that stops a test when the [chance to beat control](#reading-the-odds) passes 95%. The posterior is right about the data it has, but a rule that stops on it still stops at the first look that passes. [Sanborn and Hills (2014)](https://doi.org/10.3758/s13423-013-0518-9) put this in their abstract: "the Bayesian interpretation remains correct regardless of the stopping rule used, the choice of stopping rule can, in some situations, greatly increase the chance of experimenters finding evidence in the direction they desire." Their setting is psychology experiments, and this book does not replicate their result. It measures the same question on the A/A tests here.

A flat prior, one that gives every effect the same weight, is used, so the difference's posterior is Normal, and the chance to beat control is the normal distribution's value at the test's z-statistic. At a single look, the rule passing 95% is a one-sided test at the level: it counts only the treatment's gains, while the p-value rule counts both directions. The z-statistics come from the same simulated paths as [the first section](#peeking-at-an-a-a-test), so the two rules read exactly the same data.

[Example: bayesian-peeking](../examples/bayesian-peeking.py)

Read once at day 14, the chance rule stops {{out:bayesian-peeking:stopped at a chance of 95%, day 14 only}} of the A/A tests, about the level. Read every day, it stops {{out:bayesian-peeking:stopped at a chance of 95%, any of 14 daily looks}}. The true effect is {{out:bayesian-peeking:true effect (simulator), relative}}, so every stop is a false win. On the same paths the two-sided p-value rule stops {{out:bayesian-peeking:two-sided p < 0.05 at any of 14 daily looks, same paths}}.

Because the two rules read the same tests, they are compared on the tests that only one of them stops: {{out:bayesian-peeking:same paths, stopped by the chance rule only}} by the chance rule alone and {{out:bayesian-peeking:same paths, stopped by the p-value rule only}} by the p-value rule alone, with a paired p of {{out:bayesian-peeking:paired test on the tests only one rule stops, p (exact binomial)}}. So on these paths the p-value rule stops a little more often, because it counts gains and losses at 1.96 while the chance rule counts gains alone at 1.645. That gap is small beside the jump from one look to fourteen, and a posterior read every day stops on A/A tests too.

## When a dashboard stops a test {#when-a-dashboard-stops-a-test}

The product lead's dashboard reads each running test every morning, and marks a test as a win at its first flag. That is the peeking of [the first section](#peeking-at-an-a-a-test) at production scale: each morning is a look, and the first flag ends the test. The earlier sections give the shares that such a dashboard would produce on A/A tests, one for a p-value read every day and one for a Bayesian threshold read every day.

Such a dashboard fails in three ways. A flag reads as a finding, though on an A/A test it is a false win. A test stopped at its first flag stops on its largest raw effect, which [shrinkage](#a-prior-from-many-tests) pulls back. And the p-value on the screen is quoted at a level that holds for one look, while the dashboard reads it every morning.

The fix is in the rule, and the dashboard can stay. The product lead can keep the morning view if it shows each test's state against the rule that the team wrote before the test began. A test stops when its rule says so, at a planned look or on an always-valid test's bound, and the morning view shows where it stands.

## Decisions on stopping {#decisions-on-stopping}

- Write the rule into the plan before the test starts, with its looks and their boundaries, or its always-valid bound. [Chapter 10's readout](#the-readout) reads the test once, after its last day, unless the plan names planned looks, and it keeps that rule.
- With planned looks, share the level across them with an O'Brien-Fleming-type or a Pocock-type spending, and find the boundaries from the test's own correlation, as `group-sequential` does.
- For reads on any day, use an always-valid test. Accept its lower power and its wider interval at the planned end, and take the cost from [what each rule costs](#what-each-rule-costs).
- Read a posterior as the chance that the treatment is better, with its prior written down. A chance threshold such as 95% is a stopping rule, and it needs the same planning as a p-value threshold.
- Do not pick the rule after the first look, or change its looks after the data arrive.

**Working rule:** If you can name the days you will look before the test starts, plan those looks and spend the level across them, which on these runs cost almost no power. If a dashboard or a launch date may call for a read on any day, use an always-valid test and plan for its lower power at the same size. Either way, the dashboard shows each test against its rule and never ends one at its first flag.
