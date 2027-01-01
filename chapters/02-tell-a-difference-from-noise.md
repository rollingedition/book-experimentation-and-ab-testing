---
chapter_id: tell-a-difference-from-noise
---

# Tell a difference from noise

This chapter builds the standard error, the interval and the p-value for a difference by hand, so that you can check them against scipy and tea-tasting and say how often a test "wins" when nothing has changed.

The readout in [chapter 1](#what-the-first-readout-shows) gave a difference of {{out:t-test-by-hand:difference}}, with a 95% interval of {{out:t-test-by-hand:difference 95% interval}}. The interval excludes zero, which is a reason to take the gap seriously. But it is wide, and it allows effects much smaller than the estimate as well as larger ones. The team has to answer whether that gap is the button or chance.

Chance can't be settled by looking at the estimate alone. Another run of the same two weeks would deal the same users into the arms differently, and its estimate would come out somewhere else. This chapter measures how far the estimate would move, and how often a test with no change would produce a gap that looks like a result. Every number here comes from the reorder button's test in the [simulator](#the-app-and-the-question).

## Re-running the test shows how far an estimate moves {#the-spread-of-an-estimate}

Chapter 1 built its interval from one run. The team gets one run, but the interval is a claim about many. A sampling distribution is the spread of values that an estimate would take over many repeats of the same study, with only chance differing between them. Its centre is the estimate's average, and its width shows how far from it a single run tends to land. Here the repeats are re-runs of the same test on the same population.

To see the spread, this chapter re-runs the reorder-button test {{out:rerun-the-world:re-runs}} times on the same users. Each re-run deals them at random into two arms of {{out:rerun-the-world:n per arm}} and measures the difference in orders per user over the two weeks.

[Example: rerun-the-world](../examples/rerun-the-world.py)

![A histogram of the estimates, centred on a dashed line that marks the true effect](../examples/figures/sampling-distribution.svg "The estimates of the difference over the re-runs, with the true effect (simulator) as a dashed line")

{{fig:sampling-distribution}} shows the estimates as a histogram. Look at where most of the bars sit, and at the dashed line. The bars are centred on it, and they spread out on either side.

The printed lines say the same thing in numbers. The mean of the estimates is {{out:rerun-the-world:mean of the estimates}}, and the true effect (simulator) is {{out:rerun-the-world:true effect (simulator)}}. So the estimates centre on the effect that the simulator was built with. Their standard deviation, {{out:rerun-the-world:spread of the estimates (SD)}}, is the spread a team would see if it could repeat the test.

A team can't repeat the test, so the spread has to come from one run. Averaged over the re-runs, the standard error that the normal approximation gives for each one is {{out:rerun-the-world:standard error, normal approximation (mean over re-runs)}}. This mean standard error is asserted to lie within 5% of the spread, and that agreement is why one run's own numbers can stand in for the spread of many runs. The next section shows how the standard error is computed from one run.

## Standard error and the Welch test by hand {#standard-error-and-the-welch-test}

The spread of the re-runs sets how wide an interval must be, and one number measures it from a single run. A standard error is the standard deviation of an estimate across repeated samples: how far one estimate typically lands from the average of them all. For a mean of independent values, it's the standard deviation of the values divided by the square root of their number. In the last section's terms, it's the standard deviation of the estimate's sampling distribution. For a difference of two arm means, it's the square root of the sum of each arm's variance divided by its number of users.

The intuition comes first. Each arm's mean is a guess built from its users. More users make the guess steadier, and more varied orders make it less steady. So the standard error takes each arm's variance, divides it by that arm's users, and combines the two. Each user is in one arm only, so no user has a partner in the other arm to be compared with. That is why the two arms' contributions add, and why the comparison is unpaired.

In symbols, the standard error is `sqrt(s_c² / n_c + s_t² / n_t)`, where `s_c²` and `n_c` are the control arm's variance and number of users, and `s_t²` and `n_t` the treatment arm's. Line 33 of the example computes it.

The test that uses this standard error is Welch's test. It divides the difference by the standard error to get a t statistic, then measures how far that statistic lies from zero on the t distribution. It takes each arm's variance separately, rather than pooling them, so it doesn't assume the arms have the same spread. The [NIST handbook of statistical methods](https://itl.nist.gov/div898/handbook/eda/section3/eda353.htm) gives the unequal-variance statistic and the Welch–Satterthwaite degrees of freedom, which come from both variances and both sizes.

[Example: t-test-by-hand](../examples/t-test-by-hand.py)

The hand calculation starts from each arm's mean, {{out:t-test-by-hand:control mean}} for control and {{out:t-test-by-hand:treatment mean}} for treatment, and gives a standard error of {{out:t-test-by-hand:standard error}}.

That reproduces chapter 1's result: a difference of {{out:t-test-by-hand:difference}}, a 95% interval of {{out:t-test-by-hand:difference 95% interval}} and a p-value of {{out:t-test-by-hand:p-value}}. The interval reaches about two standard errors either side of the difference, 1.96 of them on the t distribution at these degrees of freedom, so its width comes from the standard error, and the standard error from the arms' variances and sizes.

Two other routes check the hand result. scipy's Welch test, called with `equal_var=False`, gives a t statistic of {{out:t-test-by-hand:scipy t statistic}} and a p-value of {{out:t-test-by-hand:scipy p-value (Welch)}}. The normal approximation from chapter 1 gives a p-value of {{out:t-test-by-hand:normal approximation p-value}}. The flag matters, because scipy's default pools the two arms' variances, as [chapter 1](#compare-the-two-arms) explains, and this book doesn't use it.

Both checks are asserted in the example, so a mismatch fails the run. The hand and scipy statistics must agree, and the hand interval must match the normal one to the printed digit. The two routes agree because with tens of thousands of degrees of freedom the t distribution is almost the normal curve. With this many users per arm, the normal interval and the Welch interval differ by less than the third decimal, so chapter 1's shortcut gives the same answer. The two methods part ways when the arms are small, and the t distribution's extra spread then matters.

## What an interval and a p-value say, and what they don't {#what-an-interval-and-a-p-value-say}

The hand calculation ends in two numbers, an interval and a p-value, and both invite readings that the numbers don't support. A p-value looks like a verdict, and an interval looks like a range where the truth must be. The definitions that follow set out what each one measures, so the readings can be checked against them.

The null hypothesis is a statistical test's starting assumption, usually that there is no real effect or difference, such as between two versions of a page. The test measures how surprising the data would be if that were true. Here the assumption is that the button does nothing to orders per user, and the data are the gap between the two arms. One number measures the surprise. A p-value is the probability, if there were no real difference and the test's assumptions held, of measuring a difference at least as large as the one seen. A small one means that chance alone would rarely produce such a result. This book's p-values count a gap of that size in either direction.

The significance level, written α (alpha), is the chance you accept, before running a test, of calling a difference real when there is none. It's the limit that a test's p-value is compared with, often 0.05. This book uses that value.

Significant, or statistically significant, describes a result that would be unlikely if there were no real effect: its p-value is below a limit set in advance, often 5%. It doesn't mean that the effect is large or important. In this book the limit is α, and we always give the result's interval beside the word.

The interval answers a different question. A 95% confidence interval is a range of values around an estimate, computed so that, if the experiment were repeated many times, 95% of the ranges would contain the true value. A narrow interval means a precise estimate; a wide one means the data leave much open. Here the true value is the button's effect on orders per user, and the repeats are re-runs of its test.

Two errors follow from the decision. A type I error is a false positive: a test finds a significant difference where there is none. When nothing has changed and the test's assumptions hold, the chance of one is the significance level, often 5%.

A type II error is a false negative: a test finds no significant difference although there is one. It's more likely when the real difference is small or the data are few, so a result that isn't significant doesn't prove that nothing changed. The type II error rate is written β, and power is one minus β. [Chapter 4](#size-a-test-before-it-starts) returns to the type II error, because sizing a test is the job of choosing how small a difference to catch.

The p-value and the interval each answer one question, and each invites a misreading as the other. The table sets the readings out.

| Quantity | What it tells you | What it does not tell you |
| --- | --- | --- |
| p-value | How often a gap this large, either way, appears if nothing changed | The chance that the change works, or how big the effect is |
| 95% interval | A range of effects that covers the true one in 95% of re-runs | The chance that this one interval holds the true effect |
| Significant result | The p-value is below α | That the effect is large or important |

The first misreading is the probability that the null hypothesis is true. [Greenland and colleagues (2016)](https://doi.org/10.1007/s10654-016-0149-3) list "the P value is the probability that the test hypothesis is true" among the common misreadings of a single p-value. The American Statistical Association's 2016 statement on p-values, as its [press release](https://www.amstat.org/asa/files/pdfs/P-ValueStatement.pdf) summarises it, says the same: a p-value doesn't measure the probability that the hypothesis is true, or the probability that the data came from chance alone.

The second misreading is the interval as a range of likely truths. The 95% belongs to the procedure. Over many re-runs, 95% of such intervals cover the true effect, but one interval either covers it or misses it, and the team can't see which. The third is the size of the effect. A p-value doesn't measure how large an effect is, which the press release's list also gives. The fourth is the threshold. The association says conclusions shouldn't rest only on whether a p-value passes a threshold. This book therefore puts the interval, with its n, beside the word.

## A test without a formula: the permutation test {#a-test-without-a-formula}

[The Welch p-value](#standard-error-and-the-welch-test) rests on the t distribution and on each arm's variance. A team may not trust those assumptions for its metric, or may have a metric with no formula at all. A permutation test is a significance test that shuffles which group each result belongs to, many times, and recomputes the difference each time. The p-value is the share of shuffles whose difference is at least as large as the one observed. The test gets its p-value from the data alone, with no formula for the spread.

The reasoning is short. If the button did nothing, the labels "control" and "treatment" would be arbitrary: any user could carry either one, and nothing about the orders would change. So the test pools the users, deals them into two arms at random, measures the gap, and repeats that many times. A shuffled gap counts when it is at least as large as the observed one in either direction. The test's null hypothesis is the one [scipy's documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) states for independent samples, that the data are randomly sampled from the same distribution, so the labels carry no information.

[Example: permutation-test](../examples/permutation-test.py)

The permutation p-value by hand is {{out:permutation-test:permutation p-value (by hand)}}, from {{out:permutation-test:relabellings}} relabellings, and scipy's own permutation test gives {{out:permutation-test:scipy permutation p-value}}.

The Welch p-value on the same users is {{out:permutation-test:Welch p-value}}.

Both permutation values are estimates of the same two-sided p-value, and they differ because each used its own shuffles. They count in slightly different ways: the hand version counts shuffled gaps of either sign, and scipy's counts each tail and doubles the smaller share. The two agree when the shuffled gaps are symmetric about zero, as they are here. Each value has Monte Carlo error, and the gap between them has a standard error of {{out:permutation-test:Monte Carlo standard error of the gap}}, so a gap of a few thousandths is expected. The example asserts that the two agree within four of those standard errors. The exact permutation p-value would need every possible relabelling of all the users in the test, which is far too many to enumerate.

scipy's call takes `batch=500`, and the hand version works in batches of 500 too. Each batch of relabellings sits in memory at once, and scipy's reference for `permutation_test` says its memory grows with the batch size times the total number of observations. Without the batch, every relabelling has to be held at once, which is a memory problem and has nothing to do with the statistics. The batch changes how the test runs, not what it finds.

## A/A tests and the level {#a-a-tests-and-the-level}

[The significance level](#what-an-interval-and-a-p-value-say) promises something specific: that a test with no change will call a difference only about one time in twenty. That is a rate, and a rate can be checked by running tests where nothing changed and counting how many come out significant. An [A/A test](#the-same-steps-on-an-a-a-split) is the right test for the job.

If the level means what [its definition](#what-an-interval-and-a-p-value-say) says, how many of {{out:aa-many:A/A tests}} A/A tests should come out below 0.05, and how far from that number would you still accept the count? Write both numbers down, then run the example.

[Example: aa-many](../examples/aa-many.py)

Out of the {{out:aa-many:A/A tests}} A/A tests, {{out:aa-many:tests with p below 0.05}} came out with a p-value below 0.05, a share of {{out:aa-many:share with p below 0.05}}. Each A/A test computes its p-value with chapter 1's normal approximation, which at {{out:aa-many:n per arm}} users per arm matches Welch's to the printed digit, as [the Welch section](#standard-error-and-the-welch-test) showed. The interval for that share contains 5%. About 5% is what the level promises, and the tests deliver it. Each of those tests is a false positive, because an A/A test has no change to find, so any difference it reports is noise.

The count is a rate over tests with no change. It says nothing about what share of a product's winning tests are real changes. That depends on how many of the changes tested work, and is a different question with a different answer. The [Primer on Search Relevance](https://rollingedition.com/primer-on-search-relevance/s/aa-tests-with-peeking) runs A/A tests in its testing chapter and builds its significance tests by hand in its chapter 3. This book keeps to the definitions in this chapter, because the Primer's standard error is paired and this book's arms are not, and because this chapter measures its interval's coverage.

## How often the interval covers the truth {#how-often-the-interval-covers-the-truth}

The 95% promise is about a procedure run many times, and a team sees one interval. So the question is whether intervals built this way cover the true effect as often as their 95% claims. [Greenland and colleagues](https://doi.org/10.1007/s10654-016-0149-3) state the property for confidence intervals: over repeated valid applications, about 95% of 95% intervals will contain the true effect. The simulator lets the book check it, because the true effect is known.

Coverage, for a confidence interval, is the share of repeated experiments whose interval would contain the true effect. A 95% interval should have 95% coverage; less means that it misses the truth more often than it claims. Here the reorder-button test is repeated {{out:coverage:intervals}} times, with the users dealt into two arms of {{out:coverage:n per arm}} each time, and each re-run builds Welch's 95% interval, as [the Welch section](#standard-error-and-the-welch-test) does, and checks it against the true effect (simulator).

[Example: coverage](../examples/coverage.py)

The true effect (simulator) is {{out:coverage:true effect (simulator)}}. Of the re-runs' intervals, {{out:coverage:intervals covering the true effect}} contain it, and the share is {{out:coverage:share covering the true effect}}. The share needn't be exactly 95%, because {{out:coverage:intervals}} re-runs measure it with error of their own. The interval for the share, which the example calculates by the Wilson method, contains 95%, so the re-runs are consistent with the procedure's promise, and the example asserts that.

Covering the truth is the property a team relies on when it reads one interval. [Chapter 4](#size-a-test-before-it-starts) and the chapters after it build on this standard error and this interval, so they inherit the coverage measured here.

## Two implementations, the same numbers {#scipy-and-tea-tasting-agree}

A method written by hand is only as trustworthy as its check against someone else's code. This book's Welch function is built on scipy, and tea-tasting is a second implementation whose test code is written separately, though both call scipy's t distribution. tea-tasting, at version {{version:tea-tasting}}, is a library for analysing experiments. scipy is at version {{version:scipy}}.

[Example: two-libraries-agree](../examples/two-libraries-agree.py)

Here one reorder-button run goes through tea-tasting and through the book's Welch function. Both start from the same users and the same two weeks of orders, so any difference between their outputs would come from the calculation and not from the input. tea-tasting's result for a mean has no `confidence_interval` attribute. Its interval comes as two ends, `effect_size_ci_lower` and `effect_size_ci_upper`, and the example reads those two. The p-value is `pvalue`.

On this run ({{out:two-libraries-agree:n}}), tea-tasting and the book's function give the same answer: a difference of {{out:two-libraries-agree:tea-tasting effect}}, an interval of {{out:two-libraries-agree:tea-tasting 95% interval}} and a p-value of {{out:two-libraries-agree:tea-tasting p-value}}, and the book's function prints the same three to the third decimal.

The two agree to the printed digits, and the example asserts it, so a change in either that moved a printed digit would fail the run. The match shows that the book's function computes what tea-tasting computes. Because both rest on scipy's t distribution, it can't catch a fault there. The method's claims rest on [the coverage check](#how-often-the-interval-covers-the-truth), because agreement between implementations says nothing about whether the test is right for the question.

## When noise is read as a result {#when-noise-is-read-as-a-result}

The readings that go wrong in production come from a dashboard or a meeting, where a number arrives with a word beside it and nobody has the interval in view. Three readings recur, and each is a shortcut that the [definitions above](#what-an-interval-and-a-p-value-say) rule out.

The first is the word "significant" on its own. A dashboard shows a metric as significant, with no interval and no n, and the team reads the word as a size. A significant result can be tiny, because the word says only that the p-value is below α. The fix is to show the interval and n beside the word, every time.

The second is the p-value read as the chance the change works. The reading is attractive because a small p-value feels like a verdict, but the p-value conditions on the change doing nothing. The readout in chapter 1 gave a p-value of {{out:t-test-by-hand:p-value}}, and that number is the probability of a gap at least this large, in either direction, if the button did nothing. It is not the probability that the button works.

The third is "not significant" read as "no effect". An interval that includes zero is compatible with effects of a worthwhile size as well as with no effect at all. The team should read which effects the interval still allows, because that is what the data leave open. A wide interval that includes zero leaves a lot open, and calling the result a null tells the team less than the interval does.

**Working rule:** Put the interval and the number of users in each arm wherever a result appears, dashboards included, and let the word "significant" appear only beside them. When the interval includes zero, report the range of effects it still allows instead of "no effect". When the team needs to rule an effect of a given size out, that is a sizing question, which [chapter 4](#size-a-test-before-it-starts) answers.

## Decisions on reading noise {#decisions-on-reading-noise}

This chapter made five decisions, and the rest of the book keeps them.

- The significance level is 0.05, and each test's plan fixes it before its data arrive.
- Differences are compared with Welch's test, and the scipy call passes `equal_var=False`.
- Permutation p-values come from relabellings in batches of 500, and they are read as estimates with Monte Carlo error.
- Every estimate is shown with its interval and its n, and "significant" appears only with its interval beside it.
- The method is checked by its coverage and its A/A rate, measured over many re-runs, and not by any one run.

Each decision changes a number that a reader will see, so changing one later means a different result, and the plan is where that change must be written down.

One run's standard error predicts how far its estimate would move on a re-run, the level holds at about one false positive in twenty A/A tests, and the interval covers the true effect about as often as it claims. So a gap as large as chapter 1's {{out:t-test-by-hand:difference}} would be rare if the button did nothing, and its interval still allows effects much smaller than that.

The chapter left one assumption untested. Every test here treats the arms as fair samples of the users, and [chapter 3](#assign-users-and-check-the-split) checks whether the split of users into arms came out as the plan wrote it, before any difference is read.
