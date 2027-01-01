---
chapter_id: test-many-metrics-and-variants
---

# Test many metrics and variants at once

The analyst's readout for one test now lists twenty metrics, and the design team wants two home-screen banners tried against the current screen in the same weeks. [Chapter 1](#what-is-still-rough) read one metric. This chapter keeps false wins down across metrics, variants and segments, reads the guardrails that [chapter 1's readout](#what-the-first-readout-shows) left unread and records its decision, and says when a bandit is the right design.

That readout will also cover the sessions and baskets the button moves and the cancellations it might raise. Each extra comparison is another chance for a result to pass by luck, so the team has to decide how it will count wins before it reads any of them.

## Twenty metrics give false wins {#twenty-metrics-give-false-wins}

Guess before you run the example. Suppose a test reads twenty metrics and only two of them have a real effect. How often, among tests drawn from one run, would at least one of the other eighteen come out significant at 5%? A reader who answers "about one in twenty" is thinking of one metric.

The test here is `twenty-metric-readout`, a planned test of 40,000 users over 14 days. Two of its metrics have planted effects: notifications opened per user, and favourites added per user. The other eighteen are null, which means the simulator gives them no effect. The family, the set of comparisons that one decision reports, is all twenty. The family-wise error rate is the chance of at least one false positive among a group of significance tests that are read together. Unless each test is made stricter, it usually grows as more tests are read. For eighteen independent null tests at 5% each it is one minus 0.95 to the power eighteen, {{out:twenty-metrics:false-win chance for 18 independent null tests at 5% (formula)}}, which is far above 5%. The metrics in this test are not independent, since they share users and activity, so the example measures what happens to this run's metrics rather than applying that formula.

[Example: twenty-metrics](../examples/twenty-metrics.py)

Rather than simulate a test each time, the code draws each arm's users with replacement from the one run, the way [chapter 4](#power-by-simulating-the-app) draws its simulated tests from a pool, and reads each resample on all twenty metrics. For each null metric, the resampled difference is centred on the run's own difference, so that the metric is null in every resample. Without that centring, each resampled difference would scatter around this run's own chance difference instead of zero, so a null metric that came out near significance here would come out significant in many resamples, and the shares would measure this run's chance differences, not false wins. The planted metrics are not shifted, because their effects are real.

The split check, for a sample-ratio mismatch (SRM), comes first, as in [chapter 3](#check-the-split), and passes at p {{out:twenty-metrics:split check (SRM), p}}.

Both planted estimates land near their truths, and both intervals contain them. Notifications opened reads {{out:twenty-metrics:notifications_opened_per_user, relative}}, against a planted {{out:twenty-metrics:true effect (simulator), notifications_opened_per_user}}. Favourites added reads {{out:twenty-metrics:favourites_added_per_user, relative}}, against a planted {{out:twenty-metrics:true effect (simulator), favourites_added_per_user}}. Both estimates carry their own n.

The resampled shares are the point of the example. Read without any correction, the resampled tests had a false win among the null metrics in {{out:twenty-metrics:uncorrected, false wins (any null metric) in 500 tests}}. The planted metrics were significant in nearly every resample: {{out:twenty-metrics:uncorrected, true wins notifications_opened_per_user in 500 tests}} for notifications, and {{out:twenty-metrics:uncorrected, true wins favourites_added_per_user in 500 tests}} for favourites. A team that reports every significant metric from the twenty will report a false win in the share of tests shown above, and it will report its real wins too. That share is lower than the formula's, because the metrics share users and activity and so are correlated. The table alone cannot tell the two apart, which is why the next section corrects the comparisons.

These shares describe this run's users and this run's metrics, drawn from one simulated test with one pattern of true effects. They are not a rate for every test that reads twenty metrics.

## Correcting for many tests {#correcting-for-many-tests}

Three corrections are common, and each answers a different question. The Bonferroni correction is an adjustment for running several significance tests at once: divide the significance threshold by the number of tests, or multiply each p-value by it. It keeps the chance of any false positive across all the tests within the chosen level. That chance is the family-wise error rate, which this chapter keeps at 5%, so a metric passes only when its p-value is under 0.05 divided by twenty.

Holm also controls the family-wise error rate, but it steps down. It sorts the p-values, multiplies the p-value at each rank by the number of tests from that rank on (m minus the rank plus one), and keeps each adjusted value no lower than the one before. Its adjusted values are never larger than Bonferroni's, so it finds at least as many wins.

Benjamini–Hochberg targets a different quantity. The false discovery rate is the expected share of false positives among all the results called significant. When many tests are run, holding it at 5% means that at most about one in twenty of the declared findings is expected to be false. The declared findings are this chapter's wins, so Benjamini–Hochberg controls the share of false wins among them. Because it does not aim at the chance of any false win, when some effects are real, as in this test, it does not keep that chance at 5%. In the resampled tests of [the twenty-metric test](#twenty-metrics-give-false-wins), a false win among the null metrics occurs in {{out:twenty-metrics:Bonferroni, false wins (any null metric) in 500 tests}} under Bonferroni, {{out:twenty-metrics:Holm, false wins (any null metric) in 500 tests}} under Holm and {{out:twenty-metrics:Benjamini-Hochberg, false wins (any null metric) in 500 tests}} under Benjamini–Hochberg. The Bonferroni and Holm intervals contain 5%, and Benjamini–Hochberg's lies above it.

Each correction is written out by hand, on the sorted p-values, and checked against the library versions: scipy's `false_discovery_control` and statsmodels' `multipletests`, along with the lib module's own functions. The code asserts that the by-hand, lib and library numbers agree for each method, so a difference would fail the run.

[Example: correction-checks](../examples/correction-checks.py)

The split check on this run passed at p {{out:correction-checks:split check (SRM), p}}. The four methods agree on this run, each finding the same count, so its counts do not show the difference between them. The uncorrected count is {{out:correction-checks:significant at 5%, uncorrected}}, and Holm's is {{out:correction-checks:significant at 5%, Holm}}; the output also gives Bonferroni's and Benjamini–Hochberg's counts. The difference between the methods shows in [the resampled shares](#twenty-metrics-give-false-wins).

The figure draws this run's twenty p-values, sorted, against each method's threshold for its rank.

![Twenty sorted p-values as dots, with one flat threshold line and two that rise with rank; the two smallest sit under every line and the third is above all of them](../examples/figures/p-values-against-thresholds.svg "The twenty sorted p-values against the Bonferroni, Holm and Benjamini–Hochberg thresholds for each rank")

{{fig:p-values-against-thresholds}} has one flat line, for Bonferroni, at 0.05 divided by the number of metrics. Holm's line steps up with rank, and Benjamini–Hochberg's line rises in proportion to rank. Under Bonferroni a dot passes when it is under the line. Holm reads from the smallest p-value up and stops at the first dot above its line; Benjamini–Hochberg finds the largest rank whose dot is under its line and passes every dot up to it. The two smallest p-values lie under every line, and the third lies above all of them, which is why each method's count is two.

The Evaluating LLM Applications book sets the same kind of level for the intervals of one metric: each of m comparisons at 1 minus 0.05 divided by m, as [its section on many comparisons](https://rollingedition.com/evaluating-llm-applications/s/many-comparisons) states. The rest of this chapter uses that count for a family of tests, and it uses Bonferroni intervals beside Holm-adjusted p-values where a test reads a family of intervals.

## Guardrails as non-inferiority {#guardrails-as-non-inferiority}

[Chapter 1's readout](#what-the-first-readout-shows) found the primary's interval above zero and left the decision waiting. The decision rule needs each guardrail too, and chapter 1 read only orders per user. A guardrail metric is one that must not get worse by more than its margin. [Chapter 5](#one-primary-metric-decided-first) fixed each margin in the plan before the data: a margin is how far a guardrail may move the wrong way before the team treats the change as harm, so the guardrail can be read against it without a second decision about where to draw the line.

A guardrail is tested differently from a primary metric. A non-inferiority test checks that a change isn't worse than the current version by more than a small margin agreed beforehand. It passes when the confidence interval rules out any harm larger than that margin. Here the margin is the guardrail's, from the plan. The question is not whether the change moved the guardrail at all, so a pass means the bad end of the interval is inside the margin, not that nothing changed. Delivery minutes per order and cancellation rate are both metrics where higher is worse, so the bad end is the upper end of the interval for treatment minus control. The upper end of each guardrail's two-sided 95% interval is compared with the plan's margin, which makes this a one-sided test at 2.5%, the same interval that the rule reads for the primary.

[Example: guardrail-non-inferiority](../examples/guardrail-non-inferiority.py)

Here the `reorder-button` test's own users are read again. The code recomputes the primary's interval from chapter 1's users, only to apply the rule's first condition, and it matches [chapter 1's comparison](#compare-the-two-arms). The split gate passes at p {{out:guardrail-non-inferiority:split check (SRM), p}}.

Delivery minutes per order has a true effect of {{out:guardrail-non-inferiority:delivery_minutes_per_order, true effect (simulator)}}. Its upper end, {{out:guardrail-non-inferiority:delivery_minutes_per_order, upper end of 95% interval (one-sided 2.5% test)}}, is inside the plan's margin of {{out:guardrail-non-inferiority:delivery_minutes_per_order, margin (plan)}}.

Cancellation rate has a true effect of {{out:guardrail-non-inferiority:cancellation_rate, true effect (simulator)}}. Its upper end, {{out:guardrail-non-inferiority:cancellation_rate, upper end of 95% interval (one-sided 2.5% test)}}, is inside the plan's margin of {{out:guardrail-non-inferiority:cancellation_rate, margin (plan)}}. Both upper ends are under their margins, so both guardrails pass, and the rule's middle condition holds.

The rule as written gives {{out:guardrail-non-inferiority:decision by the plan's rule}}. That word is the rule's output on this run, and this chapter records it, because chapter 1 said the decision waited for the guardrails. It is not a launch. The test is a simulation, and the simulator builds the button's effect as a change in the order rate alone, so this section says what the rule gives on these users and nothing about the app.

**Working rule:** Write each guardrail and its margin into the plan before the test starts, and read the test once, at its end. A guardrail that fails does not bring a new rule; the rule as written gives the outcome, and [the decision rule](#a-decision-rule-for-many-metrics) shows which line a failure falls to.

## Three variants at once {#three-variants-at-once}

A variant is one of the versions compared in an experiment, such as a page with a new button colour. It usually means a changed version, set against the unchanged one, the control, though some tools count the control as a variant too. In this book it is any changed arm of a test with more than one. A test with a control and two banners has two variants, and each is compared with the same control. Two comparisons from one test form a family, so each needs the correction from [the corrections section](#correcting-for-many-tests). [Chapter 4's formula](#sample-size-by-formula) sizes a test of this kind at half the level for each comparison, so that the two comparisons together stay within the book's 5%. The test had 93,000 users, planned that way. We use Bonferroni here, as for the other families in this chapter, and a reader comparing several variants with one control may also look up Dunnett's procedure, which scipy implements as a test of several means against a control group ([scipy reference for `dunnett`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.dunnett.html)).

The three arms are three bucket ranges on one salt. That is the way [chapter 3's layers](#who-counts-as-in-the-test) keep experiments apart, applied here to the arms of one test.

Holm's rule for two comparisons is short. It sorts the two p-values, multiplies the smaller by two, and keeps the larger no lower than that. Each comparison is decided by its Holm-adjusted p-value. The intervals are Bonferroni intervals at 97.5%. The Bonferroni method sets each of g intervals at 1 minus 0.05 divided by g, and the overall confidence coefficient is then at least 95% ([NIST handbook, Bonferroni's method](https://www.itl.nist.gov/div898/handbook/prc/section4/prc473.htm)). That is the same half level that the test was sized at. Holm can reject a comparison whose Bonferroni interval still includes zero; when that happens, report both.

[Example: three-variants](../examples/three-variants.py)

Three arms are read, their split checked, and each banner printed against control with its 97.5% Bonferroni interval and its Holm-adjusted p-value beside the simulator's true effect. The split check passes at p {{out:three-variants:split check (SRM), p}}, and the users per arm are {{out:three-variants:users per arm}}.

Holm separates `banner_a` from control, and it does not separate `banner_b`. `banner_a` against control reads, in orders per user, {{out:three-variants:banner_a minus control, orders per user}}. Its Holm-adjusted p-value is {{out:three-variants:banner_a, Holm-adjusted p}}, under 0.05, and its 97.5% interval excludes zero, so it is the one variant that this test separates from control. The simulator's true effect is {{out:three-variants:true effect (simulator), banner_a minus control}}.

`banner_b` against control reads, in orders per user, {{out:three-variants:banner_b minus control, orders per user}}, with Holm-adjusted p {{out:three-variants:banner_b, Holm-adjusted p}}. Its interval includes zero, and the simulator's true effect for it is {{out:three-variants:true effect (simulator), banner_b minus control}}.

For `banner_b`, this test shows no difference that Holm can separate from chance. It does not show that the two banners are the same. Write it that way in the readout, with its interval beside it.

## Bandits against a fixed split {#bandits-against-a-fixed-split}

A multi-armed bandit, in product testing, is a method that shifts users toward whichever version looks best so far, as results arrive. The aim is to lose less during the test than a fixed split would, but the final estimate is harder to trust. Thompson sampling is a bandit that picks each user's arm by drawing from each arm's posterior.

Regret is the total outcome that a test loses by giving some users worse options, compared with giving everyone the best one from the start. Tests that shift users toward the better option as they learn aim to keep it low. This section counts it in orders, for a bandit and for a fixed split.

The code runs batched Thompson sampling, which updates the posteriors once a day. The bandit builds each arm's posterior with the same function as [chapter 7](#reading-the-odds), `beta_posterior`, from a uniform prior, so each arm's posterior is Beta with one plus its completed orders and one plus its users without an order.

The tutorial by Russo and colleagues defines the algorithm for Bernoulli arms ([arXiv 1707.02038](https://arxiv.org/abs/1707.02038)). Each round it draws every arm's success probability from that arm's posterior and plays the arm with the larger draw. The draw is of the success probability, not of the next user's outcome, which is a common misreading. The code updates the posteriors once a day, which is batched Thompson sampling. Each user that day would get one draw from the day's posteriors. The code draws the day's count for treatment at once, as a binomial draw with the day's users and the probability that treatment's rate is the larger, estimated from 1,000 posterior draws. A binomial counts the successes in N trials at one fixed probability ([NIST handbook, binomial distribution](https://www.itl.nist.gov/div898/handbook/eda/section3/eda366i.htm)), so the count is the one that a draw per user at that probability would give.

[Example: bandit-vs-fixed](../examples/bandit-vs-fixed.py)

One thousand repetitions of a test with 20 daily batches of 2,000 users are run, and the same schedule is run again with a fixed 50/50 split. The true ordering rates are {{out:bandit-vs-fixed:true rates}}, so treatment's rate is 10% above control's. The designs are compared on regret, here the orders lost: the expected orders lost against always showing the better arm, computed from the true rates. Bias, width and the no-effect rate describe the estimate each design leaves. The bias is the final estimate minus the true difference. The width is the width of the final estimate's 95% interval. The no-effect rate is how often that interval excludes zero when the two arms are the same.

Batched Thompson sampling loses {{out:bandit-vs-fixed:batched Thompson sampling, orders lost against the better arm}} over the test, and the fixed split loses {{out:bandit-vs-fixed:fixed split, orders lost against the better arm}}. The fixed split's loss does not vary from repetition to repetition, because half of every batch sees the worse arm however the test goes.

The bandit's final estimate has a bias of {{out:bandit-vs-fixed:batched Thompson sampling, bias of the final estimate}}, and the fixed split's is {{out:bandit-vs-fixed:fixed split, bias of the final estimate}}.

The bandit's interval is wider, at {{out:bandit-vs-fixed:batched Thompson sampling, width of its naive (Wald) 95% interval}} against {{out:bandit-vs-fixed:fixed split, width of its naive (Wald) 95% interval}} for the fixed split, because the bandit sent {{out:bandit-vs-fixed:batched Thompson sampling, share of users on treatment}} of users to treatment and left control with far fewer.

The interval printed for the bandit is the usual one, and after adaptive allocation it is naive. With no effect at all, it excludes zero in {{out:bandit-vs-fixed:batched Thompson sampling, no effect, naive interval excludes zero in 1,000 repetitions}}, against {{out:bandit-vs-fixed:fixed split, no effect, interval excludes zero in 1,000 repetitions}} for the fixed split.

The bias is the figure to read carefully. Shin and colleagues show that a sample mean taken after adaptive allocation is biased, and that the bias can be positive or negative ([arXiv 1902.00746](https://arxiv.org/abs/1902.00746)). In this setup the bias is positive, {{out:bandit-vs-fixed:batched Thompson sampling, bias as share of the true difference}} of the true difference. It does not show which sign another setup would give, so the run supports no general claim about the sign or the size.

The Open Bandit Dataset is a public log from a fashion platform. Its paper says that its logs came from Bernoulli Thompson sampling and from a uniform random policy, and that the dataset is licensed under CC BY 4.0 ([arXiv 2008.07146](https://arxiv.org/abs/2008.07146)). This chapter cites it and does not ship it.

Use a fixed split when the team must defend the estimate with its bias and its interval, as [the decision rule](#a-decision-rule-for-many-metrics) requires. Use a bandit when the orders lost during the test are the cost that matters and the decision can be revisited with a later test. A bandit's final estimate is not the estimate a fixed split gives, and a readout that reports one as the other misstates it. A bandit's own estimate needs care before its interval is read. Adaptive experiment designs complicate statistical inference, and Hadad and colleagues present estimators for adaptive trials that ensure asymptotically correct coverage ([arXiv 1911.02768](https://arxiv.org/abs/1911.02768)). This book does not cover those methods.

## Effects in segments {#effects-in-segments}

A heterogeneous treatment effect is an effect that isn't the same for everyone, such as a change that helps new users and does nothing for returning ones. A single average over all users hides it. A team that looks for such groups after the test has run is searching, and a search across many groups finds some by chance, the way a search across many metrics does.

The code takes the one A/A run of `aa-split`, where both arms run the same app, so no segment has a real effect. It takes random splits of that run's users, each user placed by a fair coin, and reads fifteen user segments on each split. The segments are groups such as the cities, the platforms, new or returning users, office or other users, and activity levels. One segment, new users, is named before the data, so it is tested once at 5%. The search covers all fifteen, uncorrected and with Holm.

[Example: segment-search](../examples/segment-search.py)

The split check on the A/A run passes at p {{out:segment-search:split check (SRM), p}}. The named segment is significant at 5% in {{out:segment-search:named segment significant at 5%, 500 splits}}, and its interval contains 5%. Search across all fifteen without a correction finds at least one significant segment in {{out:segment-search:any of 15 segments significant, uncorrected, 500 splits}}. With Holm across the fifteen, the share is {{out:segment-search:any of 15 segments significant, Holm, 500 splits}}.

The three shares say what a segment search does. Naming a segment before the data keeps its false finding near the level, and searching across segments without a correction makes a false finding in nearly half of the splits. The splits reuse one run's outcomes, so these shares describe that run's users and not every A/A test. For a wider treatment of subgroup effects, see [Causal Inference for Data Scientists](https://rollingedition.com/causal-inference-for-data-scientists/s/why-one-average-hides-who-gains), which this chapter names and does not cite for any result.

Name the segments in the plan before the data arrive, and test each one at the level the plan sets. A segment found by a search is a hypothesis, and the next test, with the segment written into its plan, shows whether it holds.

## A decision rule for many metrics {#a-decision-rule-for-many-metrics}

The plan's decision rule for `reorder-button`, which [chapter 1](#what-the-first-readout-shows) quoted, reads: ship if the primary's interval is above zero and each guardrail is within its margin; iterate if the primary is positive but the interval includes zero; stop otherwise. It was written for one primary metric and its guardrails.

Extended to many metrics, the rule keeps one primary metric, on which the decision rests, and each guardrail, which passes by non-inferiority at a margin fixed before the data. The other metrics inform the team. They can suggest the next test, but they are not a second decision, so reading them does not change the rule's lines. The rule ships only when the primary and every guardrail pass, so they are read together as one decision. If a team later uses one of them to decide, it joins the family and needs a correction from [the corrections section](#correcting-for-many-tests).

The rule as written has a case a team should settle before the test. A primary whose interval is above zero, with a guardrail that fails its margin, fits neither "ship", which needs every guardrail inside its margin, nor "iterate", which needs an interval that includes zero. The rule therefore gives {{out:guardrail-non-inferiority:decision if the primary is clear and a guardrail fails}}, and the guardrail example asserts that case. Chapter 1 made the same point for a readout with its guardrails unread. A team that wants a different line for that case must write it into the plan before the data arrive, and not choose it after seeing the result. [Chapter 10](#ship-iterate-or-stop) applies the rule to a full readout.

**Working rule:** Name one primary metric, its guardrails and their margins in the plan before the test starts. Read the test once, and apply the rule's lines in order. Read the other metrics as the reason for the next test, and correct for them if any of them is later used to decide.

## When many readings mislead {#when-many-readings-mislead}

The usual failure in production is not one bad test. A team reads a dashboard with dozens of metrics, sees that a few moved, and reports those. The metrics that moved include any that moved for a real reason and any that passed by luck, and a report that lists only the movers cannot separate them. The twenty-metric run in this chapter shows the size of the problem: uncorrected, {{out:twenty-metrics:uncorrected, false wins (any null metric) in 500 tests}} of its resampled tests reported a false win among the null metrics.

The fix is to report the family. The readout lists every metric read, each estimate with its interval, and the correction used, and it treats a metric added after the readout as a new comparison in the family. A team that reports only the metrics that moved has run a search, and the search needs a correction too.

The bandit is the other common failure. A team uses an adaptive design because it sends fewer users to a worse arm, and then defends the estimate as if the design were a fixed split. The bandit's final estimate has its own bias and its own interval, as [the bandit comparison](#bandits-against-a-fixed-split) showed. As [the bandit comparison](#bandits-against-a-fixed-split) says, its interval needs methods built for adaptive designs, which this book does not cover. A decision that has to be defended in review needs the fixed split's estimate and its interval, or a stated reason why the bandit's estimate is the one to use.

## Decisions on many comparisons {#decisions-on-many-comparisons}

This chapter made five decisions, and the rest of the book uses them.

- Every family in which any one win would change the decision is corrected over the whole family, with Bonferroni, Holm or Benjamini–Hochberg named in the plan. Bonferroni and Holm control the chance of any false win; Benjamini–Hochberg controls the share of false wins among the wins.
- Each guardrail passes by non-inferiority at a margin fixed before the data. The decision rule is applied as written, and a failed guardrail falls to the line the rule gives it.
- A test of several variants compares each with control with Bonferroni intervals beside Holm-adjusted p-values, and its sample size uses the level divided by the number of comparisons.
- A bandit is used only where the orders lost during a test are the cost that matters. A decision that must be defended uses a fixed split and its interval.
- Segments are named before the data and tested at the plan's level. A search across segments is corrected for the search, and any finding it gives is a hypothesis for a new test.
