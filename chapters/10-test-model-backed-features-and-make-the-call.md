---
chapter_id: test-model-backed-features-and-make-the-call
---

# Test model-backed features, and make the call

The data science team's substitution model acts only when an item a user wants is out of stock, and the free-delivery test that [chapter 4](#sample-size-by-formula) sized is still waiting for its call. This last chapter tests a feature that reaches only some users, reads it on those users and on everyone, and ends with a decision that the team can act on. It reads the substitution model's effect on the users it reaches, sets an offline comparison of two models beside the online effect of the model against no model, and writes the readout for the free-delivery test. The readout ends in one word, and [chapter 1](#what-the-first-readout-shows) introduced the rule that gives it.

## Trigger the analysis on the stock-out {#trigger-on-the-stock-out}

A test of a change that reaches only some users has a readout problem. The readout reads every assigned user, and most of them never meet the change, so their orders dilute its effect. The app's substitution model shows a replacement only when a product a user wants is out of stock. [Chapter 3](#who-counts-as-in-the-test) named the condition that limits an analysis to the users a change can reach, a trigger, and pointed to this chapter for one.

A triggered analysis of an experiment counts, in every group, only the users the change could have affected, such as those who reached the changed page. Leaving out everyone else removes noise, so smaller effects can be detected, as long as the change itself doesn't alter who is counted. The analysis estimates the effect on those users, and dilution converts that into the effect on all users. They are different quantities, and each has its own truth.

Here the trigger is a stock-out at any point in the test's 14 days. The simulator takes the trigger from what each user would do without the model, for users in both arms, so the trigger is fixed before assignment and both arms share it. In a real test, the control arm logs every time the model would have run, and the trigger uses only events that the model cannot change. Of the assigned users, {{out:triggered-vs-all:triggered users}} are triggered.

Before you run the example, predict whether the triggered estimate's interval will contain the triggered truth, and what you would conclude if it did not.

[Example: triggered-vs-all](../examples/triggered-vs-all.py)

The split check for a sample-ratio mismatch (SRM) runs twice, once on all assigned users and once on the triggered users, because each read of the arms needs one. It passes on both: p {{out:triggered-vs-all:split check (SRM), p}} for all users and p {{out:triggered-vs-all:split check (SRM), p, triggered users}} for the triggered users.

The triggered estimate misses its truth on this run. The triggered estimate, treatment minus control, is {{out:triggered-vs-all:triggered users, orders per user}} orders per user. Its truth is {{out:triggered-vs-all:true effect (simulator), triggered users}}, and the interval does not contain it. [Chapter 2](#how-often-the-interval-covers-the-truth) showed that an interval misses its truth on some runs, and this is one of them. The printed run is the one the fixed seed draws, and no run that lands nearer the truth is swapped in for it.

To see whether this run is unusual for the estimator, the example re-assigns the same users many times over. It shuffles the arm labels across users, keeps the arm counts, and reads each user's outcome under the arm they land in, so no new simulation runs. The printed line reads {{out:triggered-vs-all:triggered estimate over 200 re-assignments}}. This run's estimate is {{out:triggered-vs-all:this run's triggered estimate, in SDs from that mean}} SDs from that mean, on the low side. Over those re-assignments the estimator's average sits close to the truth. This run is one low draw from it. The interval is about as wide as that spread, so it is the right width. A 95% interval misses on about 1 run in 20, and a draw {{out:triggered-vs-all:this run's triggered estimate, in SDs from that mean}} SDs from that mean, in either direction, is rarer than that.

The diluted read is the other half. Read on every assigned user, the same feature's effect is {{out:triggered-vs-all:all assigned users, diluted, orders per user}}, and its truth is {{out:triggered-vs-all:true effect (simulator), all assigned users}}. The example does not dilute a number with a formula. Reading every assigned user is the diluted effect, so no formula is needed when the arms are in hand.

Dilution of an absolute effect on a per-user mean is a rescale: the triggered share times the triggered effect, because the users whom the change never reaches add nothing to it. Dilution of a relative effect is not, because its base changes. The example prints the rescale of the absolute effect, {{out:triggered-vs-all:rescale of the absolute effect, triggered share times triggered truth}}, beside the all-users truth, {{out:triggered-vs-all:true effect (simulator), all assigned users}}, and the two agree. The naive rescale of the relative effect, {{out:triggered-vs-all:naive rescale of the relative effect, triggered share times triggered relative truth (not an estimate)}}, misses. It divides the triggered effect by the triggered users' control mean, which is the base in the triggered truth, {{out:triggered-vs-all:true effect (simulator), triggered users}}. The diluted relative effect divides by the all-users control mean, the base in the all-users truth. Each printed relative estimate divides by the control mean realised in its own run, so it need not match the base in its truth. The right relative is the rescaled absolute effect divided by the all-users control mean. A ratio metric, such as cancellation rate, needs its own dilution formula. [Deng and Hu (2015)](https://doi.org/10.1145/2684822.2685307) observe that practitioners often apply approximate or even wrong dilution formulas, and say that deriving and applying them correctly is not trivial.

**Working rule:** Write the trigger into the plan before the test starts. Read the triggered users with their own truth, read every assigned user for the diluted effect, and never report the triggered effect as the product's effect.

## Offline accuracy against online effect {#offline-accuracy-against-online-effect}

The triggered read measured the model's effect on orders, and the team also has a measure from before any user saw it. A model can score better on past cases and still not change what users do, so both results are needed before a decision. Offline evaluation scores a model on logged cases with known answers, held out from its training, with no users involved. Online evaluation measures a model by what real users do when it serves them, such as whether they buy. Comparing two models fairly takes randomisation, usually of users, as in an A/B test. The released [Evaluating LLM Applications](https://rollingedition.com/evaluating-llm-applications/s/variants-on-traffic) book puts the point this way: "Random assignment, and an interval read the way the rest of this chapter reads one, are what turn a live comparison into a test."

This example compares a new model's top-1 ranking with the incumbent's on held-out stock-outs. A stock-out is held out when the model was not trained on it, and each case has a known correct item. It then reads the same online run as [the triggered read](#trigger-on-the-stock-out), so the online numbers are the ones already printed there. Online, the control arm runs without the substitution model, and the treatment arm runs with it, which is what the plan's hypothesis compares. No arm of the online test runs the incumbent. The offline pair is two ranking models, so the two sides measure different things.

[Example: offline-vs-online](../examples/offline-vs-online.py)

The offline cases are drawn at the accuracies that the example sets, so the printed accuracies check that draw. They stand in for an offline evaluation, showing how the comparison is read, but they do not measure either model. Here the two models' cases are drawn independently. A real evaluation scores both models on the same cases and compares them paired, for example with McNemar's test, which gives a narrower interval when the two models get the same cases right. A team's offline evaluation needs its own logged cases. Here the incumbent is correct on {{out:offline-vs-online:incumbent, top-1 correct on held-out stock-outs}}, and the new model on {{out:offline-vs-online:new model, top-1 correct on held-out stock-outs}}. The offline gain is {{out:offline-vs-online:offline gain, relative}}, where n is the incumbent (control) then the new model (treatment).

The online side is the same run as [the triggered read](#trigger-on-the-stock-out). On triggered users the effect is {{out:offline-vs-online:online, triggered users, relative}}, where n is control then treatment, and its truth is {{out:offline-vs-online:true effect (simulator), triggered users}}. Read on every assigned user, the diluted effect is {{out:offline-vs-online:online, all assigned users, diluted, relative}}, against a truth of {{out:offline-vs-online:true effect (simulator), all assigned users}}.

The two sides differ twice. They compare different pairs: offline, a new model against the incumbent; online, the model against no model. And they are in different units: the offline gain is in top-1 accuracy, and the online effect is in orders. So a large offline gain does not promise a gain of any size in orders, and the two figures are read side by side, not set against each other.

[Gilotte et al. (2018)](https://arxiv.org/abs/1801.07030) compare, on one recommender system, counterfactual offline estimates of its online gain, which are not accuracy scores, with the results of 39 online A/B tests on that system. Gilotte et al. argue that the two kinds of error cost different amounts. A false positive costs only the length of the online test that follows it. A false negative is "an actual improvement of the system that will never be tested online due to a mistake in the offline estimation." A good model that never reaches an online test is a gain that the team never sees, while a wasted test costs only its own length.

**Working rule:** Read the offline gain beside the online effect, each with its interval and n, and name what each measures. We recommend treating an offline gain as the reason to run the online test. We do not recommend shipping on it.

## Guardrails for model features {#guardrails-for-model-features}

A model feature can help the users it reaches and still cost the business in ways its primary metric does not show. Three guardrails matter here: refunds, serving cost and latency. Each is a metric that must not get worse by more than its margin, and each margin is written into the plan before the test, as [chapter 5](#one-primary-metric-decided-first) set out for the free-delivery test.

Refunds can rise when a substitute is one the customer does not want, even when orders rise too. Serving cost is what the model costs to run on each stock-out, and it is a cost the test has to read. Latency is how long a user waits for a substitute. The released [Observability for LLM Applications](https://rollingedition.com/observability-for-llm-applications/s/tokens-and-cost) book attributes tokens and cost to each step, and it finds where the latency comes from, in its [latency sources](https://rollingedition.com/observability-for-llm-applications/s/latency-sources) section.

The simulator has no refunds, no serving cost and no latency. This section therefore gives no numbers for them, and the readout in this chapter does not read them. A team has to measure all three in its own test, so this section names the three, and [the readout](#the-readout) leaves them out.

**Working rule:** Every model feature carries refunds, serving cost and latency as guardrails, each with the metric that measures it and its margin, named in the plan. A model whose primary metric is clear does not ship while a guardrail fails its margin.

## Experiments on people {#experiments-on-people}

A test gives one user a change that another user does not get, and the team decides for both. [Polonioli et al. (2023)](https://link.springer.com/article/10.1007/s11023-023-09644-y) set out the ethics of online controlled experiments, and this section follows their framework. It is not legal advice, and the paper does not give any.

The first question is consent. Polonioli et al. discuss a 2014 study on a social network's feed and argue that this was "arguably a weak form of consent, as participants did not know that they were in the experiment, were not provided with any way to opt out, and were not informed about its scope or intent, its potential risks, or whether data would be kept confidential."

The second question is harm. The paper's framework has four principles, autonomy, fairness, non-maleficence and beneficence, and two of them bear most on a test: autonomy and non-maleficence. Autonomy, in the ethics of experiments on people, is the principle that a person's right to make their own choices should be respected. A test puts it at risk when people don't know that they are in it or can't opt out. Non-maleficence is "Do not harm individuals", and for A/B testing the paper's principle is that the risk of psychological or emotional harm be kept to a minimum. The framework is the authors' proposal, and a team can use it as one set of questions.

The third question is review. Polonioli et al. note that some countries require research institutions to have an institutional review board as a condition of federal funding, and that this does not apply to company-sponsored research. We recommend that a company review its own designs, since no IRB rule reaches them. They list an IRB's goals as upholding respect for persons, beneficence and justice.

Harm also has a limit that the three questions do not set out, and the 2014 study shows the kind of change in question. As Polonioli et al. describe it, the study tested whether emotions were contagious by showing people fewer positive or negative posts in the News Feed. We recommend not testing a change whose purpose is to move how people feel, or whose harm the team could not detect and undo during the test, on the paper's non-maleficence principle: "A/B testing should minimize the risk of causing psychological or emotional harm." We think the substitution model puts in an item that the user did not choose, which is a question of consent and autonomy. We think the free-delivery test charges some users for a delivery that others get free, which is a question of harm that the team can check, since cancellations are already a guardrail.

Before launch, the plan says what each user is told, what harm the team checks for during the test, and who reviews the design. We recommend writing these three in; a team that cannot name them has not finished its plan.

## The readout {#the-readout}

[Chapter 1](#what-the-first-readout-shows) defined the readout as the record that the team decides from, and read one test once. This section extends that readout to the free-delivery test that chapter 4 sized. The split check comes before any estimate. The covariates are checked for balance and used in the adjustment. Each guardrail is read as a non-inferiority test against its margin, and the decision rule gives the word. Every choice was fixed before the data arrived, in the plan or in an earlier chapter's decisions, and the test is read once, after day 13, as [the stopping decisions](#decisions-on-stopping) set.

The plan names four covariates: each user's orders and sessions in the 28 days before the test, and their city and platform. A covariate, as [chapter 6](#a-covariate-measured-before-the-test) defined it, is a measurement of each user besides their arm and their outcome, and that chapter allows only ones measured before assignment.

Balance is how alike an experiment's groups are on characteristics measured before it starts, such as age or past activity. Random assignment gives it on average, so a gap too large for chance is a sign that something went wrong in the assignment. Here it compares the two arms on each covariate. It is printed before any estimate because, like the split check, it reads no outcome.

The adjustment is a regression on the four covariates, as [regression adjustment](#regression-adjustment) sets out. The plan fixed these four before the test, and [chapter 6's decisions](#decisions-on-variance-reduction) fix the method, a regression with robust standard errors, so the adjusted primary is the one the rule reads.

[Example: readout](../examples/readout.py)

The readout runs in the plan's order. The split check comes first. The arm counts are {{out:readout:users per arm}}, and the check gives p {{out:readout:split check (SRM), p}}. Then the balance is printed, one standardised difference per covariate. The largest is {{out:readout:covariate balance, orders_pre_28d (standardised difference)}} for orders in the 28 days before the test, and the others are smaller.

The primary metric is orders per user. Unadjusted, its difference is {{out:readout:primary, unadjusted, orders per user}} orders per user. Adjusted on the four covariates, it is {{out:readout:primary, adjusted on the plan's four covariates, orders per user}} orders per user. The unadjusted interval includes zero, and the adjusted interval does not. The adjustment also moves the estimate up, because treatment users ordered a little less before the test (the covariate balance check, {{out:readout:covariate balance, orders_pre_28d (standardised difference)}}), and the regression corrects for that gap, as it did in [chapter 6](#adjust-with-cuped). The rule reads the adjusted primary, as the plan fixed before the test.

Each guardrail is read as a non-inferiority test. A pass means the bad end of the interval is inside the margin, and the margins were fixed in [chapter 5](#one-primary-metric-decided-first). Delivery minutes per order is {{out:readout:delivery_minutes_per_order}}, and its upper end is inside its margin of {{out:readout:delivery_minutes_per_order, margin (plan)}}. Cancellation rate is {{out:readout:cancellation_rate}}, and its upper end is inside its margin of {{out:readout:cancellation_rate, margin (plan)}}. Revenue per user is {{out:readout:revenue_cents_per_user, relative}}, where n is control then treatment, against a margin of {{out:readout:revenue_cents_per_user, margin (plan)}}. Its lower end is past its margin, so this guardrail fails. [Chapter 8](#guardrails-as-non-inferiority) sets out the method. Each relative interval here treats the control mean as fixed. An interval that also counts the control mean's uncertainty is a little different and gives the same verdict.

The rule gives {{out:readout:decision by the plan's rule}}. The primary's interval is above zero, so the rule does not give iterate. Its ship line needs every guardrail inside its margin, and revenue is not. A clear primary with a failed guardrail falls to stop, which is the case that [chapter 8](#a-decision-rule-for-many-metrics) recorded for the rule.

The simulator's truth for the primary is printed last, after the decision: {{out:readout:true effect (simulator), primary, orders per user}}. It is positive, so the simulator built a gain in orders. The rule did not read that truth. It read only the intervals that a real team would see, and they gave the same word whatever the truth was.

## Ship, iterate or stop {#ship-iterate-or-stop}

Stop is the word, and it is the right one to record even with a clear primary, because the rule was written to stop exactly this case. [Chapter 8](#a-decision-rule-for-many-metrics) extended chapter 1's rule to many metrics: one primary metric and each guardrail count toward the word, and the other metrics inform the next test. This readout applies that extended rule as written.

Stop does not mean that the free-delivery threshold cannot work. It means the change as tested does not pass the rule. The revenue guardrail's interval cannot rule out a loss larger than its margin, and the rule ships only when every guardrail is inside its margin.

The word also depends on the adjustment. The unadjusted primary's interval includes zero, so by the rule's second line the word would be iterate. The adjustment was fixed before the test, in the plan's covariates and chapter 6's decisions, so the word is stop. A team that chose the adjustment after reading both readings would be making the choice that [chapter 6](#when-a-covariate-goes-wrong) shows the cost of.

The readout also cannot see some things. The test covers 14 days, and [two weeks against the long run](#two-weeks-against-the-long-run) shows, for another of the app's tests, that a fortnight's effect is a read of that fortnight, and that the long run may differ. The readout is user-level. [The user-level estimate](#the-user-level-estimate) shows, for the delivery discount, that a user-level effect is not the global one. A lower threshold adds orders that load the same couriers, so the same question applies here, and [users who share couriers](#users-who-share-couriers) names the interference. A ship decision would need the global effect checked, and this readout does not check it.

If the team wants a different threshold, it writes a new plan and runs a new test, as [chapter 1's decisions](#decisions-for-the-first-test) set out for any change to a plan's inputs.

What goes wrong in production is a readout written without its decision rule, so that the word is chosen after the numbers are in. The plan prevents it, and the readout prints the word the plan gives.

**Working rule:** Write the rule, the primary, the guardrails and their margins, the covariates and the read-once date into the plan. Read the test once, and record the word the rule gives, even when it is stop. Name what the readout cannot see before any decision to ship.

## Decisions on the call {#decisions-on-the-call}

The call rests on five choices, each written into the plan or its example.

- A triggered effect is read on the users it reaches, beside the read on every assigned user, and each has its own truth.
- Dilution multiplies a per-user mean's absolute triggered effect by the triggered share. A relative effect is never multiplied by the share, and a ratio metric needs its own formula.
- An offline gain is read beside the online effect, and it is a reason to run a test, not a reason to ship.
- An experiment on people has a written plan for what each user is told, the harm the team checks for, and the review of the design.
- The readout's split check, adjustment, guardrails and rule are fixed before the data, the test is read once, and the word is recorded, even when the word is stop.

You can now take a test from its question to its call: write a plan with its rule, its margins and its covariates, check the split before any estimate, read a primary with its interval and each guardrail against its margin, and read a feature that reaches some users on those users and on everyone. You can set an offline result beside an online one before you decide, and name what must be reviewed before a test runs on people.

Most of the work that makes a test trustworthy happens before the first user is assigned, and the readout's job is to apply what that work fixed.
