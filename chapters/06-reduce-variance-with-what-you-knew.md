---
chapter_id: reduce-variance-with-what-you-knew
---

# Reduce variance with what you knew before

This chapter tightens a test's interval with what each user did before it began, checks that adjustment three ways, and shows why a covariate measured after assignment biases the result.

The free-delivery threshold test that [chapter 4](#size-a-test-before-it-starts) sized has 50,000 users. Its interval is set by how much those users' orders vary, and part of that variation is already known. Each user has weeks of orders behind them before the test starts. [Chapter 1's list of what is still rough](#what-is-still-rough) set four weeks of unused history aside for this chapter, and this chapter uses it on the test that chapter 4 sized. It uses each user's orders in the 28 days before the test to predict part of what they order during the test, subtracts that part, and compares the arms on what is left. The spread of the difference shrinks, and the estimate keeps its meaning.

The adjustment works only for some measurements. A covariate has to be something the change cannot move, and much of this chapter is about the measurements to refuse. Every example here uses the free-delivery threshold test. Its outcome is orders per user over the 14 test days, which run from day 0 to day 13, and its covariate is orders over the 28 days before, from day minus 28 to day minus 1.

## A covariate measured before the test {#a-covariate-measured-before-the-test}

A covariate is a measurement of each user or other unit, besides its group and its outcome, that an analysis takes into account, such as past spending. In an experiment, one taken before the start can reduce noise without biasing the result. This chapter adjusts only for pre-treatment covariates, measured before assignment, which the change cannot move. The test's arms come from the hash rule that [chapter 3](#assign-users-and-check-the-split) checks, so each user's history is whatever it was before the change reached them. No arm can move a day that ended before the test began.

That is the whole argument for using history. Randomisation gives each arm a fair sample of the same users, so the two arms' histories differ only by chance. A gap in history between the arms says nothing about the change. It is a gap the adjustment can correct, and the correction is only honest because the history was fixed before the change could act on it.

The history has to stop on the day before the test starts, which in this book is day minus 1. In this book's test the first day is day 0, and the history window is days minus 28 to minus 1. Chapters 1 to 4 never read those days, and [chapter 5](#capping-heavy-tails) used them only to set its capping threshold. This chapter is the first to put them into an estimate.

**Working rule:** Use a covariate only when every value of it was measured before the first day of assignment. Write its window, and the day the window ends, into the plan before the test starts. A measurement that the test could have moved stays out of the adjustment, however well it predicts the outcome.

## Adjust with CUPED {#adjust-with-cuped}

[Chapter 4's sample-size formula](#sample-size-by-formula) takes σ, the spread of one user's outcome, and the users that the formula requires grow with σ squared. Chapter 4 computes {{out:sample-size-by-hand:free-delivery-threshold, users needed for 5% at 80% power, both arms}} users for a 5% effect at 80% power, both arms together, and the plan sets {{out:sample-size-by-hand:free-delivery-threshold, users planned, both arms}} for this test. With a covariate, the spread that matters is the spread of the adjusted outcome. The paper's algebra makes it the unadjusted spread times the square root of one minus the squared correlation between outcome and covariate. The formula's σ squared falls by that factor, and so do the users it requires. The users saved in this section are counted against the same 50,000.

CUPED, short for controlled-experiment using pre-experiment data, is a way to make an A/B test more precise. It adjusts each user's outcome by what their earlier behaviour predicts, which removes variation the change didn't cause, so smaller effects can be detected. Deng, Xu, Kohavi and Walker (2013) introduced it, and set out its form, in a [WSDM paper](https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf). In the book's notation, with Y the outcome and X the covariate:

```
adjusted outcome = Y - theta * (X - mean of X over both arms)
theta = covariance of Y and X / variance of X
```

The formula subtracts θ times each user's centred pre-test value from their outcome, with θ chosen to remove the most variance. θ is the CUPED coefficient. It is the slope of the outcome on the covariate, so a user with one more order before the test has θ more orders in the test taken away. The adjustment removes the part of each user's test orders that their history predicts. X is centred on its mean over all users in the test, so the adjusted outcome keeps the overall average. Each arm's mean moves by θ times that arm's covariate gap from it, which is what moves the difference below.

The paper shows one thing about this form that matters here: the variance of the adjusted difference is the unadjusted variance times one minus the squared correlation between the outcome and the covariate. With θ estimated from the test's own data, the adjusted difference is unbiased in large samples, because its bias shrinks as n grows ([Lin 2013](https://arxiv.org/abs/1208.2301)), provided the covariate was measured before assignment. The paper reports that on Bing's experiments the method cut variance by about 50%, which it presents as the same power with half the users. That is one platform's result.

The book's θ is computed inside each arm first. Each arm is centred on its own mean, and the slope is taken over both arms together. The difference between the arms therefore cannot enter θ.

[Example: cuped-by-hand](../examples/cuped-by-hand.py)

The adjustment takes out {{out:cuped-by-hand:share of variance removed}} of the variance of the difference, worth {{out:cuped-by-hand:users saved for the same precision}} users at the same precision.

θ comes out at {{out:cuped-by-hand:theta}}, and the variance of the estimated difference falls by {{out:cuped-by-hand:share of variance removed}}.

The point estimate moves too, and the reason is [the chance gap from the first section](#a-covariate-measured-before-the-test). In the 28 days before the test, treatment minus control was {{out:cuped-by-hand:pre-test orders per user, treatment minus control}} orders per user. The treatment arm's users had ordered slightly less before the test, by chance. The adjustment subtracts θ times that gap, so it credits treatment for the shortfall, and the adjusted estimate sits higher than the unadjusted one. The unadjusted difference is {{out:cuped-by-hand:unadjusted difference}}. The adjusted difference is {{out:cuped-by-hand:CUPED-adjusted difference}}. The simulator's effect, printed as the truth, is {{out:cuped-by-hand:true effect (simulator)}}.

On this run, the adjustment changes what the interval says. The unadjusted interval includes zero, and the adjusted one does not. The adjusted estimate is also closer to the simulator's effect. One run does not show that the adjustment always lands nearer the truth. What the theory promises is an estimate that is unbiased in large samples, with a smaller spread, as long as the covariate comes from before assignment.

**Working rule:** Report the unadjusted difference beside the adjusted one, each with its interval and n. When the two estimates differ a lot, look at the covariate's gap between the arms before you trust the adjusted interval, and report that gap with the result.

## Check the adjustment with a regression {#regression-adjustment}

Many teams already run regressions on their tests, and they will ask whether the adjustment is one. For this design it gives the same estimate. Regression adjustment is a way to estimate a treatment's effect: fit a regression of the outcome on the treatment and on characteristics measured before it. The treatment's coefficient then compares like with like on those characteristics, which can reduce bias in observational data and noise in experiments. Here it is an ordinary least squares fit of the outcome on the arm and on the centred covariate, with standard errors that stay valid when users' outcomes vary by different amounts:

```
orders = a + b * treatment + c * (covariate - its mean)
```

The fit has one slope, c, shared by both arms, and no treatment-by-covariate interaction. The coefficient b on the arm is the effect. With one slope for both arms, that slope is the pooled within-arm θ from [adjust with CUPED](#adjust-with-cuped), so b is the CUPED difference. The point estimate matches, and the interval agrees to three decimals.

The robust standard errors are there because of a result by Lin (2013), ["Agnostic notes on regression adjustments to experimental data: Reexamining Freedman's critique"](https://arxiv.org/abs/1208.2301) in the *Annals of Applied Statistics*. It shows that the Huber–White sandwich standard error is consistent or asymptotically conservative, whether or not the interactions are in the model. The same paper shows that least squares adjustment with a full set of treatment-by-covariate interactions cannot hurt asymptotic precision, while without the interactions it can. This chapter's fit has no interactions, and its interval is the no-interaction fit's interval. Nothing in the examples tests whether the interacted fit would do better.

[Example: cuped-three-ways](../examples/cuped-three-ways.py)

Three fits give the same difference and the same interval to the printed digits: this book's regression code, a statsmodels OLS fit with HC1 standard errors, one form of the sandwich (statsmodels {{version:statsmodels}}), and tea-tasting's covariate option (tea-tasting {{version:tea-tasting}}). tea-tasting has no separate CUPED class. Its `Mean` takes a `covariate` argument and fits its slope over both arms pooled, without centring each arm first, so its estimate differs from the book's in the sixth decimal. The example's assertions require the statsmodels fit to match this book's code to rounding error, and tea-tasting's estimate to lie within 0.0005 of it.

All three print {{out:cuped-three-ways:book's regression code, diff}}, each with its interval and n.

**Working rule:** Fit the adjustment as a regression when the team already runs one, with robust standard errors. Say whether the arms share one slope, and centre the covariate on its overall mean, so that the arm's coefficient stays the average effect once interactions are in. Add treatment-by-covariate interactions when you want the no-loss result that Lin gives.

## Predict the covariate from history {#predicting-the-covariate}

A single number, orders in the 28 days before the test, summarises a user's history in one way. Sessions, basket size and the user's city are also measured before the test, and any of them may carry information about the orders. This chapter calls such a covariate CUPAC and builds it as follows. It replaces the single pre-test value with a prediction from several features, fitted on earlier history only.

The predictor is a least-squares fit. Its inputs are the features of an earlier window, days minus 56 to minus 29: each user's orders, sessions and basket size, a flag for the `is_new` field, and indicators for two cities and two platforms. Its target is the orders in the window after that, days minus 28 to minus 1. The fitted coefficients are then applied to the features of the 28 days before the test, and the prediction for each user becomes the covariate. The lagged orders are in the features on purpose, because the target is the next window's orders, and they are the feature closest to it. The fit never sees the test, and the arm and the test's outcome are never inputs.

A fit on the same window it predicts would look better than it is. [Chapter 5](#choose-and-compute-the-metrics) uses the same history-only rule for its capping thresholds.

Before running it, guess whether a predictor built from eight features will remove much more of the variance than the pre-test orders alone.

[Example: cupac](../examples/cupac.py)

The fitted predictor explains {{out:cupac:history fit, share of the window-B orders explained (in sample)}} of the variation in the orders of the 28 days before the test, in sample. That figure describes the fit, and it says little about the test.

The test's measure is how much variance the covariate removes from the difference. [CUPED](#adjust-with-cuped) removes {{out:cupac:CUPED, share of variance removed}} and CUPAC removes {{out:cupac:CUPAC, share of variance removed}}. In users, the saving is {{out:cupac:CUPED, users saved for the same precision}} for CUPED and {{out:cupac:CUPAC, users saved for the same precision}} for CUPAC.

The CUPAC-adjusted difference is {{out:cupac:CUPAC-adjusted difference}}, against a simulator effect of {{out:cupac:true effect (simulator)}}.

On this data the two covariates remove the same share to the printed digit, and CUPAC does not beat CUPED. The prediction is almost the pre-test orders themselves, with a correlation of {{out:cupac:correlation of the CUPAC covariate with pre-test orders}}, so the predictor's other features have little to add. This section compares the two on the test to show the method. That comparison is not how to choose one. This chapter does not claim that CUPAC is better, and it quotes no other team's CUPAC result.

**Working rule:** Choose between the pre-test value and a predictor before the test, on history alone. For example, compare the variance each removes from the difference on an A/A split of past days. Name the chosen covariate in the plan. We recommend the plain pre-test value unless the predictor removes a larger share there, because a single measured value is easier to check than a fitted one.

## Stratify by city {#stratify-by-city}

City is another measure fixed before the test, and it can be used without a regression. Post-stratification is an analysis step that splits an experiment's users into groups by a trait the change can't affect, such as country, compares treatment and control within each group, then averages the differences, weighted by group size. It makes the estimate more precise when outcomes differ between the groups. Here the groups are the cities, and each one's weight is its share of the test's users. Stratified randomisation does the splitting at assignment, which this book's hash rule doesn't.

A city is a fixed attribute of the user, and the change cannot move it, so it meets [the same condition as the covariate in the first section](#a-covariate-measured-before-the-test). Each group must hold users in both arms. A group with users in one arm only has no difference to average.

[Example: post-stratify-by-city](../examples/post-stratify-by-city.py)

Post-stratified by city, the difference is {{out:post-stratify-by-city:post-stratified by city, diff}}, against an unadjusted {{out:post-stratify-by-city:unadjusted, diff}}. City removes {{out:post-stratify-by-city:share of variance removed by city}} of the variance. CUPED removes {{out:cuped-by-hand:share of variance removed}} of it on the same users, so the city measure is far weaker. The example prints each estimate with its interval and n.

Stratifying removes only the spread between the cities' average orders, because `stratified_difference` adds only the within-city variances. It helps only as much as the cities differ in those averages.

**Working rule:** Choose the strata before the test, from measures the change cannot move, and check that every stratum holds users in both arms. Report the stratified estimate with its interval and n, beside the unadjusted one. When a measure's groups differ little in their average outcome on history, a pre-test covariate will do more.

## What must never be a covariate {#what-must-never-be-a-covariate}

A measurement taken during the test must never be a covariate in this adjustment, however well it predicts the outcome. The change can move it, and the [CUPED adjustment](#adjust-with-cuped) then removes part of the effect it was meant to measure. The covariate's job is to describe the users before the change, and a measure taken during the change describes the change too.

Take a measure the change does move: the orders each user places on test days 0 to 2, which this section calls the first-three-days covariate. Those days are part of the 14-day outcome window, days 0 to 13, so the covariate is a slice of the outcome itself. The adjustment compares treatment and control users who had the same number of those orders. If treatment raised those orders, the comparison holds back part of the difference that the treatment made. No primary source is cited here for the general rule.

[Example: post-assignment-covariate](../examples/post-assignment-covariate.py)

Treatment moves the first-three-days covariate by {{out:post-assignment-covariate:first-three-days orders, treatment minus control}}. Adjusting for pre-test orders alone gives {{out:post-assignment-covariate:adjusted for pre-test orders, diff}}, close to the simulator's effect of {{out:post-assignment-covariate:true effect (simulator)}}.

Adding the first-three-days covariate as well moves the estimate to {{out:post-assignment-covariate:adjusted for pre-test and first-three-days orders, diff}}, a shift of {{out:post-assignment-covariate:shift from adding the first-three-days covariate}}, measured from the unrounded estimates. The unadjusted difference, for comparison, is {{out:post-assignment-covariate:unadjusted, diff}}. One run shows the direction of the bias, not its size.

An assertion fails if adding the first-three-days covariate does not lower the estimate.

## Compute the estimate from warehouse sums {#the-warehouse-version}

Test data usually lives in a warehouse as one row per user per day, and the analyst would rather not pull every row into Python to compute a difference. The [CUPED estimate](#adjust-with-cuped) needs less than the rows. For each arm it needs the count of users, the sums of the outcome and the covariate, the sums of their squares, and the sum of their product. These per-arm sums are all that the estimate and its interval need, so they are all that has to leave the warehouse.

At the pinned version, DuckDB ({{version:duckdb}}) returns a sum of squared integers as a 128-bit integer, so those sums come back exact and do not round. The query keeps the sums as whole numbers, and the code computes the pooled θ from the cross-products.

[Example: cuped-in-sql](../examples/cuped-in-sql.py)

The treatment arm's sum of orders in the test is {{out:cuped-in-sql:treatment sum of orders in the test, exact}}, an exact integer. The estimate from the warehouse sums is {{out:cuped-in-sql:SQL CUPED difference}}, and the estimate from the user-level values in Python is {{out:cuped-in-sql:Python CUPED difference}}. An assertion holds the two to within a billionth, so they are one estimate computed two ways.

tea-tasting can also compute these sums inside a warehouse through Ibis, a library that writes the warehouse's SQL for you; this book does not run that path.

**Working rule:** Compute the per-arm sums in the warehouse and the adjusted estimate in code, and check the two against one row-level run, as this example does. Then only the sums need to leave the warehouse.

## When a covariate goes wrong {#when-a-covariate-goes-wrong}

Every way a covariate goes wrong in production comes from when it was chosen or measured, not from the formula.

The first way is a covariate chosen after the test. A team looks at several measures after the readout, keeps the one that moves the interval most, and reports that one. That is a choice made after seeing a result, and the plan should name the covariate before the test starts, as it names the metric.

The second is a covariate measured during the test, which [the section on post-assignment covariates](#what-must-never-be-a-covariate) shows biases the estimate. The third is a history window that reaches the test. A query with the wrong end date can make a window include day 0, and then the covariate is a measure that the change may have moved. The window's last day must be the day before the first day of the test.

The fourth is a predictor fitted on the test's own outcomes. Such a predictor is not a measurement taken before the test, and the condition in [a covariate measured before the test](#a-covariate-measured-before-the-test) no longer holds.

**Working rule:** Have the analysis build the covariate from the window written in the plan, and stop with an error when that window's last day is not the day before the test's first day.

## Decisions on variance reduction {#decisions-on-variance-reduction}

[Chapter 10's readout](#the-readout) checks the free-delivery test's covariate balance and applies this adjustment as a regression on the covariates that the test's plan names, so the choices in this list carry into it. The decisions this chapter made are these:

- Use a covariate measured before the first day of assignment, and write its window into the plan.
- Keep the unadjusted estimate on the page next to every adjusted one, each with its interval and n.
- Fit the adjustment as a regression when the team already runs one, with robust standard errors, and add interactions when the no-loss result matters.
- Choose between the pre-test value and a predictor on history, before the test, and name the choice in the plan.
- Compute the per-arm sums in the warehouse and the estimate in code, and check the two against a row-level run.
- Name the strata before the test, from measures the change cannot move.

History that the change could not touch buys precision at no cost to the estimate's meaning, and the same arithmetic turns into bias as soon as the covariate is measured after the change begins.
