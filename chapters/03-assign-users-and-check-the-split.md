---
chapter_id: assign-users-and-check-the-split
---

# Assign users and check the split

This chapter checks a split for sample-ratio mismatch, traces a broken split to its cause, and sets what each ramp step must catch.

[Chapter 1](#test-one-change-on-the-app) assigned the reorder button's users with a hash and then never asked whether the hash gave the planned split. The arms came out at {{out:srm-check:reorder-button assigned}}, and nobody checked whether a gap that size is chance. This chapter does that check, and then takes it to a harder case. The team's new checkout flow, `new-checkout`, ends with a treatment arm that is short of users, and the sign of its estimated effect depends on which users the analysis counts. Finding out why takes the same check, run on the right counts.

## Pick the unit of randomisation {#pick-the-unit-of-randomisation}

Every check on a split starts from one question: what did the test assign? The unit of randomisation, the unit for short, is the thing that the test assigns: a user, a session or a city.

The unit has to match the decision. The reorder button changes what a user sees on every visit, so the test assigns users: each user's visits must land in the same arm, or the team would be comparing a user who saw the button on Monday with one who saw it on Tuesday and calling the difference the button's effect. A session is the right unit when the change lives inside one visit and no user carries it to the next. A device is the unit when the change lives on one phone, and a person with two phones would then see both arms. A city is the unit when a change reaches a whole market at once, and [chapter 9](#find-what-time-and-users-do-to-a-test) works with cities for that reason, at the price of far fewer units than users.

**Working rule:** Randomise the unit that the decision is about, which is the unit the change reaches on each visit. Write that unit into the plan before the test starts, because the split check in the rest of this chapter counts that unit and nothing else.

## Hash users into arms {#hash-users-into-arms}

Assignment by hash has one property that a coin tossed on each visit lacks: the same user gets the same arm every time. Chapter 1 used that property, and this section explains the rule behind it.

A bucket is one of a fixed number of slots that users are sorted into by hashing their ID. An experiment gives each version a range of buckets, so a user always gets the same version without the assignment being stored. The team can recompute any user's arm from the ID. This book uses 10,000 buckets, and each arm takes a run of them. Control takes the lower half and treatment the upper half, so the arm is the bucket's range, and the bucket is never the arm's name.

If the hash took the ID alone, every experiment would split the users the same way. A salt, in an experiment, is a string added to each user's ID before hashing it to decide which version the user gets. A different salt for each experiment keeps its split of users unrelated to the others'. This book gives each experiment its own salt, except that experiments sharing a layer share the layer's salt ([below](#who-counts-as-in-the-test)). The bucket is the first eight bytes of the SHA-256 of the salt, a colon and the user ID, read as a whole number and taken modulo 10,000.

[Example: hash-buckets](../examples/hash-buckets.py)

Hash the reorder button's {{out:hash-buckets:users}} users with the planned salt and with two other salts, then change the salt to see what moves. Each salt splits the users close to evenly. With the planned salt, control gets {{out:hash-buckets:salt reorder-button, control users}} and treatment gets {{out:hash-buckets:salt reorder-button, treatment users}}. The other two salts give shares that are as close to a half.

The part to keep is what happens when the salt changes in the middle of a test. Changing the salt moves {{out:hash-buckets:users whose arm changes when the salt changes}} of the users to the other arm. A new salt gives each user a fresh bucket, unrelated to the old one, so a user keeps the same arm only by chance, about half the time. This is the effect that chapter 1 said a change of salt would have. Its arms no longer hold the users they started with, so the comparison at the end is not a comparison of the arms the plan set up.

**Working rule:** Write the salt into the plan and keep it unchanged from the first day of the test to the last; if it must change, start a new test with a new plan.

## Who counts as in the test {#who-counts-as-in-the-test}

Assignment and counting are different things. A user can be assigned to an arm and never see the change, because the app crashes before it logs the change, or because the user only opens the app outside the test. A test therefore needs three more terms, and it has to fix all three before the data arrive.

The first is exposure. Exposed, in an experiment, describes a user who reached the point where the versions differ, rather than one who was only assigned to a version. Counting only exposed users can remove noise from people the change couldn't have affected, but it skews the result if the change itself affects who is counted. In this book, a user is exposed when the app first logs that they saw their arm.

The second is the trigger. A trigger, in an experiment, is a condition that users must meet to be counted in the analysis, such as opening the page that changed. It leaves out those whom the change couldn't have affected, whose results would only dilute the effect and add noise. The change mustn't affect who meets it. The reorder button's test has no trigger: every assigned user counts, whether or not they open the app. A test whose change reaches only some users, such as a substitution that only shows when a product is out of stock, has a trigger, and [chapter 10](#test-model-backed-features-and-make-the-call) analyses one.

The third is the layer. A layer, in online experiments, is a group of tests that share out the users, so that no user is in two of them. Tests in different layers split the same users independently, so many can run at once.

How this book keeps a layer's tests apart is its own rule. Tang and colleagues describe overlapping experiments in layers, where each request is in at most one experiment per layer and each layer changes only its own parameters, and they assign each experiment its own cookie ranges, 'cookie mods', which keep two experiments apart in their system ([Tang and colleagues, 2010](https://doi.org/10.1145/1835804.1835810)). This book's version is simpler. The experiments of one layer share one [salt](#hash-users-into-arms) and take separate ranges of its buckets, which keeps them apart. Experiments in different layers use different salts, which makes their splits independent, so a user can be in one experiment from each layer at once.

[Example: hash-buckets](../examples/hash-buckets.py) checks both points. Two experiments in the checkout layer, each given a quarter of the layer's buckets, have {{out:hash-buckets:checkout layer, payment-form test users}} and {{out:hash-buckets:checkout layer, delivery-slot test users}} users, and none is in both ({{out:hash-buckets:checkout layer, users in both}}). Two layers, each split 50/50 on its own salt, overlap at the chance rate: {{out:hash-buckets:checkout treatment users also in ranking treatment}} of the checkout layer's treatment users are in the ranking layer's treatment.

**Working rule:** Give each layer one salt, and give each experiment in the layer its own range of the layer's buckets. Never give two layers the same salt, or their experiments will split users the same way instead of independently.

## Check the split {#check-the-split}

A split that is not exactly even is not a broken split. A fair coin tossed for 40,000 users does not give exactly 20,000 heads, so the question is whether the gap is larger than chance allows. A sample-ratio mismatch (SRM) is when an experiment's group sizes differ from the planned split by more than chance explains, such as 52/48 instead of 50/50 over many users. It signals a fault, so the results shouldn't be trusted until the cause is known.

The check is a chi-square test. Multiply the total count by each arm's planned share to get that arm's expected count. For each arm, subtract the expected count from the observed count, square the difference, and divide by the expected count. The chi-square statistic is the sum over the arms. With two arms the p-value comes from the chi-square distribution with one degree of freedom, which is the number of arms minus one ([NIST's handbook](https://itl.nist.gov/div898/handbook/eda/section3/eda35f.htm) gives the degrees-of-freedom rule). The book's line is p below 0.001: the check runs before every read of every test, so a strict line keeps false alarms on sound splits to about one in a thousand, and the price is that a small loss can pass, as the sizing paragraph and the [ramp](#ramp-up-in-steps)'s small steps show. A p-value under that line is a sign of a broken split, not a finding about the product, and the read waits until the cause is known.

[Example: srm-check](../examples/srm-check.py)

The button's split passes, by hand and in scipy. The check runs on its assigned split first by hand, then with scipy's `chisquare`, which gives the same statistic once the planned counts are passed in. Scipy assumes equal expected counts unless it is told otherwise, so the example passes the planned counts through `f_exp`, and the equal split shows in the code ([scipy's chisquare](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chisquare.html), at {{version:scipy}}). Its chi-square is {{out:srm-check:reorder-button chi-square}} and its p-value is {{out:srm-check:reorder-button p-value}}. The gap chapter 1 showed is chance at this size.

The A/A split passes on its exposed users, with a chi-square of {{out:srm-check:aa-split exposed chi-square}} and a p-value of {{out:srm-check:aa-split exposed p-value}}. Its arms were never meant to differ, so passing is what the check should do.

The `new-checkout` split on its exposed users does not pass. The arms hold {{out:srm-check:new-checkout exposed}}, with a chi-square of {{out:srm-check:new-checkout exposed chi-square}} and a p-value {{out:srm-check:new-checkout exposed p-value}}. The check shows that the split is not the planned one, and not why. [Fabijan and colleagues (2019)](https://doi.org/10.1145/3292500.3330722) call an SRM a symptom with many possible causes, as a fever is a symptom of several illnesses, and the next section finds this one.

**Working rule:** Run the SRM check on the counts that the analysis uses, before any read of the test. When p is below 0.001, stop the read until the cause is found, and write the cause into the readout.

## The planted crash {#the-planted-crash}

An exposed split that is off means some treatment users have lost their exposure, and the next question is where. The crash here is the one written into the simulator, so its cause is known by construction. A real team would have to find it from the counts, and this section does the same.

[Example: find-the-crash](../examples/find-the-crash.py)

The missing exposures sit in one cell. Count the assigned and exposed users of `new-checkout` in each platform, app version and arm, and the cell with the largest gap between the two is the one to look at. In the treatment arm on Android 4.12, {{out:find-the-crash:Android 4.12, treatment}}. That cell is the deficit: {{out:find-the-crash:cell with the deficit}}. Every other cell loses only users with no session in the test at all, a small share of each cell's users, alike in both arms.

The mechanism is what makes this a crash rather than a fault in the assignment. Exposure is logged at the first session in the test. A user whose app crashes before that session never logs one, and so drops out of the exposed count without an error. The split of assigned users is untouched, because the crashing users were assigned and are still counted as assigned. The loss shows only in the exposed split, which is the split that the [check section](#check-the-split) reads.

The crash removes the exposure of {{out:ramp-catches-crash:50% step, crashing users among them}} of treatment's {{out:ramp-catches-crash:50% step, treated users}} assigned users, a small share of that arm. The team first ran `new-checkout` on 40,000 users, and at that size the exposed split did not reach the book's line, in part because chance had given treatment more assigned users than control. So the test runs on 100,000 users, so that the split check catches a loss of that size, a choice made after the 40,000-user run missed it. [The plan](../examples/experiments/new-checkout/plan.toml) states the size, and [chapter 4](#size-a-test-before-it-starts) covers how size sets what a check can detect.

The crash also changes the estimate, and the way to see how much is to compare three estimates of the same change. Before running it, decide which of the three estimates you expect to land nearest the simulator's effect on users who can open the checkout, and whether the exposed-only one will land above or below the one on all assigned users.

[Example: crash-bias](../examples/crash-bias.py)

The first comparison uses only the exposed users, and it is the one a team might read first. It gives {{out:crash-bias:naive estimate, exposed users}}. The simulator's intent-to-treat effect, which counts every assigned user, is {{out:crash-bias:true effect (simulator), intent-to-treat}}, so the two point estimates differ in sign. In treatment the crashed users never log an exposure, so their zero orders leave the comparison. In control nobody crashes, so the Android 4.12 users who would have crashed stay in. The arms then hold different users, and the comparison is neither the effect on all assigned users nor the effect on users who could open the checkout.

An intent-to-treat estimate is an experiment's result computed over everyone assigned to each group, whether or not they received or used the change. It keeps the groups comparable, but it dilutes the effect when many people never saw the change. Here it gives a crashed user zero orders, and it comes to {{out:crash-bias:intent-to-treat estimate, assigned users}}. Its interval excludes zero, and it contains the simulator's intent-to-treat effect. The third comparison, among users who did not crash, is {{out:crash-bias:non-crash estimate, users who did not crash}}. Its interval contains the non-crash effect the simulator was built with, which is {{out:crash-bias:true effect (simulator), non-crash users}}. Among users who can open the checkout, the simulator's effect is positive, and this run's estimate agrees in sign, though its interval includes zero. The loss in the intent-to-treat comparison comes from the users who crash.

The prediction is answered in one sentence: the exposed-only estimate landed above the all-assigned one, as predicted, but it tied with the non-crash estimate for nearest to the effect on users who can open the checkout, so this run does not separate them. The exposed-only contrast's expected value ({{out:crash-bias:expected value (simulator), exposed-only contrast}}) sits close to the non-crash effect ({{out:crash-bias:true effect (simulator), non-crash users}}), because the only difference between their users is control's Android 4.12 users, a small group. This run doesn't show that difference, since the exposed and non-crash estimates print the same value and each interval is far wider than the gap between the expected values. What the run shows is the gap from the exposed estimate to the intent-to-treat estimate, which comes from dropping the crashed users' zeros. The exposed interval includes zero, so this run doesn't settle the sign of the exposed comparison.

**Working rule:** Estimate the effect on all assigned users, and count a user who crashed as having no orders. Use an exposed-only comparison as a check on a crash, next to the split check, and never as the effect of the change.

## Split by session {#split-by-session}

A test can assign an arm to each session rather than to each user, and then the same user can meet both arms. The `session-split` experiment does this on purpose, so it shows how many users are affected.

[Example: both-arms-per-user](../examples/both-arms-per-user.py)

Each session here gets its own ID, which is hashed to an arm, and the users whose sessions fall in each arm are then counted. Most users see both arms, {{out:both-arms-per-user:users who see both arms}}. The share is high because each session's arm is an independent draw, and a user with several sessions is likely to draw both arms. The share therefore depends on how many sessions each user has, and a heavier user is more likely to see both arms. Among the {{out:both-arms-per-user:users with two or more sessions}} users with two or more sessions, {{out:both-arms-per-user:share of those who see both arms}} see both arms.

The split itself is still random, and each session is still assigned fairly. What changes is [the unit of the decision](#pick-the-unit-of-randomisation). A user who sees both arms cannot be placed in one arm for the comparison without choosing how to count that user, and this test gives no answer to that choice. Reading the test per user means choosing one arm for each user who saw two, and the comparison then depends on which choice the team made. [Chapter 5](#choose-and-compute-the-metrics) says what such a test can estimate when it is analysed by the session.

## Ramp up in steps {#ramp-up-in-steps}

A change that might crash for some users is safer when it goes to a small share first. A ramp-up is the release of a change to a growing share of users in steps, such as 1%, then 5%, then half, with a check at each step before the next. A fault caught at an early step reaches few people. That only protects the team if the check run at each step would notice trouble at that step's size.

Each step is a threshold on the same buckets, and the [split check](#check-the-split) reads each step's split. The 1% step takes the users whose bucket is at or above 9,900, the 5% step those at or above 9,500, and the 50% step those at or above 5,000, which are the test's treatment buckets. Because the thresholds are nested, a user treated at 1% is still treated at 5%, and each step adds users without moving anyone out. A new salt at each step would break that, and the [production section](#when-the-split-breaks-in-production) says how.

[Example: ramp-catches-crash](../examples/ramp-catches-crash.py)

Ramp `new-checkout` through the three steps and check each step's exposed split against its share. At the 1% step, {{out:ramp-catches-crash:1% step, treated users}} users are treated, and {{out:ramp-catches-crash:1% step, treated users missing exposure}} of them have no exposure. The exposed split has p {{out:ramp-catches-crash:1% step, exposed split p-value}}, and the 5% step's has p {{out:ramp-catches-crash:5% step, exposed split p-value}}, both over the line.

The split check at the book's line fires at 50% and not at 1% or 5%; the 50% numbers are in [check the split](#check-the-split). At 5%, {{out:ramp-catches-crash:5% step, treated users}} users are treated, and {{out:ramp-catches-crash:5% step, treated users missing exposure}} of them have no exposure, of whom {{out:ramp-catches-crash:5% step, crashing users among them}} are crashing users.

At 50% the rule fires, with p {{out:ramp-catches-crash:50% step, exposed split p-value}}, and {{out:ramp-catches-crash:50% step, treated users missing exposure}} treated users have no exposure.

The cell count shows the crash at every step, where the split check does not fire until 50%. Among treated users, the cell with the lowest exposure is Android 4.12 at each step: at 1%, {{out:ramp-catches-crash:1% step, treated cell with the lowest exposure}}; at 5%, {{out:ramp-catches-crash:5% step, treated cell with the lowest exposure}}; at 50%, {{out:ramp-catches-crash:50% step, treated cell with the lowest exposure}}.

**Working rule:** Ramp on one salt, with nested thresholds that grow into the test's treatment range. At each step, run the SRM check on the exposed split and count treated users' exposure by platform and app version; hold the ramp when p is below 0.001 or when a cell of treated users logs no exposures. A small step gives the split check too little to go on, so its cell count is the check that can catch a crash early.

## A mismatch in real data {#a-mismatch-in-real-data}

The simulator's crash was built in, so its cause is known. A real archive of tests gives no such answer, and the book can only count what the archive records. The Upworthy Research Archive is a time series of 32,487 experiments on Upworthy.com, in which each reader's browser session was assigned at random to a package ([Matias and colleagues, 2021](https://doi.org/10.1038/s41597-021-00934-7)). The copy this book ships is the archive's exploratory set, with {{out:upworthy-srm-by-month:tests}} tests, and impressions for each arm.

The archive doesn't record what split each test planned, so the book assumes equal shares, and every flag in this section depends on that. The paper says each session was assigned to a package at random, but no source the book read states equal shares.

[Example: upworthy-srm-by-month](../examples/upworthy-srm-by-month.py)

Each test's impressions are checked against an equal split at p below 0.001, each against the chi-square distribution with its number of arms minus one degrees of freedom, by hand and with scipy's `chisquare`, which assumes equal counts by default. The two agree on every test, and the example asserts it. Across the copy, {{out:upworthy-srm-by-month:flagged at p < 0.001}} tests are flagged, where chance alone would flag about {{out:upworthy-srm-by-month:expected by chance at p < 0.001}} of those tests. Of the flagged tests, {{out:upworthy-srm-by-month:flagged, first seen 2013-06 to 2014-01}} were first seen between June 2013 and January 2014.

{{fig:flagged-tests-by-month}} shows the share of tests flagged in each month of first sight. The eight months from June 2013 to January 2014 are in accent. The months from July to December 2013 stand far above the rest, and the window's first and last months stand above every month outside it. The most flagged month is December 2013, with {{out:upworthy-srm-by-month:most flags, 2013-12}}.

![Bars of the share of tests flagged in each month first seen, from 2013 to 2015: the eight months from June 2013 to January 2014 are in accent; the months from July to December 2013 stand far above the rest, and the window's first and last months stand above every month outside it](../examples/figures/flagged-tests-by-month.svg "Share of tests flagged at p below 0.001, by month first seen; June 2013 to January 2014 in accent")

The flagged test with the smallest p-value is {{out:upworthy-srm-by-month:flagged test with the smallest p}}. Its impressions are uneven across its arms: arm 2 received {{out:upworthy-srm-by-month:5348bd88fe9c5a1bf500001b, arm 2}}, and arm 3 received {{out:upworthy-srm-by-month:5348bd88fe9c5a1bf500001b, arm 3}}. The archive records no cause for this test, and the book does not supply one.

The archive's authors reported this problem in 2024. [Matias and colleagues (2024)](https://doi.org/10.1038/s41597-024-03600-w) correct the archive's paper: tests run between 25 June 2013 and 10 January 2014 may have been affected, which the correction puts at 7,004 A/B tests, or 22% of experiments, across the full archive. They recommend omitting every experiment in that window from causal analysis. Their explanation, which they label a hypothesis, is that a web cache served one arm at a time in that window. Their [June 2024 update](https://upworthy.natematias.com/2024-06-upworthy-archive-update.html) adds a column that flags tests whose randomisation is in doubt, and the correction calls that column `problem`. The copy this book ships has no `problem` column, so the book cannot use the authors' flag. It does not claim the authors' method either. The update says the analysis "can't prove it either way", and this section does not try to.

The two counts measure different things. The book's {{out:upworthy-srm-by-month:flagged at p < 0.001}} comes from a copy with a stated equal-split assumption, and the authors' 7,004 comes from the full archive with their own check. Both point to the same window, and the book's flags fall almost entirely in the months it spans. A 2026 preprint on transporting effects across time also leaves that window out, following the 2024 correction ([arXiv 2603.07018](https://arxiv.org/abs/2603.07018)).

**Working rule:** Before a historical archive answers a causal question, check each test's split against the planned split, and omit the windows that its maintainers flag, as the authors recommend. Say in the write-up that any equal-split assumption is the analyst's own.

## Hashing IDs in logs {#hashing-ids-in-logs}

The assignment log records which arm each user saw. An analyst reading that log should be able to count users per arm without holding the user IDs, so each row holds a hash of the ID rather than the ID itself. Assignment uses a salted SHA-256 because a bucket only needs to be stable and well mixed, and nothing is lost if someone reads the salt in the plan. A log pseudonym is different. Anyone who can recompute it can match a known ID to its row, so the safer choice for IDs written to logs is a keyed hash, an HMAC with SHA-256 under a log key. A salt written in a plan or in code can be read by anyone who reads them, whereas a key is kept secret, apart from the logs and the code.

The row also keeps the arm, so counts per arm need no ID. [Data Governance as Code](https://rollingedition.com/data-governance-as-code/s/consistent-pseudonyms) builds its pseudonym as an HMAC with SHA-256 under a key that only one job holds, and names HMAC (RFC 2104) as the construction for keying a hash.

**Working rule:** Write a keyed HMAC of the user ID into an assignment log, never the raw ID or a hash under the assignment salt, and keep the key apart from the logs and the code.

## When the split breaks in production {#when-the-split-breaks-in-production}

Three failures in production look like a clean test until the split check is run on the right counts.

The first is a salt changed in the middle of a test. It moves about half the users to the other arm, so the comparison at the end mixes two sets of users, as the [hash section](#hash-users-into-arms) showed. The fix is to keep the salt in the plan and to treat a changed salt as the start of a new test.

The second is a ramp step that re-randomises. If each step draws a fresh assignment instead of cutting the same buckets, users move between arms at every step. A user who saw the change at one step may be in control at the next, and the arms no longer hold the users they started with. The [ramp section](#ramp-up-in-steps) keeps the thresholds nested for this reason.

The third is a log that drops crashing users without an error. The `new-checkout` crash is the case. The crashing users were assigned, and their app never logged a session, so a comparison of logged users shows a gap and no error message says why. The [planted crash](#the-planted-crash) section found it from the exposed counts, and only the exposed counts showed it.

## Decisions on assignment {#decisions-on-assignment}

- **Randomise the unit that the decision is about.** The reorder button assigns users, because each user sees it on every visit. A session-level test puts most users in both arms, as [split by session](#split-by-session) showed.
- **Write the salt into the plan and keep it fixed.** A changed salt moves about half the users, so no comparison across the change is a comparison of the planned arms.
- **Give each layer one salt, each experiment its own range of it, and no two layers the same salt.** Separate ranges keep experiments in one layer apart; separate salts keep layers independent.
- **Run the SRM check on the counts that the analysis uses, before any read.** A p-value below 0.001 stops the read until its cause is known.
- **Estimate on all assigned users.** An exposed-only comparison is a check on a crash, not the effect of the change.
- **Ramp on nested thresholds that grow into the treatment range, and check each step's exposed split and its treated cells.** A step too small for the split check can still show a crash in a cell of treated users.

A split is checked on the counts that the analysis reads, and a crash removes users from those counts without an error. [Chapter 5](#choose-and-compute-the-metrics) runs this check before it first reads the free-delivery test, and from [chapter 7](#stop-early-without-fooling-yourself) on, every example that reads a simulated test's arms prints the check first, so none of them reads a flagged split as a result.
