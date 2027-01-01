# SomatoSense

Explore real somatosensory recordings from a macaque reaching task. Compare a causal linear readout with measured hand motion during unexpected mechanical disturbances.

## Neural replay

With Python 3.14, create the environment below and run `MPLCONFIGDIR=work/mpl work/env/bin/python verify.py`. This downloads the 1.82 GB recording, verifies SHA-256, fits the decoder, builds replay.html and compares the report with the reference results. Open replay.html locally. No server required.

Start on trial 800, hide measurements, rewind and play at 0.1×. Reveal the recorded hand and compare the force arrows (40 canvas pixels per newton). Joint geometry is illustrative. The shaded rectangle uses independent coordinate error quantiles. Raster ticks to the right of the cursor are future observations excluded from the readout.

[Explore the recording](notebooks/01_recording.ipynb) in a Jupyter environment with the project dependencies. Trial 800 is a worked example.

![Trial 800](outputs/recording.png)


From this directory with Python 3.14 on macOS or Linux, run

    mkdir -p work outputs
    python3 -m venv work/env
    work/env/bin/pip install -r requirements.txt
    curl -fL https://api.dandiarchive.org/api/assets/ded26b6c-418d-43f5-8a37-dfd072c2dbd4/download/ -o work/full.nwb
    MPLCONFIGDIR=work/mpl work/env/bin/python stage01.py work/full.nwb > outputs/results.txt

Create outputs/ before shell redirection if missing. Use the complete 1822876234-byte labeled file. The initial analysis read selected byte ranges of this asset, including all spike times and the required behavioral windows. Scratch files are not complete NWB downloads.

Source https://dandiarchive.org/dandiset/000127 and https://elifesciences.org/articles/48198 (Chowdhury et al.). The separate test file lacks behavioral targets. This custom analysis uses all 65 units including 16 held out for the NLB neuron prediction challenge. It is not a benchmark submission.

At 20 ms steps from -100 to +240 ms relative to recorded movement onset, predict simultaneous planar position, velocity and handle force from counts 0–50, 50–100 and 100–200 ms before each sample. Exclude the current millisecond. Training-only scaling, fixed ridge penalty 0.1 for mean squared loss. The decoder receives no event markers. Targets use the archive's filtering. Causality describes the spike inputs only.

Scores use Euclidean vector RMSE and pooled R² relative to the evaluation subset's mean vector. Columns are position (mm), velocity (mm/s) and force (N). Clock uses the training trajectory at each aligned time. Shuffle permutes predictions within bump and non-bump validation groups once as a descriptive control. Bands show the 90th percentile absolute error by coordinate and time from five training folds. They are pointwise reference widths, not trial-specific posterior uncertainty. Coverage order is x,y for each target. Representative trial is the upper median bump by position RMSE.

## Recording audit

The Han file has 826 trial rows. Exclude 462 with split none. All 364 train/val rows have result R. Training includes 131 bumps and 141 non-bumps, validation 40 and 52 respectively. Recorded bump time presence agrees with ctr_hold_bump. Validation bump counts at 0 through 315 degrees in 45-degree steps are 5, 3, 3, 6, 3, 6, 6, 8. Across eligible trials bump time minus movement onset ranges from -27 to +49 ms. Minimum movement onset separation is 1.823 s. The trial table also includes start, stop, target onset, go cue, target and condition directions.

There are 1,017,465 spike timestamps and four observation intervals per unit. All analysis windows and histories must lie inside trial and observation boundaries. Behavior starts at zero with 2,223,449 samples per series at 1 kHz. Position and velocity each have two channels and conversion 0.01 to SI. Force has three forces and three moments, of which only Fx and Fy enter here. Joint angles and velocities have seven channels each, muscle lengths and velocities 39 each. No separate hand acceleration series appeared in the behavior group. Only the used variables were checked for sample quality. Test asset f907b288-a9b4-4c6e-9d66-6812f306e253 has 98 trials, 49 units and no behavior group under processing.

Confidence intervals resample whole validation trials in pairs across models, 2,000 draws, conditional on this fitted model and session. Positive clock-minus-ridge error differences favor neural decoding. These intervals do not cover changes across sessions or retraining.

## Lesson 1 · From spikes to force

In the local replay, press **Trial 800 · movement onset** and reveal measurements. The handle was bumped 15 ms earlier. The recorded Y force is 1.099 N. The model estimates 0.378 N. Advance four frames (80 ms) and compare again. Which changed more, the measurement or the prediction?

Click a raster row to inspect one recorded unit. For each of three windows, ridge regression subtracts the training mean count, divides by the training standard deviation and multiplies by a learned weight. The training target mean plus all 195 terms gives one predicted coordinate. Even zero spikes can contribute when a unit usually fires in that window.

At onset, unit 2601 adds about 0.093 N across its three windows. Replacing its counts with their training means gives 0.285 N. This measures sensitivity of a fixed readout. Other units may carry similar information, and the experiment cannot establish what that unit causes or what the animal felt.

Proprioception concerns sensing the body's position and movement. Switch from force to hand position. Compare the timing of the two errors. Mechanical forces and movement covary here, so successful force prediction alone cannot establish independent force coding.

## Lesson 2 · Does direction predict firing?

Open Population Explorer in the generated replay. Select unit 2601. Switch from Reach target to Bump direction. The training peak moves from 356° to 115°, but the bump fit loses to a constant on validation trials. The apparent shift is insufficient evidence for a change in preferred direction. Compare unit 2501 on reaches and 5101 on bumps as strong illustrative cases selected after scoring.

For each unit and condition, count spikes in [0,150) ms after movement onset and divide by 0.15 s. Fit rate = intercept + b cos(θ) + c sin(θ) by least squares on training trials. The peak is atan2(c,b). The angle is the task label, which covaries with motion and force. This descriptive encoding analysis cannot isolate proprioception or establish disturbance detection.

[Results](outputs/tuning.txt) compare validation MSE with each unit’s condition-specific training mean. Positive gain favors tuning. The population score pools squared errors, so high-rate units can dominate. Improved unit counts are descriptive. Intervals resample validation trials 5,000 times with the trained model fixed. A one-sided permutation check shuffles predicted trial rows 4,999 times within each condition, preserving the population vector and assuming exchangeable trials. Both tests concern this session. Different trial sets and noise levels preclude interpreting the score gap as evidence that reaches encode direction more strongly.

## Lesson 3 · How many dimensions carry direction?

![Population reconstruction, direction readout and held-out trajectories](outputs/manifold.png)

Run `MPLBACKEND=Agg MPLCONFIGDIR=work/mpl work/env/bin/python experiments/manifold.py` after verification. [Full scores and confidence intervals](outputs/manifold.csv).

Each point along a trajectory starts as 65 spike counts from the preceding 100 ms. Frames run from −100 to +240 ms around movement onset in 20 ms steps. Overlapping windows smooth the paths. We standardize each unit and fit one PCA basis on 272 training trials across both conditions. The first two axes show validation trial averages for two example directions. Their signs are arbitrary. No validation frames enter the fit.

**Left** · Ten axes retain 31.2% of squared validation activity relative to the training mean, compared with 20.1% for 100 control fits that independently shuffle training trials within each unit. This control preserves shared event timing but disrupts both common direction and other trial-specific covariation.

**Middle** · At +160 ms, separate ridge models predict the cosine and sine of the reach target or imposed bump direction from the preceding 100 ms. Each uses centered features, an unpenalized intercept and 0.1 penalty under mean squared loss. Scores measure squared vector error reduction relative to the training mean vector, not classification accuracy. The 65-axis model is equivalent to ridge on all standardized units by rotation invariance.

**Right** · Ten axes retain much of the directional signal even though the two plotted axes capture only 12.2% of overall activity. A path represents a population state, not the physical path of the hand. The small example groups illustrate trajectories only.

At ten axes the score gap to all 65 is 3.5 percentage points for reaches (95% interval −5.6 to 12.3) and 3.6 for bumps (−1.0 to 8.4). Intervals pair 2,000 whole-trial bootstrap draws within each validation condition, holding training fixed. Ten is an illustrative comparison among eight ranks. These exploratory results reuse the same 52 reaches and 40 bumps as earlier lessons. They establish neither equivalence nor a minimum feedback bandwidth. A shared basis with separate readouts leaves cross-condition transfer open.

## Lesson 4 · Can a reach decoder handle a push?

![Same-condition and transferred direction readouts](outputs/transfer.png)

Run `MPLBACKEND=Agg MPLCONFIGDIR=work/mpl work/env/bin/python experiments/transfer.py` after verification. [Angle summary](outputs/transfer_summary.csv) · [Time course](outputs/transfer.csv) · [Individual task predictions](outputs/transfer_trials.csv).

At +160 ms, a model trained on voluntary reaches missed the direction of measured hand displacement on bump trials by 106.3° on average. A single model trained on both conditions without a condition input missed by 21.4°. A bump specialist missed by 11.4°. The pooled model uses more examples and sees both regimes. This is a useful design comparison, not an isolated effect of diversity.

**Protocol.** At each time fit independent ridge readouts using 65 spike counts in the preceding 100 ms. Standardization, intercept and weights use only the selected training trials (141 reaches, 131 bumps or both). Penalty 0.1 under mean squared loss. No PCA or condition input. Test on the same 52 reaches or 40 bumps. Each model predicts a unit vector target using unconstrained Cartesian outputs. The plot uses reach target and imposed bump angles. Zero vector loss is one, unlike Lesson 3's training mean baseline. Negative gain means higher loss than always predicting zero. The summary also refits using actual hand displacement from onset through +150 ms for a common physical outcome. Angular error ignores vector length. Intervals resample validation trials 5,000 times with models fixed. Gap intervals pair the same trials.

**Motion check.** Greedily pair validation trials without replacement by smallest mean squared path difference (10 ms samples, onset through +150 ms, relative to starting position). Require identical task direction, headings within 20° and displacement ratio at most 1.5. These exploratory criteria yield 22 pairs covering seven directions. The reach-only error on matched bump displacement remains 105.4°. Matching uses behavior for evaluation only. Speed profiles, muscle activity, timing and other factors can still differ.

**Interpretation.** A fixed readout trained on one condition transfers poorly here. This does not establish separate neural codes or rule out a shared representation. The analysis reuses one session's validation split, and movement alignment is retrospective. The time course cannot establish online detection latency.

## Lesson 5 · Does detecting a bump improve direction decoding?

![Detector response and instantaneous mixture errors](outputs/context.png)

Run `MPLBACKEND=Agg MPLCONFIGDIR=work/mpl work/env/bin/python experiments/context.py`. [Trial results](outputs/context.csv). The figure aligns detector scores for display only. Points above the diagonal indicate worse estimates from the instantaneous mixture.

A logistic model scans each eligible trial every 20 ms after 100 ms of history. Inputs are two consecutive 50 ms spike counts per unit. Training labels mark 20–200 ms after bumps. Standardization and fitting use the 272 training trials only. Two consecutive scores at least 0.5 start an alarm. Count the first alarm within 0–200 ms as a hit and every alarm outside that interval as false.

On validation, 32/40 bumps triggered alarms with a median 83.5 ms delay among hits. Six false alarms occurred over 262.62 monitored seconds, four on three of 52 reach trials and two on bump trials. These are trial scans with known boundaries in one task. Task phase and movement may help classification. The delay includes binning and confirmation.

We evaluated hand displacement direction at +160 ms relative to measured movement onset as in Lesson 4. Only the detector runs without movement alignment. We blended the two specialist vectors with the latest available score before measuring absolute angular error.

| Model | Reach | Bump | Overall |
|---|---:|---:|---:|
| Pooled | 18.0° | 21.4° | 19.5° |
| Instantaneous mixture | 20.4° | 48.9° | 32.8° |
| Recent peak mixture | 20.7° | 21.6° | 21.1° |
| Known condition | 20.4° | 11.4° | 16.5° |

After seeing the instantaneous failure we tried the maximum of seven trailing scores spanning 120 ms. This exploratory change recovered much of the loss. Pooled minus peak mean error was −1.6° (95% paired bootstrap interval −6.1° to +2.5°, 5,000 validation trial resamples). The same validation set has informed multiple analyses. Independent confirmation remains necessary. Detector scores are uncalibrated and do not measure direction uncertainty.

## Lesson 6 · Can a dynamical model improve neural reconstruction?

![Trial 800, ellipse coverage and neural prediction errors](outputs/kalman.png)

Run `MPLCONFIGDIR=work/mpl MPLBACKEND=Agg work/env/bin/python experiments/kalman.py`. [Aggregate RMSE and paired intervals](outputs/kalman.csv) · [Trial replay estimates](outputs/kalman_frames.csv).

Fit a linear Gaussian Kalman filter on 272 training trials. The state contains planar hand position and velocity. An affine transition predicts the next state every 20 ms. A second affine model predicts 65 spike counts over the preceding 20 ms from the current state. Both use least squares with empirical residual covariances. Observation noise receives 10% shrinkage toward isotropic noise. Gaussian count errors are an approximation. Each trial starts with the training distribution at −100 ms. The script checks that changing future counts leaves past estimates unchanged.

Across 92 validation trials, propagating the initial state alone gave 28.65 mm position RMSE. Stage 01 ridge gave 16.77 mm and filtering gave 13.86 mm. A follow-up ridge control with the same 20 ms bins as the filter achieved 13.76 mm and 118.94 mm/s versus 131.42 mm/s for filtering. This control trains a separate model for each elapsed frame, so it requires movement alignment. Both comparisons use retrospectively aligned windows. Neither demonstrates continuous tracking.

Intervals use 5,000 paired trial resamples conditional on training. Columns pos and vel report original ridge minus filter, hpos and hvel report history ridge minus filter. The latter position interval spans −1.32 to +1.11 mm. On bumps the filter scored 13.55 mm vs 14.79 mm for history ridge, with an inconclusive difference.

The nominal 90% position ellipse covers 88.9% of frames overall and 87.5% on bumps. Its size depends only on frame index. Coverage varies over time. The right panel measures disagreement between observed and predicted counts, weighted by inverse predicted covariance. A rise around bumps motivates testing this signal against voluntary motion and the Stage 03a detector. It does not estimate the probability of a bump.

## Lesson 7 · Can prediction errors identify unexpected bumps?

![Cumulative detections and false alarms](outputs/alarms.png)

Run `MPLBACKEND=Agg MPLCONFIGDIR=work/mpl work/env/bin/python experiments/alarms.py`. [Thresholds and scores](outputs/alarms.csv) · [Trial-level alarms](outputs/alarm_trials.csv)

The spike classifier and hybrid detected the same 30 of 40 bumps with two false alarms each over 262.62 seconds of held-out scans. Each triggered on trial 800 at 121 ms. The hybrid triggered 20 ms earlier on trial 341 and 20 ms later on 637. The innovation score detected only three bumps and produced 13 false alarms, ten during voluntary reaches. Its 68 ms conditional median describes only those three successes. The overlapping curves show why the simple classifier remains the reference.

All methods scan from 100 ms after trial start in 20 ms steps. They receive no movement onset or condition at inference. The spike model uses Lesson 5 logistic regression. The Kalman model learns on aligned training windows and resets at each trial start. Its detector averages five consecutive normalized squared prediction errors over 100 ms. The hybrid adds the five individual errors to the spike classifier. The filter sees longer history through its state. Training on movement windows may poorly represent other trial phases.

Thresholds were chosen independently using five stratified folds of the 272 training trials. Every fold refits the filter and classifiers. Search 201 score quantiles from 90% through 100% plus silence, maximizing hits under 1.5 false alarms per monitored minute, breaking ties by fewer false alarms then higher threshold. This is an exploratory operating budget. Validation rates can differ. The spike threshold rose from the earlier fixed 0.5 to 0.622, trading two hits for four fewer false alarms.

Require two consecutive scores above or equal to threshold. Count each rising edge outside 0–200 ms after a bump as false. Count only the first in-window alarm toward latency and recall. Trial boundaries are known. The 92 validation trials come from one repeatedly analyzed session. Results concern this specific scalar error summary and hybrid, and do not establish general performance in continuous use.

## Lesson 8 · Why did ten bumps escape detection?

![Scores on all missed bumps with frozen alarm threshold](outputs/misses.png)

Run `MPLCONFIGDIR=work/mpl MPLBACKEND=Agg work/env/bin/python experiments/misses.py` after Lesson 7. The audit verifies all saved spike alarm latencies and false counts. [Trial features](outputs/misses.csv) · [Direction breakdown](outputs/miss_directions.csv) · [Clock sensitivity](outputs/miss_phase.csv).

Six trials (40, 58, 527, 761, 775, 811) crossed 0.622 but lacked two consecutive high scores. Four (108, 363, 466, 747) stayed below threshold through 200 ms. A one-frame rule gives 36 hits and 14 false alarms versus 30 and two. No bump trial produced a later confirmed alarm. Trial 363 did show a late isolated score above threshold on a denser scan.

We shifted the sampling grid through all 20 integer millisecond offsets keeping the 20 ms stride and fixed classifier. Trials 40, 58, 761, 775 and 811 were detected on 1, 6, 3, 10 and 9 offsets respectively. This local sensitivity check does not select an optimal clock or evaluate continuous false alarms.

The detector missed all six validation bumps at 135° and all 15 training bumps in out-of-fold scans. The training folds also calibrated the threshold, so this is a consistency check within one session. At 315° it detected 7/8 validation bumps despite similar median peak change in handle force (2.31 vs 2.39 N) and displacement (24.2 vs 24.9 mm). Direction, posture and mechanics may covary.

Median peak planar force change was 2.45 N for misses vs 3.20 N for hits. We subtract mean force over the preceding 50 ms and take the maximum norm through +150 ms. Excluding 135° reverses this difference (3.70 vs 3.20 N). Net displacement at 150 ms was 24.9 vs 36.3 mm overall. Mean unit rate change from −120…0 to +30…150 ms was smaller on misses (median 2.82 vs 4.68 Hz).

For a descriptive comparison fit ten PCs on standardized training counts from +30…150 ms relative to bump or voluntary movement onset. The margin is distance to the same-direction training reach centroid minus distance to the bump centroid. All ten misses remained closer to the bump centroid, though their median margin was smaller (2.79 vs 4.13). This analysis uses known timing and direction. It cannot serve as an online detector or establish the biological cause of a miss.

## Lesson 9 · Can a detector recover the 135° misses?

Run `work/env/bin/python experiments/check_gru.py` and `work/env/bin/python experiments/temporal.py` after verification. [All scores](outputs/temporal.csv) · [Trial and fold results](outputs/temporal_trials.csv)

| Detector | 135° / 6 | Other / 34 | Total / 40 | False alarms | Median hit delay |
|---|---:|---:|---:|---:|---:|
| Logistic | 0 | 30 | 30 | 2 | 89 ms |
| Directional | 3 | 25 | 28 | 5 | 107.5 ms |
| Accumulation | 0 | 31 | 31 | 3 | 107 ms |
| GRU ensemble | 1 | 32 | 33 | 8 | 82 ms |

Lesson 7 alarm rules and training folds are reused. Each method gets a threshold from out-of-fold training predictions under 1.5 false alarms per monitored minute. Actual validation rates differ over 262.62 seconds. The GRU exceeds that target at 1.83 per minute. Delay includes hits only. Each detector sees only past spikes and starts fresh at trial boundaries.

Directional takes the maximum of eight one-vs-rest logistic scores trained with bump angle labels. Accumulation averages three consecutive baseline scores. The NumPy GRU uses six overlapping causal frames (200 ms total), zero left padding, 12 hidden units and 200 AdamW updates with 64 positive and 192 negative examples per batch. Average sigmoid scores over seeds 11, 23 and 47 before calibration. These scores are not calibrated probabilities. The finite difference test checks the recurrent gradient. The architectures differ in available history, so comparisons measure whole systems.

Directional recovered trials 40, 466 and 761. It caught 6/15 training examples out of fold at 135°, versus 4/15 for the GRU ensemble. Training folds informed threshold selection. Individual GRUs caught 0, 2 and 0 validation bumps at 135°. Retain all runs. The direction was selected after inspecting these same validation trials. This exploratory analysis cannot establish generalization beyond this recording.

## Lesson 10 · Does detection generalize across recording time?

Run `work/env/bin/python experiments/blocked.py` after verification. [Per-block results](outputs/blocked.csv).

Pool the 364 labeled trials in time order into four blocks of 91. For each outer test block, rotate the other three as inner calibration folds, training on two and scoring the third. Apply the Lesson 7 budget to these inner predictions and refit on all three blocks. Each trial contributes once to outer evaluation. Training can include later blocks. This tests within-session temporal shifts, not future deployment. Earlier exploratory choices used this session, so the data are not independent confirmation.

The GRU detected 138/171 bumps with 1.52 false alarms/min, slightly above budget. Directional detected 10/21 at 135° vs 1/21 for logistic, but detected 112 overall vs 115 for logistic. Accumulation detected 121 at 1.23 false alarms/min. Keep the models as comparisons pending independent data.

## Lesson 11 · Predicting sensory activity from arm state

Run `MPLBACKEND=Agg MPLCONFIGDIR=work/mpl work/env/bin/python experiments/encoding.py`. [Scores by recording block](outputs/encoding.csv) · [Per-unit scores](outputs/encoding_units.csv)

![Encoding gains and average bump response](outputs/encoding.png)

Each of 65 Poisson regressions predicts expected spikes in a 40 ms bin from two preceding 40 ms averages. Hand includes XY position and velocity, force includes Fx and Fy, joints include seven angles and velocities, muscles include 39 lengths and velocities. Joint and muscle variables derive from movement tracking. The archive's filtering may involve future samples. This is offline prediction, with no claim of real-time causality.

Use the same four outer blocks as Lesson 10. Standardize on training trials. Minimize negative log likelihood per training spike plus 0.05 times squared weight norm per unit. Fit intercepts analytically. The constant reference is each unit's training mean. Clock uses movement-aligned bin means shrunk toward that constant with ten pseudo-trials. Physical models receive no timestamps. Scores sum held-out log likelihood gains and divide by observed spikes and log(2). Higher is better. These are predictive gains, not transmission budgets.

All inputs beat hand alone in each block when combined. On bump trials the combined model misses the sharp early population peak. Hand plus muscles produced a maximum expected count of 84.3 in 40 ms versus a maximum observed count of eight across the dataset. Preserve the failure for diagnosis. Do not use these models for arbitrary simulated pushes. Predictions in work/encoder.npz are held-out expected counts, not recorded spikes. Independent Poisson fits do not model shared noise.

## Lesson 12 · Can the encoder capture a rapid disturbance?

Run `work/env/bin/python experiments/dynamic.py` after Lesson 11. [Scores and maxima](outputs/dynamic.csv)

![Average firing around movement](outputs/dynamic.png)

The extreme 84.31 expected count was unit 7801 on trial 304, in the hand plus muscles variant. Its observed count was zero. An exponential link can amplify extrapolation. To limit sensitivity to correlated features, use 24 training PCs of the joint and muscle histories, keep hand and force inputs, saturate standardized inputs with tanh(z/2), and increase the penalty from 0.1 to 0.35. The regularized control bundles these choices. No output counts are clipped.

The dynamic variant adds magnitudes of hand, joint and muscle velocities and planar force in each of the two preceding bins, plus magnitudes of their changes. This finite-history model has no bump flag. Its mean response on bump trials peaked at +60 ms relative to movement onset (10.28 Hz vs observed 10.98 Hz). That is a bin center, not a measured neural delay. The peak time of an average does not establish recovery on individual trials. Choices were informed by earlier failures on this session.

## Lesson 13 · What survives a neural round trip?

Run `work/env/bin/python experiments/roundtrip.py` after Lesson 12. [Vector RMSE by condition](outputs/roundtrip.csv)

![Trial 800 measured and reconstructed traces](outputs/roundtrip.png)

For each block train one ridge decoder on real spikes from the other three blocks. Inputs are three consecutive 40 ms counts per unit standardized using training data. Predict planar hand position, velocity and interaction force at the last millisecond of each window (+39 to +239 ms in 40 ms steps). Reuse identical weights for recorded counts, expected counts and independent Poisson draws. Both models exclude the test block and share training trials. No generated counts train the decoder.

Mean uses training target means. Shuffled permutes dynamic expected trajectories within block and condition. Average squared errors across 50 shuffles or Poisson draws before taking square roots. Local work/roundtrip.npz contains mean trajectories for stochastic sources. Smooth expected counts remove variability and use physical state as input, so lower reconstruction error cannot establish biological superiority. Different time windows and splits preclude direct comparison with Stage 01.

Dynamic sampled position RMSE was 24.90 mm vs 22.46 with real spikes and 36.20 for the mean. Dynamic sampled force error was 1.30 N vs 1.10 for real spikes. Trial 800 illustrates suppressed early force and velocity. The first point already follows the bump. This offline test cannot demonstrate closed-loop control or perception.

## Lesson 14 · Does sampling explain the reconstruction gap?

Run `work/env/bin/python experiments/noise_audit.py` after Lesson 13. [Error decomposition](outputs/noise_audit.csv)

For the frozen linear readout, independent Poisson sampling adds exactly the sum of expected counts times squared decoder weights to each output's expected squared error. Averaging this quantity avoids Monte Carlo noise. Dynamic minus original position RMSE was +0.54 mm (paired 95% interval +0.25 to +0.77 mm). Mean prediction MSE rose by 26.32 mm² while sampling MSE rose by only 0.39 mm². Intervals resample 364 whole trials 5,000 times conditional on trained models and independence across trials. They omit retraining and session drift.

For the dynamic model the sum of squared residuals divided by summed expected counts was 0.89 across individual units and 1.71 after summing units within each frame. Both ratios have expectation one for correctly specified independent Poisson counts. Residuals include systematic errors and unmodeled inputs. These ratios alone cannot identify neural coupling.

## Lesson 15 · Which neurons fluctuate together?

Run `work/env/bin/python experiments/population_noise.py` after Lesson 13. [Block metrics](outputs/population_noise.csv)

![Residual and decoding comparisons](outputs/population_noise.png)

Hold the dynamic encoder's expected rates fixed. In each training block combination, compute randomized Poisson CDF ranks per unit from its fitted counts. Sample the same training frame across units, jitter inside each rank interval and invert the held-out Poisson CDF. This empirical copula preserves each marginal distribution in expectation while transferring dependence. The sequence variant samples an entire training trial with a uniform circular shift. Wrapping creates an artificial transition and shifts remove event alignment. No test spikes enter generator fitting. The local population_samples.npz contains one simulated sequence draw per trial at 40 ms resolution.

Each source uses 50 draws and the same real-spike decoder. Pair covariance RMSE compares mean simulated residual covariances to measured residual covariances over 2,080 distinct pairs and four blocks. It fell from 0.01887 to 0.01425 count². Lag one is the pooled, zero-intercept slope of each unit's residual on its previous bin within trials. The sequence model recovers 0.038 vs recorded 0.088. Neither variant fixes the individual dispersion mismatch or improves downstream RMSE. The training residuals can reflect encoder misspecification, and shared input can produce correlations without direct connections.

## Lesson 16 · Which units changed the reconstruction?

Run `work/env/bin/python experiments/unit_audit.py` after Lesson 13. [Position](outputs/units_position.csv) · [Velocity](outputs/units_velocity.csv) · [Force](outputs/units_force.csv) · [Time and direction](outputs/unit_windows.csv)

Each unit table includes held-out firing scores in bits/spike and two different decoder measurements. Ablation replaces one recorded unit across three lags with training means. Positive MSE change means this fixed decoder depended on that unit. For expected counts, multiply each unit's change in decoded vector by the sum of the original and dynamic error vectors using a dot product. These signed contributions sum exactly to the change in squared error, checked on every frame. This splits interactions symmetrically and does not identify biological causes. Sampling variance is excluded.

Units 1001, 3801 and 5101 contributed positively to the position and velocity loss in every block. Unit 5101 improved from 0.229 to 0.323 bits/spike. The largest average reach position loss appeared at +239 ms. The regularized control increased pooled position MSE by 31.10 mm² and adding transient features recovered 4.78 mm². These exploratory rankings reuse the same recording.

## Lesson 17 · How much shrinkage is too much?

Run `work/env/bin/python experiments/unit_controls.py` after Lesson 16. [Model comparisons](outputs/unit_controls.csv) · [Firing profiles](outputs/unit_tuning.csv)

![Three units across time and reach direction](outputs/unit_tuning.png)

PCs replaces the original arm channels with 24 training components. Increasing the penalty from 0.10 to 0.35 then worsened position MSE in all four blocks. Saturating inputs and adding transient features recovered some of the loss. The light dynamic variant retains both changes and restores 0.10. Its position RMSE using expected counts was 17.13 mm vs 18.24 for dynamic and 17.51 for original. Sampled columns are exact expected losses under independent Poisson counts, expressed as RMSE. The maximum expected count rose from 6.07 to 7.05. No guarantee extends beyond this session.

For late reaches, the range across eight target-direction means increased from 21.81 to 24.56 Hz for unit 5101 (observed 29.11). Unit 3801 overshot the recorded range. Unit 1001's recorded peak in the bin centered 20 ms before movement is poorly captured throughout. Peaks refer to trial averages, not individual response latencies. These three units and the light penalty were selected after examining this session. Confirm on new recordings before treating the variant as superior.

## Lesson 18 · When does unit 1001 respond?

Run `work/env/bin/python experiments/premove.py` after verification. [20 ms bins](outputs/premove.csv)

![Movement and cue alignment, unit 1001](outputs/premove.png)

On 193 voluntary reaches, the last 20 ms before the dataset marker averaged 30.31 Hz, with a median within-bin mean hand speed of 37.15 mm/s. The recorded marker occurred near 50 mm/s. Treat it as a movement threshold. The go cue and target appearance are only 1–2 ms apart. Splitting trials at median cue-to-marker delay gives peaks at +250 and +310 ms from the cue, both at −10 ms from the marker. These are noisy group averages.

As a sensitivity check, locate the start of the uninterrupted run above 10 mm/s ending at the marker, searching back 200 ms. It occurs a median 43 ms earlier. The preceding 40 ms still average 20.08 Hz vs 8.84 Hz from −200 to −40 ms before the cue. This definition allows earlier motion and uses processed velocity. It cannot establish when muscle activation began or isolate an internal prediction.

## Lesson 19 · Is the early rise shared across units?

Run `work/env/bin/python experiments/early_population.py`. [All 390 comparisons](outputs/early_units.csv) · [Target readout](outputs/early_direction.csv)

Compare each 60 ms window with −120 to −60 ms before the cue. Cue uses +60 to +120 ms from go. Early, rising, marker and after end at −100, −40, 0 and +100 ms from the movement marker. Speed10 ends at the earlier crossing defined in Lesson 18. For each contrast divide the sum of paired differences by their Euclidean norm. Use 9,999 random whole-trial sign flips shared across contrasts and the maximum absolute statistic across all 65 units and six windows. Adjusted p values assume exchangeable signs under the null. This exploratory screen cannot correct prior selection of unit 1001, windows or thresholds.

At adjusted p ≤ .05 the speed10 window showed increases for 1001, 2201, 7001, 9501 and 9601 and a decrease for 3602. Unit 1001 rose 7.86 Hz (adjusted p=.0002). All five increases had consistent signs in all four blocks. At the marker 12 rose and three fell. At the cue window none passed the threshold.

Predict target direction as a unit vector with fixed ridge penalty 0.1 and four held-out chronological blocks of voluntary trials. Use spike counts expressed as rates, three successive 20 ms mean velocity vectors, or both. Scores are squared error reductions against the zero vector. Speed10 scores were .097, .405 and .260 respectively. This fixed model shows no incremental gain from spikes over velocity. The unequal feature counts and shared penalty can penalize the larger model. Alignment uses later behavior and the velocity series is processed. This cannot demonstrate prospective prediction or rule out preparatory activity.

## Lesson 20 · Can a recurrent encoder supply its own neural history?

Run `work/env/bin/python experiments/recurrent.py` after Lesson 17. [Four-block prediction scores](outputs/recurrent.csv)

At 40 ms resolution project centered counts onto ten training covariance PCs. The recurrent state averages the previous state and the latest projection equally. A bounded transformation of this state enters a Poisson regression with the same penalty as the light physical model. All trials start at zero latent state. Each outer block excludes test trials from fitting, including PCA.

History uses past recorded counts alone. Hybrid adds past recorded counts to physical inputs. Recursive uses the same hybrid weights with predicted means fed back from frame one. Physical uses only measured arm variables. Unforced is a control feeding back the history model's means with neither spikes nor physical input. With identical initialization this deterministic control must generate the same trajectory for every trial within a fold. It has no cue specifying a disturbance. Scores evaluate conditional means against observed counts. Recursive mean feedback is an approximation for nonlinear dynamics. Physical inputs still use the archive's processed measurements.

## Lesson 21 · What happens when feedback runs on generated counts?

Run `work/env/bin/python experiments/free_run.py` after Lesson 20. [Replay comparison](outputs/free_run.csv) · [Unforced stress test](outputs/drift.csv)

![Neural response and reconstruction](outputs/free_run.png)

For 50 draws per held-out trial, sample Poisson counts and use them to update the ten-dimensional state. No recorded spikes enter generation. Recursive still receives physical history, while unforced uses the history-only model. Recorded and generated counts are decoded with identical training-only weights. Residual slopes use the physical-only mean as reference. The local free_run.npz contains one recursive draw per trial and pre-update states. PCA bases differ between blocks.

A separate 128-run per fold stress test extends unforced generation to 250 bins (10 seconds), far beyond the 320 ms training windows. Full feedback drifted, reaching 67.23 expected spikes per bin. After seeing this failure we halved the latent input before tanh without refitting. This reduced the maximum to 2.65 in unforced stress tests. In physically driven 320 ms replay, maxima changed from 9.46 to 7.04. Damping also weakened temporal persistence. No guarantee of long-run biological realism follows from bounded rates.

## Lesson 22 · Can a generator learn to recover from its own activity?

Run `work/env/bin/python experiments/stability.py` after Lesson 21 with the saved state files. [Per-fold stress tests](outputs/stability.csv)

Isolate the history-only generator. Keep the original block-specific training PCA basis for all variants. Generated history refits the readout once using training states updated with a frozen model draw instead of recorded counts on 50% of transitions. State bound projects the recurrent state onto a ball with radius equal to the training 99th percentile norm. Long history extends training from 320 to 920 ms by adding earlier movement preparation and hold. It changes the mix of task phases. The script checks trial and observation boundaries and reproduces the original last eight bins exactly.

Each fold starts 128 simulations from zero with no physical or neural inputs for 250 steps. Start and end rates average the first 320 ms and last second. Flag a trajectory if any unit's expected count exceeds eight in 40 ms. Eight is an empirical screen based on the recorded short windows, not a physiological limit. Reaching a bound on state norm does not bound expected counts at eight.

## Lesson 23 · Stability versus temporal structure

Run `MPLBACKEND=Agg work/env/bin/python experiments/realism.py` after Lesson 22. [Short-window metrics](outputs/realism.csv) · [Seed-level stress tests](outputs/stress_seeds.csv)

![Temporal persistence and extreme rates](outputs/realism.png)

Five additional seeds per fold each generate 91 independent ten-second trajectories. Compare the first eight bins to 91 held-out trials per fold. Center each unit by its across-trial mean at each time, then pool lagged count products and normalize by the two vector norms. This differs from the physical-model residual slope in Lesson 21. Trial-varying movement and direction contribute to recorded correlations. No matched ten-second recording is assumed. Last-window columns describe simulations only.

The 99th percentile state bound preserved adjacent-bin correlation but flagged 76/1820 runs. Generated-history training flagged none but reduced correlation from 0.112 to 0.076. After seeing this trade-off we tested the 90th percentile of training state norms on the same seeds. It flagged none and retained 0.106 correlation, versus 0.199 measured. Mean rates moved from 8.38 to 8.61 Hz. This exploratory result does not establish universal stability. The generated-history intervention uses one fitted training realization per block. Seed repeats vary simulation noise only.

## Lesson 24 · Does the bound suppress recorded disturbances?

Run `work/env/bin/python experiments/driven.py` after Lessons 13 and 20. [Results by condition and direction](outputs/driven.csv)

Use the same four held-out blocks and frozen hybrid weights. Feed measured physical features plus generated neural history for 320 ms, starting at zero. Compare 50 draws per trial with and without the training 90th percentile latent norm constraint. The clipping fraction counts the seven state updates that affect subsequent predictions. High force denotes the top quartile of peak planar interaction magnitude among bumps at the six decoder timestamps. Times refer to movement onset.

The constraint preserved the high-force mean peak (11.00 vs 10.99 Hz, measured 11.28). Overall position RMSE shifted from 25.14 to 25.17 mm. The largest expected count was 8.58 vs 10.68. At 135° both models peaked at +60 ms vs measured +20 ms. These are short offline replays with processed inputs. Neither long-term driven stability nor response to arbitrary forces follows.

## Simulation 01 · Arm mechanics

Open [simulation/index.html](simulation/index.html) locally in a browser. It runs offline. Try 3 N at 0° and 90° from the same posture. Compare peak displacement, then drag the hand and release. Export a rolling 100 Hz trace. Each row records state immediately before the listed force is applied. Pausing freezes simulation time. Background frame delays above 50 ms slow simulation relative to wall time.

This research prototype models two uniform rods (0.30 and 0.28 m, 1.5 and 1 kg) in a horizontal plane, with shoulder angle measured counterclockwise from +X and relative elbow flexion. Rest angles are 30° and 90°. The coupled rigid-body equations include velocity-dependent forces and hand force mapped through the transposed Jacobian. A passive spring and damper at each joint restore posture. Fixed 1 ms fourth-order Runge–Kutta steps hold force constant within each step. Mouse drag uses a 100 N/m spring capped at 10 N. There are no anatomical stops, muscle actuators or neural corrections. Parameters are illustrative and uncalibrated.

Run `node simulation/check.js` to check equilibrium, work direction, free energy conservation, rod length and recovery for eight pulse directions. The simulated hand coordinates are shoulder-relative and applied force differs from measured handle interaction. The seven joint channels and 39 muscle channels required by the full encoder are unavailable. No neural response is synthesized here.

## Lesson 25 · Reduced twin validation

Run `work/env/bin/python experiments/twin.py` after verifying the NWB file. [Validation by recording block](outputs/twin.csv). The generated simulation/model.js contains local reference windows and stays out of Git.

Each fold fits a Poisson encoder on two preceding 40 ms means of planar position and velocity, speed magnitudes and velocity change. Input saturation and scaling use training data. No force, muscle, joint or task label is supplied. A ridge readout trained solely on real counts estimates position from three bins. Sampled RMSE includes exact independent Poisson variance. Smooth expectations remove count noise. These are reconstruction tests on processed recordings, not sensory restoration.

The distance screen compares eight standardized position and velocity values to the nearest training window. Its cutoff is the 99th percentile of training distances excluding the query trial. Across 2,912 held-out frames 1.34% exceeded it. After evaluation the local demonstration refits on all trials. Its reference origin is mean hand position from −120 to −80 ms.

## Simulation 02 · End-to-end sensory twin

Run Lesson 25 locally, then open [simulation/twin.html](simulation/twin.html) in a browser. Try the default 135° pulse at 3 N, hide and reveal the teal arm, then switch to sampled spikes and replay. The violet hand is reconstructed from the 65 generated channels. Its elbow is an illustrative inverse-kinematics solution. The decoder receives no simulated position directly. Physical motion drives the encoder and passive mechanics drive recovery. The recurrent full-arm model remains a separate experiment.

Map the simulator's rest position to the recording's mean pre-movement hand position. Preserve XY directions and SI scales. Every 40 ms, two consecutive averages predict the next count bin. Deliver it at bin end. Three supported bins are required for decoding. Mean mode passes expected counts. Sampled mode draws independent Poisson counts with a repeatable seed. Exported rows hold the last estimate and its sample timestamp. Distance ratios above one suspend inference and reset decoder history.

Run `node simulation/check_twin.js` from the repository root after exporting model.js. This checks numerical parity against Python, extreme input rejection, sampled counts and recovery. [Sweep results](outputs/arm_sweep.csv) cover eight directions × eight magnitudes with 200 ms warmup and 600 ms observation. 192 of 960 response windows failed the distance screen. After warmup and recovery gaps 688 estimates were available. This nearest-window check assesses local motion similarity only. It cannot verify physiological realism, whole trajectories or prolonged rest.

## Lesson 26 · Recurrent hand-only simulation

Regenerate model.js with Lesson 25 and run `node simulation/check_twin.js`. [Recurrent validation](outputs/twin_recurrent.csv). The same reduced features are augmented with ten training PCs of recent counts, using the 90th percentile training state bound. Train with observed history, then feed predicted means back from a zero initial state. Position error increased in all four blocks. The browser checks parity with a Python sequence and clears the latent state after unsupported inputs.

## Simulation 03 · Closed-loop recovery

Open the same twin after regenerating model.js. Switch passive return to decoded or true hand feedback. Replay a pulse with expected counts and sampled counts. Changing modes resets the simulation. CSV exports separate external and corrective forces.

Run `node simulation/benchmark.js` from the root. [All 600 runs](outputs/control.csv) include 400 ms of warmup, 100 ms pulses at 1, 3 and 5 N across eight directions and a zero-force control per configuration and seed. Sampled runs use seeds 42–51. Every 40 ms the controller opposes hand displacement with 0.03 N/mm capped at 1.5 N starting on the following millisecond. A missing estimate disables decoded correction. Joint springs and damping remain active throughout.

Mean per-run RMS distance from rest in mm, excluding warmup and pulse. Recovery covers 900 ms after release. Rest uses the equivalent window without a pulse.

| Feedback | Recovery | Final 200 ms | Rest |
|---|---:|---:|---:|
| Passive | 5.37 | 0.04 | 0 |
| True position | 4.44 | 0.03 | 0 |
| Direct expected | 4.90 | 0.27 | 0.26 |
| Recurrent expected | 5.06 | 0.82 | 0.73 |
| Direct sampled | 5.81 | 2.53 | 2.73 |
| Recurrent sampled | 6.13 | 3.14 | 3.05 |

Even expected counts trade faster early return for larger residual offsets. With independent Poisson sampling the controller moves a resting arm and worsens average recovery. This tests one fixed gain and simulated observation process. Seeds repeat the same scenarios. The simulation uses the all-trial fit and cannot establish biological control or perception.

## Simulation 04 · Does smoothing cost responsiveness?

After exporting the twin model, run from the repository root.

```sh
work/env/bin/python experiments/estimation.py
node simulation/recorded.js
node simulation/recovery.js
```

Open simulation/twin.html, choose sampled spikes and decoded feedback, then repeat a pulse across estimators. Reset clears filter history. CSV includes raw and filtered displacement and nominal radius. The violet halo shows a model scale only. Its coverage on simulations is unknown.

[Recorded results](outputs/estimation.csv) use 364 trials in four contiguous held-out blocks. Each trial starts fresh with six causal position estimates ending 39 to 239 ms after movement onset. The isotropic position random walk uses mean squared 40 ms position increments per coordinate for Q and inner block cross-fitted decoder MSE for R, both from training trials only. Raw and initial estimates use variance R. Adaptive filtering multiplies Q by squared innovation divided by twice the fixed predicted observation variance, clipped to 0.25–8. Missing observations reset both filters. No parameter search. Simulation scales use all trials.

| Estimator | Bump RMSE mm | Reach RMSE mm | Overall mm | Nominal 90% disk coverage |
|---|---:|---:|---:|---:|
| Raw | 19.95 | 24.47 | 22.46 | 90.2% |
| Fixed | 18.83 | 26.87 | 23.44 | 69.5% |
| Adaptive | 19.04 | 27.41 | 23.85 | 65.2% |

The Gaussian disk assumes independent isotropic errors. Adjacent estimates reuse two spike bins. The motion prior omits velocity. Both filters are overconfident. Raw coverage also varies by movement type.

[Recovery runs](outputs/recovery.csv) repeat Simulation 03 timing and gains with the direct sampled encoder, seeds 100–109 and eight angles offset 22.5°. Passive mechanics run once per condition. For each pulse subtract the same-seed no-bump command and project onto the direction opposing the pulse. Record first crossing of 0.1 N through 200 ms, leaving misses blank. This offline comparison measures early controller response, not neural detection latency. Spike streams can diverge after the bump and unavailable estimates turn correction off.

| Estimator | Recovery mm | Last 200 ms mm | Rest mm | Crossings / 240 | Mean ms among hits | Mean opposing N at 160 ms |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 5.77 | 2.48 | 2.46 | 204 | 118 | 0.394 |
| Fixed | 5.84 | 1.95 | 1.81 | 181 | 138 | 0.200 |
| Adaptive | 5.81 | 1.96 | 1.86 | 173 | 144 | 0.198 |

Passive recovery averaged 5.46 mm. Filtering reduced late motion but failed to improve full-window recovery. These are descriptive comparisons of simulated trajectories at one gain. Repeated seeds do not supply independent biological observations.

## Simulation 05 · Velocity and timing

After generating model.js, run from the repository root.

```sh
work/env/bin/python experiments/estimation.py
work/env/bin/python experiments/motion.py
node simulation/calibrate.js
node simulation/recovery.js --motion
```

[Recorded evaluation](outputs/motion.csv) uses the same four outer blocks. Ridge reads out position and the last 40 ms displacement from three spike bins. The first position initializes each trial. Subsequent estimates equally weight current position and previous filtered position advanced by decoded displacement. Smooth removes displacement at identical weights. Lead adds one further displacement to the output only. No neural transmission delay is inferred. Delayed and compensated pair the prior frame's estimate with the next frame's truth, leaving five matched frames per trial.

Position plus velocity improved RMSE in all blocks (20.97 mm pooled versus raw 22.46 and smooth 22.71). Lead alone reached 22.77. With imposed delay, extrapolation improved reaches from 28.30 to 25.97 mm but worsened bumps from 21.35 to 22.50 mm.

Inner held-out training predictions set the pooled 90th percentile of radial error, or error divided by nominal radius for Kalman filters. Noise scales use outer training data. Coverage is per frame. Correlated frames, repeated use of recording blocks and movement-specific differences limit generalization. Position plus velocity covered 95.1% of bump and 87.0% of reach frames. Browser reference radii and Kalman multipliers use pooled out-of-fold errors. They do not establish simulation coverage or change controller gains.

[Simulation results](outputs/motion_recovery.csv) reuse Simulation 04 metrics with seeds 200–209 and angles starting at 11.25° in 45° steps. Delayed modes queue the estimate for one update, including missing values. The browser offers lead without artificial queueing.

| Mode | Recovery mm | Rest mm | Responses by 200 ms / 240 | Mean ms among hits |
|---|---:|---:|---:|---:|
| Raw | 5.67 | 2.08 | 206 | 124 |
| Position + velocity | 6.00 | 2.89 | 170 | 124 |
| Lead | 6.12 | 3.08 | 194 | 116 |
| Delayed | 5.97 | 2.37 | 168 | 154 |
| Compensated | 6.24 | 3.66 | 179 | 147 |

Passive recovery averaged 5.36 mm. The recorded accuracy gain did not yield better control. Faster responses among hits can coexist with more misses.
