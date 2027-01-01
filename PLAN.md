# SomatoSense | 2026-12-21

An interactive neural sensory twin of an arm. Real, held-out replay is the core. Hide the measured trajectory, reconstruct from spikes as they arrive, reveal ground truth and compare errors through an unexpected bump. Display measured uncertainty coverage alongside estimates. No fixed schedule.

## Scientific question

How much information about ongoing movement and hand–handle force is linearly accessible in recent Area 2 population activity? Does activity add evidence about a disturbance beyond what the motion and task timing already predict?

The released Han session has eight observed bump directions. The force channels measure interaction with a handle, including forces during voluntary movement. They cannot isolate an imposed external load. Movement onset on bump trials can correspond to passive displacement. Comparing event-aligned reach and bump windows cannot establish agency, subjective surprise or spontaneous bump detection.

## Stage 01 | Reconstruction

Use DANDI 000127, the official train and val rows, and all recorded units for a custom within-session analysis. Compare a fixed causal ridge readout to a constant, an average movement trajectory with privileged timing and a within-condition trial mismatch. Report separate bump and reach errors, a median-error bump and empirical interval coverage. No future spikes or behavior enter the readout. Alignment is retrospective.

## Later decisions

1. Test disturbance information with continuous windows, false alarms, latency, cue controls and matched kinematics. Check support before making claims about movement source. Reserve independent evaluation data before tuning.
2. Compare short and longer histories, then nonlinear and probabilistic models only where they answer questions about temporal integration, nonlinear information or uncertainty.
3. Build replay with hide/reveal and neuron removal. Test bandwidth at a fixed downstream task and actual bit budget. Arbitrary pushes require a separately labeled simulation. Neither compression nor simulation establishes perception or stimulation effects.

Keep scratch in work/ and figures and results in outputs/. Record decisions here. Independent of NeuroMirror.

Stage 01 complete. Validation R² position / velocity / interaction force = 0.653 / 0.672 / 0.366 overall and 0.590 / 0.427 / 0.305 on bumps. Bump force bands under-cover. Test incremental information over kinematics before attributing reconstruction to force-specific coding. Stage 02 remains unstarted.

## 2026-12-22 · Population Explorer

Complete labeled file SHA-256 verified and Stage 01 report reproduced. Added directional tuning before disturbance classification to check how much task direction predicts on its own. Separate fits cannot establish transfer across conditions. Next test transfer and compare against matched movement before interpreting peak differences.

## Stage 02b · Population geometry

Standalone PCA experiment complete. Compare shared vs condition-specific direction readouts next by training on reaches and testing on bumps, then reversing the split. Include matched motion controls before interpreting transfer. Keep research figures independent of product design.

## Stage 02c · Transfer

Single-condition readouts failed to generalize cleanly. Use the pooled direction readout as a reference for the replay. Next compare pooled and condition-aware estimates on identical recorded trials. Test whether past spikes support disturbance detection without privileged onset or condition labels before using a learned switch. Reserve independent evaluation for confirmatory claims.

## Stage 03a · Disturbance detection

Retain pooled direction decoding. Show the spike-only alarm independently in research replay. Before adapting estimates, compare with motion and timing controls and check false alarms across longer recordings. The peak rule was explored after inspecting validation results.

## Stage 03b · State estimation

Retain both the Kalman filter and matched-history ridge control for research replay. The filter has no clear overall position advantage over the stronger control. Next compare neural prediction errors against raw counts for disturbance alarms at matched false alarm rates. Test on continuous windows before showing a live warning or claiming adaptive uncertainty.

## Stage 03c · Alarm comparison

Keep the spike classifier for replay. The hybrid changed two latencies and no hit decisions. Retain normalized innovation as a diagnostic. Next examine the ten shared misses against matched motion and firing patterns before expanding model complexity.

## Stage 03D · Failure audit

Keep the two-frame detector frozen. The 135° deficit and sensitivity to sampling phase motivate a training-only comparison of direction-specific scores and temporal evidence accumulation. Compare against a single classifier at matched false-alarm budgets. Do not supply true direction at inference. Reserve fresh data for confirmation.

## Stage 03E · Directional and temporal detectors

Partial recovery at 135° costs performance elsewhere. Keep the logistic reference. Avoid further selection on the six validation examples. Next evaluate a locked protocol on independent recordings if available, or use nested blocked resampling for within-session robustness.

## First neural encoder

Combined state wins on average but smooths the early bump response. Audit extreme rates and compare timing and regularization in training folds before using predictions in simulation. Keep hand plus force as a compact baseline. Test replay recovery using separately fitted models and keep generated activity distinct from recorded spikes.

## Dynamic encoding and reconstruction

The dynamic encoder improved held-out firing scores and average bump peak timing. Its sampled population was slightly worse for downstream reconstruction than the original all-input encoder. Retain both. Before introducing arbitrary simulated pushes, compare residual correlations and per-unit count dispersion against recordings and test whether modeling shared variability improves decoding. Keep recorded, expected and sampled traces labeled separately.

## Population variability

Shared residual ranks improve pair covariance and population fluctuations. Keep independent and shared generators as distinct research controls. The decoder gap mostly arises from conditional means. Next audit prediction bias by unit, time and direction before adding complexity. For temporal realism compare non-wrapping, event-conditioned latent residuals and test individual count dispersion. No independent session has been evaluated.

## Unit-level audit

Excess shrinkage is a contributor to lost movement information. Keep the light dynamic model as a candidate. Investigate pre-movement activity with cue-aligned timing controls, baseline hand and muscle state, and past spikes. Separate what an arm-only simulator can predict from what requires real neural history. Unit 1001 is a discovery example, not an independent test.

## Movement timing audit

Unit 1001 is one of five rising units before the lower speed crossing. Treat the conventional onset as a speed marker. Test whether baseline state and past neural activity explain residual firing beyond subtle kinematics. Keep the history-assisted model separate from arm-only simulation and evaluate without retrospective alignment before claiming anticipation.

## Recurrent encoding

Prior recorded activity improves conditional prediction across blocks. Recursive replay can evolve without recorded spikes when driven by measured arm state. Keep physical-only as the reconstruction reference. Unforced history drift makes full feedback unsuitable for long simulation. Half gain is a diagnostic. Next test training with generated history and assess stability on longer measured sequences before connecting arbitrary virtual pushes.

## Stability comparison

The exploratory 90th percentile state bound retained most of the original autonomous model's short-lag persistence without flagged bursts. It still underrepresents population fluctuations and longer lags. Validate the bound in physically driven replay, checking whether genuine high-amplitude responses are suppressed, before adopting it for the interactive arm.

## Physical replay and arm prototype

Bounded driven replay preserves the overall bump peak but still exceeds the empirical count screen and peaks late at 135°. Keep the planar simulation independent. Next train a reduced hand-only encoder on recordings and validate coordinate conventions, workspaces, velocity and load ranges before connecting simulated motion. Use an explicit out-of-range indicator. Keep passive recovery distinct from neural feedback control.

## First end-to-end hand twin

Keep the standalone educational prototype in simulation/twin.html. The browser uses a validated reduced hand-only encoder and a real-spike decoder. Do not substitute missing joint or muscle channels. Compare supported trajectory segments with experimental paths and quantify onset lag before extending to recurrent simulation. Keep the eventual product frontend separate.

## Closed-loop experiment

Keep direct encoding and passive mechanics as defaults. Recurrence increased held-out hand error across all four blocks. Sampled feedback worsened simulated recovery even with bounded commands. Next compare raw decoding with causal filtering. Select settings on training trials only, measure onset delay and error on held-out recordings, and reserve fresh simulation directions and seeds for testing recovery and unwanted motion at rest. Trajectory-level correspondence to recordings remains open.

## State estimation

Keep raw decoding as the reference. Both position filters traded early correction for lower late jitter and underestimated uncertainty on held-out recordings. Next test a position–velocity model with explicit observation delay and correlated errors. Compare overlapping and disjoint spike windows at matched timestamps, check coverage separately for reaches and bumps, and require preserved early correction alongside lower recovery RMS on fresh simulations.

## Velocity and calibration

Use position plus velocity for recorded reconstruction comparisons. Keep raw and passive defaults in the simulation. A one-bin lead hurt bump reconstruction even under imposed delay. Before changing feedback gains, compare velocity readout from recorded spikes, expected counts and sampled counts on identical held-out paths. Quantify directional bias, onset timing and drift at rest to separate encoder mismatch from sampling and controller effects.
