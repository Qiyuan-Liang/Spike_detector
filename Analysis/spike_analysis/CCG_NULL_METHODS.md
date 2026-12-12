# CCG surrogate controls

Configured in `Analysis/settings.yaml` under `ccg_null`. These controls apply to
whole-recording ranked SS/CS CCGs, individual and pooled pre/post puff and locomotion
CCGs, and experimental total/residual Vm CCGs. ACGs are unchanged. Disabling the
master switch skips surrogate generation. Existing scalar STTC/Pearson p/q tests
remain controlled separately by `significance`; CCG envelopes do not replace them.

## Defaults and interpretation

- SS: fixed-interval jitter, full width 20 ms. Compare 5, 10, 20 and 50 ms to check
  whether the conclusion depends on the chosen coarse rate timescale.
- CS: fixed-interval jitter, full width 100 ms. Compare 50, 100 and 200 ms. This is
  a proposed analysis starting point, NOT an established universal CS standard.
- Both neurons are resampled independently, preserving each neuron's exact spike
  count in each predefined interval. Intervals start at recording/event-window
  boundaries. The final interval is shortened; spikes are not clipped to edges.
- Width means the whole interval, not a +/- displacement. It is separate from
  the CCG lag-bin width and STTC coincidence tolerance. A width larger than the
  analysis segment reduces the control to uniform spike placement in that segment.
- Default 200 surrogates produce descriptive 95% pointwise envelopes. Increase
  repetitions for a smoother envelope, but more repetitions do not fix a wrong
  null model. Leaving the envelope is not a multiple-lag corrected significance
  test. Top-pair selection is also not accounted for by this envelope.
- Observed and surrogate spike CCGs use identical binning, normalization and
  smoothing. No spike pairs span session/trial boundaries. Pooled pair plots show
  the mean null only: pairs share neurons, so independently generated pair nulls
  cannot provide a valid pooled confidence band.

The intended question is whether timing structure is finer than the jitter
interval, beyond the local spike counts preserved by that interval. Choose widths
in advance, larger than the coincidence scale of interest but short enough to
retain rate modulation you want to treat as background. Rapid common puff-driven
responses can themselves create apparent excess under a coarse jitter null. For
that question, compare the event-trial shuffle as well. Do not select a width
because it gives the smallest p value. Optical sampling and spike-detection
uncertainty limit meaningful millisecond claims.

## Alternative controls

`spike_method: circular_shift` shifts one complete spike train modulo each
segment duration, independently per segment, using uniform offsets. It preserves
the cyclic interval structure but breaks alignment of rate changes to events and
introduces a wrap seam. It is a different, descriptive control, not equivalent to
local jitter. Offsets here are not the 500-ms minimum used by Vm matrix inference.

`spike_method: trial_shuffle` randomly permutes target trials within the same
session and phase. It preserves event-aligned rate profiles and within-trial spike
patterns, assuming trials are exchangeable. Random permutations include fixed
points, rather than using only derangements. At least two equal-duration trials
are required in every contributing session. It is unavailable for whole-recording
CCGs, where sessions must not be substituted for trials; these plots explicitly
mark the missing null instead of silently changing methods. Incomplete event
windows are excluded for observed and surrogate curves alike.

Vm uses `vm_method: trial_shuffle` (or `none`), not spike jitter. Entire target Vm
trials are permuted within sessions, with equal session weighting. The same rule
applies to total traces and trial-mean-subtracted residual traces. Any contributing
single-trial session prevents a matched all-session null. VM null curves are
computed/exported for displayed top pairs; the legacy all-pair exact different-trial
predictor remains separately identified in the curves CSV. Null draws include
identity permutations and therefore differ from that exact off-diagonal predictor.
The matrix circular-shift null and its 500-ms minimum remain unchanged.

Interval jitter does not preserve precise refractory periods or burst/ISI patterns.
Pattern jitter is an alternative if preserving short spike-history structure is
essential; it is not implemented here. Independent spike jitter is not used as an
ACG control because it would directly alter the neuron's own interval structure.

## Literature

1. Amarasingham et al. (2012), *Conditional modeling and the jitter method of spike
   resampling*. Defines conditional interval jitter and explains the choice of
   coarse timescale and pattern-history extensions.
   https://pubmed.ncbi.nlm.nih.gov/22031767/
2. *Spike-Centered Jitter Can Mistake Temporal Structure*. Demonstrates why adding
   independent offsets around each observed spike does not provide the same
   valid conditional test as predefined interval jitter.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC5955204/
3. *Rate versus synchrony codes for cerebellar control of motor behavior* (2023
   preprint version linked below; subsequently published in Neuron). Includes
   Purkinje SS synchrony analysis with a 5-ms jitter-window control. This is an
   example of a specific biological timescale, not a universal recommendation.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC9949136/
4. *Mechanisms of synchronous activity in cerebellar Purkinje cells*. Uses 10-ms
   CS correlogram bins and shuffle correction for sensory responses. CCG bin width
   should not be confused with a jitter-window prescription.
   https://pmc.ncbi.nlm.nih.gov/articles/PMC2915514/
