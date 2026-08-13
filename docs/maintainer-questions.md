# Maintainer Questions — POIDH #323 (draft, not posted)

Target: Kenny @kennyistyping (or bounty comments at poidh.xyz/arbitrum/bounty/323)
Status: **DRAFT — hard gate: Sir approval before posting**

Rationale: the bounty text leaves three design-critical points undefined. Each one changes how the
model is trained/scored. Asking is allowed ("contact Kenny with any questions") and costs nothing.

1. **Below-threshold counting.** When an image's confidence score is below 65%, is it (a) classified
   as "real" and counted in the balanced-accuracy denominator, or (b) excluded from scoring
   (selective classification)? This determines whether the model should be calibrated to answer
   every image or only answer when confident.

2. **Benchmark composition.** Which generator families/eras are in the evaluation set (e.g. GANs,
   SD 1.x/2.x/XL, Midjourney, DALL-E, FLUX-era models), and are images stored/encoded at typical
   web JPEG qualities and resolutions? Public research shows detector accuracy varies from >90% on
   older generators to 18–30% on 2024+ commercial models, so this materially affects what a
   realistic bar is.

3. **Timeline.** Is the bounty time-boxed, and does the first-valid-submission priority consider
   claim submission order only?

Note for us: question 2 may be partially unanswerable (private benchmark) — any answer is useful;
even "we can't say" tells us to train for maximum generator diversity.
