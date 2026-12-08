# Focus model experiments (F5/F6), Dec 8 2026

What we tried to make the focus model agree better with human freeze-frame marks, and why
we kept the simple version. Numbers come from `python train_focus.py` plus one-off scripts.

## Data

- 93 marked frames from 9 runs (83 by Levi, 10 by Muktaka), all easy difficulty.
- About 1,900 asteroid rows (the nearest 20 per frame), 113 marked "matters".
- 80 frames have at least one mark (1.4 marks per frame on average); 13 have none.

## How we score

Every number below is **held out by run**. Runs are split into 5 groups; the model is
trained on 4 and scored on the 5th, for each group in turn, so a frame is never scored
by a model that saw its run. The rules have no training, so they are scored on all frames.

Headline score, **all marked in top k**: the share of frames where *every* asteroid the
person marked is among the rule's top k. That is the pruning question: if the pilot only
sees k asteroids, does it see everything the person said matters?

## Final model (kept)

Logistic regression on 12 inputs per asteroid:
- The 8 observation values: dx, dy, dvx, dvy, r, t*, d_min, gap.
- The ship's vx and vy.
- 1/(1+rank) by distance now (`closest_now`).
- 1/(1+rank) by predicted miss distance (`min_approach`).

Biggest weights: dy +3.5 (rocks above the ship), gap −2.4 (close now), d_min −1.4 (on a
collision course). Size, timing and ship speed barely matter.

| Rule / model             | k=1  | k=2  | k=3  | k=5  | k=10 |
|--------------------------|------|------|------|------|------|
| **focus model**          | 0.51 | 0.75 | 0.84 | **0.97** | 1.00 |
| min_approach             | 0.50 | 0.71 | 0.82 | 0.93 | 0.99 |
| closest_now              | 0.34 | 0.49 | 0.65 | 0.81 | 0.97 |
| random                   | ~0.05| ~0.05| ~0.10| ~0.18| ~0.43|

The learning curve is flat: training on 25% of the runs scores the same as on 100%. More
marks from the *same* person will not help; marks from other people might.

## Tried and dropped

All of these use logistic regression; we deliberately did not try larger models (only
113 marked rocks).

1. **"Inflated ship" rules.** The ship grows by a margin m. Rocks predicted to pass within
   m are threats, ranked by soonest closest approach t*; the rest come after, ranked by
   d_min. We tried m = 0.01, 0.03, 0.05, 0.07, 0.15 and 0.30 wu.
   - Small margins (≤ 0.07) scored the same as min_approach. They rarely hold two rocks at
     once, so they hardly ever reorder anything: margin 0.03 changed the top pick in 1 of
     80 frames.
   - Large margins scored worse at k=1 (0.15: 0.46; 0.30: 0.50 precision vs 0.76). They
     prefer a soon-arriving near miss over a later head-on rock, and people mark the
     head-on rock.
2. **Inflated-ship ranks as model inputs.** Each rock's rank in the margin order (one input
   per margin, sets 0.01/0.03/0.07 and 0.05/0.15/0.30). No change (0.78–0.79 top-1 precision,
   current 0.78); small weights.
3. **Inflated-ship impact as model inputs.** Per margin m: `hits_m` (1 if the rock comes
   within m in the next 2.5 s) and `t_hit_m` (seconds until it first does). Tried flags only,
   times only and both, at 0.01/0.03/0.07 and at 0.05/0.15/0.30 (the larger set covers 98
   of the 113 marked rocks).

   | Inputs (margins 0.05/0.15/0.30) | k=1  | k=2  | k=3  | k=5  | k=10 |
   |---------------------------------|------|------|------|------|------|
   | current 12                      | 0.51 | 0.75 | 0.84 | 0.97 | 1.00 |
   | + hit flags (15)                | 0.49 | 0.72 | 0.84 | 0.96 | 1.00 |
   | + time to hit (15)              | 0.50 | 0.74 | 0.85 | 0.94 | 1.00 |
   | + flags and times (18)          | 0.50 | 0.72 | 0.85 | 0.94 | 1.00 |

   With the small margins, the numbers were within 0.04 of the current model. The new
   inputs got small, sign-flipping weights: "would hit a ship m bigger" is the same as
   "d_min < m", which the model already sees.

## Takeaways for the paper

- People's focus is close to "the rock that will pass nearest", weighted towards rocks
  ahead (above) the ship. The learned model edges out the best hand-made rule
  (0.97 vs 0.93 at k=5), but with 80 scored frames that gap is within noise.
- Hand-made collision-check variants at many margins added nothing over the predicted
  miss distance d_min.
- Ranking rules differ most at k = 1–3, so that is where pruning should change how well
  the pilot flies (task F7).
