# Focus model experiments (F5/F6), Dec 8 2026

What we tried to make the focus model agree better with human freeze-frame marks, and why
we kept the simple version. Numbers come from `python train_focus.py` plus one-off scripts.

## Data

- 103 marked frames from 9 runs (93 by Levi, 10 by Muktaka), all easy difficulty. 10 frames
  are marked by both people (see "Human agreement" below).
- About 2,060 asteroid rows (the nearest 20 per frame), 128 marked "matters".
- 90 frames have at least one mark (1.4 marks per frame on average).

The tried-and-dropped experiments below were run on the first 93 frames (before the 10
shared frames were added); the main table is updated to all 103.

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
| **focus model**          | 0.51 | 0.77 | 0.87 | **0.97** | 1.00 |
| min_approach             | 0.48 | 0.69 | 0.81 | 0.92 | 0.99 |
| closest_now              | 0.33 | 0.48 | 0.62 | 0.81 | 0.97 |
| random                   | 0.07 | 0.08 | 0.12 | 0.18 | 0.38 |

(On the first 93 frames: focus .51/.75/.84/.97/1.00, min_approach .50/.71/.82/.93/.99.)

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

## Human agreement (D8, first pass)

Levi marked the same 10 frames Muktaka had marked (run 2 of `demos_muktaka.sqlite`,
ticks 47–320), without seeing Muktaka's marks.

| Frame (tick) | Levi | Muktaka |
|---|---|---|
| 47 | 24 | 24 |
| 210 | 49 | 52 |
| 218, 221, 229 | 49, 52 | 52 |
| 240, 246 | 52 | 52 |
| 268 | 58 | 58 |
| 314, 320 | 21, 46 | 66 |

- Same set of rocks in 4/10 frames; at least one rock in common in 7/10; mean overlap
  (Jaccard) 0.55.
- The usual difference is that Levi marks one extra rock (49 next to 52). Ticks 314/320
  are a real disagreement: no rock in common.

Focus model trained only on other runs (Levi's 83 frames), scored on these 10 frames:

| All of the person's marks in the top k | k=1 | k=2 | k=3 | k=5 |
|---|---|---|---|---|
| focus vs Levi | 4/10 | 9/10 | 10/10 | 10/10 |
| focus vs Muktaka | 7/10 | 9/10 | 9/10 | 10/10 |
| min_approach vs Levi | 3/10 | 5/10 | 7/10 | 9/10 |
| min_approach vs Muktaka | 8/10 | 10/10 | 10/10 | 10/10 |
| closest_now vs Levi | 3/10 | 4/10 | 4/10 | 8/10 |
| closest_now vs Muktaka | 4/10 | 5/10 | 5/10 | 8/10 |

Reading: two people agree exactly less than half the time, but a top-5 from the model
(trained on Levi only) contained everything *either* person marked in all 10 frames.
Muktaka's marks follow min_approach closely; Levi's less so. Caveat: 10 frames from one
run, mostly a few seconds apart, so this is closer to 4–5 independent situations than 10.
Next: ~20 more shared frames from a different run and a third person.

## Takeaways for the paper

- People's focus is close to "the rock that will pass nearest", weighted towards rocks
  ahead (above) the ship. The learned model edges out the best hand-made rule
  (0.97 vs 0.93 at k=5), but with 80 scored frames that gap is within noise.
- Hand-made collision-check variants at many margins added nothing over the predicted
  miss distance d_min.
- Ranking rules differ most at k = 1–3, so that is where pruning should change how well
  the pilot flies (task F7).

## Pruned pilots with 10 pilots each (F7, Dec 9)

`python run_f7.py --rules all focus min_approach closest_now random --ks 5 --train-seeds 10
--max-hits 1 --jobs 10 --out results/f7_clean_10p.csv`. Neural-net pilot, clean demos (easy wins
with ≤ 1 hit), 10 training seeds × 100 validation fields, focus model retrained on 103 frames.
Score = +1000 top, −1000 wall, −500 per hit. "±" = 95% interval over the 10 pilots.

| What the pilot sees | Score | Reach top | Hits/run | Walls / timeouts (of 1000) |
|---|---|---|---|---|
| all asteroids | **−772 ± 59** | 80% | **2.76** | 191 / 8 |
| focus top-5 | −1023 ± 114 | 80% | 3.50 | 76 / 120 |
| min_approach top-5 | −1112 ± 117 | 75% | 3.57 | 74 / 178 |
| closest_now top-5 | −1118 ± 128 | 71% | 3.51 | 73 / 218 |
| random top-5 | −1157 ± 170 | 86% | 3.99 | 17 / 126 |

- Seeing everything is clearly best (fewest hits). Every pruned pilot takes ~0.7-1.2 more
  hits per run.
- Focus is the best of the pruning rules on score, but not significantly: paired by training
  seed, focus − min_approach = +89 ± 138, focus − closest_now = +96 ± 165, focus − random =
  +134 ± 189; focus wins in 6 of 10 seeds against each.
- Random top-5 reaches the top most often and crashes into walls least, but takes the most
  hits: with random rocks visible, the pilot leans on the ship-state inputs (walls, velocity).

## Side experiment: what kind of function should the pilot be? (Dec 9)

Same setup, `run_f7.py --kind knn|logreg --compact` (one pilot each, no training randomness),
visible asteroids moved to the first slots (`compact_slots`) so "slot 1" always means the
first visible rock.

| What the pilot sees | Neural net (10 pilots) | Nearest neighbors, k = 10 | Logistic regression |
|---|---|---|---|
| all asteroids | 80% top, 2.76 hits | 36% top, 2.10 hits, 64 walls | 0% top (83 timeouts) |
| focus top-5 | 80%, 3.50 | 36%, 2.22, 59 walls | 0% |
| min_approach top-5 | 75%, 3.57 | 39%, 2.31, 53 walls | 0% |
| random top-5 | 86%, 3.99 | **76%**, 3.64, 7 walls | 0% |

- A linear model can't fly at all: it never reaches the top, just drifts until the time
  limit. Flying needs "and" rules (thrust if pointing up AND not drifting at a wall), which
  need a hidden layer.
- Nearest neighbors flies, badly (36%), and crashes into walls. Pruning to the focus top-5
  did NOT help it, against our guess. The telling result is random top-5 doing best (76%):
  when the visible rocks are random, rock numbers stop dominating the "most similar moment"
  distance and the ship-state numbers (walls, velocity) decide the match. So for nearest
  neighbors the problem is not too many rocks but rocks outweighing the ship's own state.
- The neural net is the right pilot; the other two are a sentence each in the paper.
- Code: `BCPilot(kind="knn"|"logreg", compact=True)`, `game/pilot.py` `NearestNeighbors`
  (plain-numpy, ~2 ms per tick; scikit-learn's was ~90 ms). Results:
  `results/f7_knn.csv`, `results/f7_logreg.csv`.

## Learning curve: does focus learn faster? (Dec 9)

The revised proposal claims focus helps the pilot "learn faster". Test: train on only 15, 30,
60 or all clean demo runs (random runs per training seed, the same runs for every rule),
k = 5, 10 pilots each, 100 validation fields. `run_f7.py --runs 15 30 60 0`,
`results/f7_curve.csv`. Score = +1000 top, −1000 wall, −500 per hit.

| Demo runs | all | focus | min_approach | closest_now | random |
|---|---|---|---|---|---|
| 15 | **−944** (38%, 1.42 hits) | −1062 (39%, 1.73) | −1132 (35%, 1.76) | −1200 (35%, 1.99) | −979 (67%, 2.71) |
| 30 | **−938** (48%, 1.80) | −1062 (52%, 2.26) | −1061 (53%, 2.35) | −1134 (54%, 2.67) | −1040 (75%, 3.13) |
| 60 | **−791** (64%, 2.17) | −1013 (74%, 3.08) | −1056 (71%, 3.07) | −1041 (73%, 3.25) | −1002 (89%, 3.70) |
| all | **−772** (80%, 2.76) | −1023 (80%, 3.50) | −1112 (75%, 3.57) | −1118 (71%, 3.51) | −1157 (86%, 3.99) |

(score, then success and hits per run)

- **No, by score.** Seeing every asteroid has the best score at every data size. Focus does
  not close the gap with less data.
- **Success and hits pull in opposite directions.** With 30-60 runs the pruned pilots reach
  the top more often than the sees-all pilot (focus 74% vs 64% at 60 runs), but take about one
  more hit per run. Hiding rocks makes the pilot more willing to just fly up. Random top-5 is
  the extreme: highest success at every size, most hits.
- **Training time does not change.** 0.5 s (15 runs) to 3.8 s (all) per pilot, the same for
  every rule: pruning hides rocks but the input vector keeps its size, so the net does the
  same work. Training time is not a useful measure here.
- The full-data row repeats the earlier 10-pilot sweep exactly (same seeds), as it should.
- Context for the paper: the blind fly-straight autopilot gets 100% success with 2.1 hits on
  easy (score about −50), better than every learned pilot on both counts. Easy fields are
  sparse enough that flying straight up works; the learned pilots copy human steering and
  pay for it in wall crashes. Report this honestly in the benchmark.

## Side analysis: hits scored by impact speed (Dec 9)

Does the autopilot only win because every hit costs the same? Rescore: damage per hit =
c × (relative impact speed)², c = 1000 / MAX_SPEED² (a hit at full ship speed = −1000);
+1000 top, −1000 wall. Easy validation fields, one saved pilot each, `python impact_score.py`.

| | Success | Hits/run | Impact speed | Old score | New score |
|---|---|---|---|---|---|
| Human (Muktaka, own fields) | 94% | 1.25 | 0.27 | +254 | **+286** |
| Autopilot | 100% | 1.82 | 0.36 | +90 | −409 |
| DAgger round 3 | 92% | 2.25 | 0.35 | −285 | −953 |
| Round 0 | 81% | 2.51 | 0.31 | −635 | −957 |
| Random actions | 0% | 0.42 | 0.37 | −1210 | −1348 |

The order does not change: human > autopilot > learned pilots > random. The pilots are not
hitting much more gently (rocks move too), and DAgger's faster flying makes its hits harder.
Humans hit less often and more gently. Also checked: the autopilot still wins on medium
(2.88 hits) and hard (3.77 hits, vs 5.78 for DAgger round 3 trained on easy); Levi's few
hard runs (2.4 hits in 9.4 s) beat it.

## FINAL: test-field results (run once, Dec 9-10)

`python final_test.py --final --jobs 6` → `results/final_test.csv` (one row per run).
100 held-out TEST fields, easy, 10 pilots per learned condition, settings frozen as on
validation (k = 5, clean demos, corrections counted 3×). Score = +1000 top, −1000 wall,
−500 per hit; ± = 95% interval over the 10 pilots (baselines: over fields).
Impact score = each hit costs 1000 × (impact speed / max ship speed)² (side analysis).

| Pilot | Success | Wall | Hits/run | Hit-free | Crossing time | Score | Impact score |
|---|---|---|---|---|---|---|---|
| Sees all asteroids | 80% | 18% | 2.74 | 4% | 25.9 s | −745 ± 70 | −696 |
| Focus, top 5 | 81% | 10% | 3.57 | 2% | 36.7 s | −1073 ± 115 | −463 |
| Min approach, top 5 | 75% | 8% | 3.73 | 2% | 38.9 s | −1196 ± 132 | −504 |
| Closest now, top 5 | 76% | 6% | 3.62 | 2% | 37.1 s | −1106 ± 150 | −590 |
| Random, top 5 | 85% | 2% | 4.11 | 2% | 40.7 s | −1220 ± 170 | −346 |
| **HG-DAgger (round 3)** | **94%** | 6% | **2.44** | 6% | 18.1 s | **−340 ± 40** | −703 |
| Autopilot (ignores rocks) | 100% | 0% | 2.11 | 5% | 10.0 s | −55 ± 121 | −745 |
| Random actions | 3% | 97% | 0.48 | 0% | 9.6 s | −1180 ± 78 | −1333 |

Paired by training seed (same seed = same random start), score difference ± 95%:

| Comparison | Difference | Pilots where the first is better |
|---|---|---|
| DAgger − sees all | **+406 ± 90** | 10 / 10 |
| Sees all − focus | **+328 ± 131** | 9 / 10 |
| Focus − min approach | +123 ± 100 | 8 / 10 |
| Focus − closest now | +33 ± 104 | 6 / 10 |
| Focus − random | +146 ± 140 | 7 / 10 |

Takeaways (all match the validation results):
- Human corrections are the clear win: DAgger beats the same pilot without corrections on
  every one of the 10 training seeds.
- Pruning to 5 asteroids costs about 330 points (about 0.8 more hits per run).
- Among pruning rules focus scores best. Its lead over min_approach just clears zero
  (+123 ± 100), but that is one of three focus comparisons, so call it suggestive, not proven.
- The autopilot still has the best plain score (−55), so on easy fields no learned pilot
  beats "ignore the rocks and fly up". Under the impact-speed score the slow, cautious
  pruned pilots come out ahead of it (random top 5 −346, focus −463 vs autopilot −745):
  a side observation only, since that score was chosen after seeing results.

### Added after the main test run: pruned DAgger pilots (Dec 10)

Question: the behavior-cloning pilot barely dodges, so which rocks it sees hardly matters.
Does the focus rule matter for a pilot that flies better? Settings were fixed before flying
and nothing was tuned on these numbers: the DAgger training data (clean demos + every
correction, corrections counted 3×), pruned to the top 5 by each rule, 10 pilots, the same
100 TEST fields. Caveat: the corrections were collected while the pilot saw every rock, so
this is "pruned pilots trained on the DAgger data", not a separate DAgger run per rule.

    python final_test.py --final --out results/final_test_dagger_pruned.csv \
        --conditions dagger_focus_5 dagger_min_approach_5 dagger_closest_now_5 dagger_random_5

| Pilot | Success | Wall | Hits/run | Hit-free | Crossing time | Score | Impact score |
|---|---|---|---|---|---|---|---|
| DAgger, sees all (from above) | 94% | 6% | 2.44 | 6% | 18.1 s | −340 ± 40 | −703 |
| **DAgger, focus top 5** | **98%** | 2% | 2.48 | 7% | 21.9 s | **−273 ± 49** | −361 |
| DAgger, min approach top 5 | 98% | 2% | 2.67 | 7% | 24.1 s | −371 ± 73 | −347 |
| DAgger, closest now top 5 | 96% | 3% | 2.72 | 5% | 22.8 s | −425 ± 68 | −662 |
| DAgger, random top 5 | 99% | 1% | 3.20 | 4% | 27.4 s | −620 ± 104 | −254 |

Paired by training seed, score difference ± 95% (same method as above):

| Comparison | Difference | Pilots where focus is better |
|---|---|---|
| Focus − sees all (both DAgger) | +66 ± 41 | 9 / 10 |
| Focus − min approach | +98 ± 68 | 8 / 10 |
| Focus − closest now | +152 ± 75 | 8 / 10 |
| Focus − random | +346 ± 96 | 10 / 10 |
| DAgger focus − behavior-cloning focus | +800 ± 104 | 10 / 10 |

Takeaways:
- With the better pilot, the rule ordering matches how well each rule agrees with human
  marks (focus > min approach > closest now > random), and focus beats every other rule.
  All four intervals clear zero, but they are four comparisons on a condition added after
  the main run, so report it as a follow-up result, not the pre-planned headline.
- Pruning to the focus model's top 5 no longer costs anything: it scores slightly better
  than seeing all 20 rocks (+66 ± 41) and loses fewer runs to walls (2% vs 6%).
- Contrast with behavior cloning, where pruning cost ~330 points and the rules were within
  noise: human-guided focus seems to pay off only once the pilot can act on what it sees.
- Still below the autopilot's plain score (−55).
