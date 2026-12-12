# Meta-analysis across representations: agreement, what each space notices, and fusion

Person 3 (Vedant). This study compares the project's three prongs on the same songs:

| Space | Owner | What it is | Dimensions |
| --- | --- | --- | --- |
| STFT+PCA | Person 3 | Linear-frequency spectrogram picture, compressed with PCA (95% variance) | 743 |
| Mel+PCA | Person 3 | Mel-scale spectrogram picture, compressed with PCA | 1,882 |
| CQT+PCA | Person 3 | Musical-pitch (constant-Q) spectrogram picture, compressed with PCA | 1,803 |
| CLAP | Person 1 | Pretrained audio-language neural network (`laion/larger_clap_general`) | 512 |
| Handcrafted | Person 2 | 115 named descriptors in six groups (rhythm, harmony, timbre, dynamics, texture, repetition) | 115 |

All results use the **7,987 FMA Small songs** that every space holds (one song has no spectrogram).
CLAP and Handcrafted caches come from Tejas's extraction, unchanged.

It answers three questions:

1. **Agreement.** For the same query song, do the five spaces recommend the same songs?
2. **What each space notices.** Which musical differences does each space react to?
3. **Fusion.** Does combining spaces beat the best single space, which spaces earn their place, and is it worth the cost?

## Glossary

Each line is short enough to use as the hover text behind a "?" icon in the UI.

| Term | Hover text | The math, in one line |
| --- | --- | --- |
| Similarity score | How alike two songs are in one space. Higher means more alike. | Cosine of the two vectors; for Handcrafted, minus Person 2's weighted group distance. |
| Precision@10 (P@10) | Of the 10 recommended songs, how many share the query's genre. | Same-genre songs in the top 10 ÷ 10. 4 matches gives 0.4. |
| Same artist excluded | Songs by the query's own artist are hidden, so a space cannot score by finding the same band. | Same-artist songs get a score of minus infinity before ranking. |
| Chance level | What P@10 a random recommender would get. | Share of eligible songs in the query's genre, about **0.123** here. |
| mAP | Like P@10, but rewards placing same-genre songs high anywhere in the full list. | Mean, over same-genre songs, of the precision at the rank where each appears. |
| Spearman correlation | Do two spaces put all songs in the same order? 1 = same order, 0 = unrelated. | Rank every song in each space, then take the ordinary correlation of the two rank lists. |
| Top-10 overlap (Jaccard@10) | Of the 10 songs each space recommends, how many are the same? 1 = identical, 0 = none shared. | Shared songs ÷ distinct songs in both lists. 5 shared gives 5 ÷ 15 = 0.33. |
| 95% interval | The range the true average very likely falls in. | Resample the queries 1,000 times with replacement; keep the middle 95% of the averages. |
| Real gain | A difference we trust is not luck. | The 95% interval of the paired difference stays above zero after Holm correction. |
| Holm correction | Testing many things at once makes a lucky "win" likely; Holm raises the bar to compensate. | Sort p-values; multiply the smallest by the number of tests, the next by one fewer, and so on. |
| Joined vectors | Put a song's vectors from several spaces side by side into one long vector, then search as usual. | For unit vectors this equals averaging the spaces' cosine scores. |
| Rank fusion | Each space votes using positions only, not raw scores. | A song gets 1 ÷ (60 + its rank) points from each space; points are added. |
| Shapley credit | How much a space improves results on average, across every team it could join. | Average gain in P@10 when the space is added, over all teams of the other spaces. |

## How the comparison was run

- **One scoring rule per space.** Each space ranks with its own score: plain cosine for the four vector spaces, and Person 2's weighted group distance with equal group weights for Handcrafted. The spectrogram apps add a CSLS hub correction; it is switched off here so that every space is ranked the same way.
- **Queries.** Questions 1 and 2 use **50 query songs**, chosen with a fixed seed and spread evenly across the 8 genres (6 or 7 each). Question 3 uses **every song** as a query.
- **Relevance.** A recommendation counts as correct when it shares the query's top-level genre. Genre is a coarse stand-in for "sounds similar"; see the limitations.

Reproduce with:

```bash
.venv/bin/python scripts/fma.py meta-analysis              # about 8.5 minutes on a 12-core laptop CPU
.venv/bin/python scripts/fma.py meta-analysis --skip-core  # redraw figures from saved results
```

Numbers are written to `cache/fma_small/meta_analysis/results.json`; figures to `docs/images/meta_*.png`.

## Question 1: Do the spaces agree?

For each of the 50 queries and each pair of spaces, two measures were computed:

- **Spearman** over the full ranking of all 7,986 other songs: do they agree on the overall order?
- **Top-10 overlap**: do they recommend the same 10 songs?

![Pairwise agreement](images/meta_q1_agreement.png)

| Pair | Spearman (95% interval) | Top-10 overlap (95% interval) |
| --- | --- | --- |
| STFT+PCA and Mel+PCA | 0.89 (0.84 to 0.93) | 0.26 (0.21 to 0.31) |
| Mel+PCA and CQT+PCA | 0.61 (0.52 to 0.69) | 0.11 (0.08 to 0.15) |
| STFT+PCA and CQT+PCA | 0.47 (0.37 to 0.57) | 0.05 (0.03 to 0.09) |
| CLAP and Handcrafted | 0.36 (0.31 to 0.42) | 0.04 (0.02 to 0.06) |
| Spectrogram and Handcrafted (3 pairs) | 0.28 to 0.36 | 0.01 |
| Spectrogram and CLAP (3 pairs) | 0.20 to 0.22 | 0.01 |

A random recommender would give Spearman 0 and a top-10 overlap of **0.0006**.

**Same prong versus different prongs.** Averaged per query:

| | Spearman | Top-10 overlap |
| --- | --- | --- |
| Within the spectrogram prong (3 pairs) | 0.66 (0.59 to 0.72) | 0.14 (0.11 to 0.17) |
| Across prongs (7 pairs) | 0.28 (0.23 to 0.32) | 0.013 (0.008 to 0.018) |
| Difference | **+0.38 (0.32 to 0.44)** | **+0.13 (0.10 to 0.16)** |

**What this means**

1. **The three prongs really are different views of the music.** Across prongs, two spaces' top-10 lists share on average a quarter of one song. Within the spectrogram prong they share about 2 or 3 songs.
2. **Agreeing on the broad order is not the same as recommending the same songs.** STFT+PCA and Mel+PCA rank all songs in nearly the same order (0.89), yet about 6 of their 10 recommendations still differ. The top of the list is where small differences in the picture matter most.
3. **CQT is the odd one out among the spectrograms.** Its musical-pitch axis gives a different picture from the two frequency-based transforms (0.47 with STFT), as expected from how it spaces frequencies.
4. **CLAP agrees most with Handcrafted** (0.36), and least with the spectrogram spaces (about 0.21).

## Question 2: What does each space notice?

For each query, each space's similarity to every other song was compared, using Spearman, with how close the two songs are in one musical aspect, measured by Person 2's descriptors. A positive number means the space calls songs similar when they are close in that aspect. Zero means the space ignores it.

The aspects are Person 2's six groups plus four single descriptors: tempo (BPM), onset rate (notes or hits per second), brightness (spectral centroid) and loudness range.

![What each space notices](images/meta_q2_notices.png)

**What this means**

1. **Nobody tracks tempo.** Every space scores between 0.00 and 0.04. Two songs at the same BPM are not called similar for that reason. Part of this may be noise in tempo estimates, which often land on half or double the true tempo.
2. **Timbre and texture drive every space** (about 0.28 to 0.38 for the four learned or picture-based spaces). The overall sound colour matters most.
3. **STFT+PCA is mainly a brightness detector** (0.45), and Mel+PCA close behind (0.38). CQT+PCA barely uses brightness (0.13), because its pitch axis spreads the high frequencies out differently.
4. **CLAP is the only learned space that notices rhythm** (rhythm group 0.22, onset rate 0.15, against 0.03 to 0.05 for the spectrograms). This may explain part of its lead in genre retrieval.
5. The **Handcrafted** row is high by construction, because the aspects are built from its own features. It is shown as a reference ceiling, not as a finding.

## Question 3: Does fusion help?

### 3a. Two ways to combine

**Joined vectors.** Each song's unit-length vectors from several spaces are placed side by side, and the long vectors are compared with cosine. For unit vectors a1...am and b1...bm:

cos([a1...am], [b1...bm]) = (a1·b1 + ... + am·bm) ÷ m

so joining is the same as **averaging the spaces' cosine scores**, each space with an equal say. Handcrafted joins as its standardised 115-value vector, scaled to unit length.

**Rank fusion** (reciprocal rank fusion). Each space ranks every song. A song's fused score is

score = 1 ÷ (60 + rank in space 1) + 1 ÷ (60 + rank in space 2) + ...

so a song ranked 1st and 5th gets 1/61 + 1/65. Only positions are used, so spaces whose scores live on different scales (cosine against distance) can be combined fairly.

Both methods were run for **every one of the 31 possible teams** of the five spaces, with every song as a query.

![Single spaces versus fusion](images/meta_q3_fusion.png)

| | P@10 (95% interval) | mAP |
| --- | --- | --- |
| **CLAP** (best single space) | **0.547 (0.540 to 0.555)** | **0.347** |
| Handcrafted | 0.337 (0.332 to 0.343) | 0.201 |
| STFT+PCA | 0.217 (0.212 to 0.222) | 0.179 |
| CQT+PCA | 0.215 (0.210 to 0.220) | 0.180 |
| Mel+PCA | 0.214 (0.209 to 0.219) | 0.179 |
| Joined vectors, all five | 0.446 (0.439 to 0.453) | 0.238 |
| Rank fusion, all five | 0.316 (0.310 to 0.321) | 0.237 |
| Chance | 0.123 | |

**Was there a real gain over CLAP?** The best team was picked fairly. Artists were split into two halves; the best team was chosen on one half and then tested on songs by the other half's artists, so the winner was not picked and graded on the same data. The best team was CLAP+Handcrafted for both methods.

| Comparison (with Holm correction over the four tests) | Difference in P@10 against CLAP | Real gain? |
| --- | --- | --- |
| Joined vectors, all five | -0.101 (-0.107 to -0.096) | No, significantly worse |
| Rank fusion, all five | -0.232 (-0.239 to -0.224) | No, significantly worse |
| Joined vectors, CLAP+Handcrafted (held-out artists) | -0.024 (-0.030 to -0.018) | No, significantly worse |
| Rank fusion, CLAP+Handcrafted (held-out artists) | -0.037 (-0.042 to -0.032) | No, significantly worse |

**No team of spaces beats CLAP alone.** CLAP finds 2.5 times as many same-genre songs as any spectrogram space. When every space gets an equal say, the weaker spaces outvote it. Rank fusion suffers more than joining, because a song CLAP ranks 1st gets barely more points than one it ranks 20th, while four other spaces push unrelated songs up.

### 3b. Which spaces earn their place? (Shapley credit)

For each space and each team of the other spaces, record how much adding the space changes P@10, and average with the standard Shapley weights:

credit(space) = Σ over teams T without the space of [ |T|! × (5 - |T| - 1)! ÷ 5! ] × ( P@10(T + space) - P@10(T) )

The empty team scores the chance level, 0.123. The five credits add up exactly to the full team's gain over chance, so they read as a fair split of the credit.

![Shapley credit](images/meta_q3_shapley.png)

| Space | Joined vectors | Rank fusion |
| --- | --- | --- |
| CLAP | +0.240 | +0.193 |
| Handcrafted | +0.072 | +0.087 |
| STFT+PCA | +0.004 | -0.032 |
| Mel+PCA | +0.004 | -0.043 |
| CQT+PCA | +0.003 | -0.011 |

**What this means.** CLAP earns most of the credit and Handcrafted most of the rest. The spectrogram spaces add almost nothing when vectors are joined, and **pull results down under rank fusion**: their top-ranked songs are mostly in other genres, and rank fusion gives those songs the same votes as CLAP's.

### 3c. Does disagreement predict when fusion helps?

A common idea is that two spaces should help each other most when they disagree, because each fixes the other's mistakes. For each of the 10 pairs:

- disagreement = 1 - average top-10 overlap
- gain = P@10 of the fused pair - P@10 of the better space alone

The Spearman correlation between the two was then computed across the 10 pairs.

![Disagreement versus gain](images/meta_q3_disagreement.png)

| | Spearman across the 10 pairs | p-value | Average per-query Spearman |
| --- | --- | --- | --- |
| Joined vectors | -0.25 | 0.49 | -0.01 |
| Rank fusion | -0.52 | 0.13 | -0.04 |

**What this means.** Disagreement does **not** predict gain here; if anything the trend is slightly negative and not significant. The figure shows why. The only pairs that gain are **two spectrogram spaces with different frequency axes**:

| Pair | Gain, joined vectors | Gain, rank fusion |
| --- | --- | --- |
| Mel+PCA and CQT+PCA | +0.013 (0.009 to 0.016), real | +0.009 (0.006 to 0.013), real |
| STFT+PCA and CQT+PCA | +0.012 (0.008 to 0.017), real | +0.008 (0.004 to 0.011), real |
| STFT+PCA and Mel+PCA | -0.002, no change | -0.001, no change |
| Any pair with CLAP | -0.029 to -0.040 (joined), -0.041 to -0.093 (rank), real losses | |

Fusion helps when **two spaces are about equally good and see different things**. Disagreement alone is not enough: CLAP disagrees with everything, but it is mainly because it is much better, so fusing with it costs accuracy.

### 3d. Is it worth the cost, and where does it help?

**Cost.** The time to describe one new song from its audio file, averaged over 12 songs after one warm-up song:

| Space | Seconds per song |
| --- | --- |
| STFT+PCA | 0.13 |
| Mel+PCA | 0.11 |
| CQT+PCA | 0.12 |
| Handcrafted | 0.38 |
| CLAP | 0.50 (from the CPU pilot in `docs/FMA_PILOT.md`, includes model loading) |

A team's cost is the sum of its spaces, which is an upper bound because shared audio decoding is not subtracted.

![Quality against cost](images/meta_q3_cost.png)

CLAP gives the best P@10 at about half a second per song. Every team that includes CLAP costs more and scores lower, so **no team is worth its extra time for genre retrieval**. The spectrogram spaces are the cheapest by far (about 0.12 s), and joining two of them adds about 0.01 P@10 for twice the time.

**Per genre.** P@10 inside each genre, with all-five fusion compared against CLAP (16 tests, Holm-corrected):

![Precision by genre](images/meta_q3_genre.png)

| Genre | CLAP | Joined, all five | Rank fusion, all five | Best spectrogram space |
| --- | --- | --- | --- | --- |
| Rock | 0.585 | **0.626 (+0.041, real gain)** | 0.539 | Mel+PCA 0.446 |
| Experimental | 0.383 | 0.369 (no difference) | 0.387 (no difference) | **Mel+PCA 0.396** |
| Instrumental | 0.444 | 0.383 | 0.326 | STFT+PCA 0.332 |
| Electronic | 0.636 | 0.524 | 0.359 | STFT+PCA 0.226 |
| Folk | 0.550 | 0.451 | 0.278 | CQT+PCA 0.226 |
| International | 0.725 | 0.489 | 0.297 | CQT+PCA 0.222 |
| Hip-Hop | 0.765 | 0.565 | 0.230 | Mel+PCA 0.101 |
| Pop | 0.292 | 0.161 | 0.109 | STFT+PCA 0.091 |

**What this means**

1. **Rock is the one genre where fusion is a real win** (+0.041). Rock is the genre where every space does reasonably well (all above 0.36), so no single space dominates the vote.
2. **In Experimental, the spectrogram spaces match CLAP**, and Mel+PCA is nominally ahead. Experimental music is defined more by unusual sound textures than by genre conventions, which a picture of the sound captures as well as a trained network does.
3. **In Hip-Hop and International, CLAP is far ahead** and fusion loses the most, as much as 0.54 under rank fusion. The spectrogram spaces sit near chance there.

## Answers in one line each

1. **Agreement.** The three prongs recommend almost entirely different songs (top-10 overlap 0.013 across prongs against 0.14 within the spectrogram prong); they are genuinely different views of the music.
2. **What each notices.** Timbre and texture drive everything, no space tracks tempo, STFT is mainly a brightness detector, and CLAP alone picks up rhythm.
3. **Fusion.** Equal-weight fusion never beats CLAP overall. CLAP earns most of the Shapley credit, the spectrogram spaces earn almost none, and disagreement does not predict gain. Fusion helps only between equally good spaces (spectrogram pairs, +0.01) and in Rock (+0.04).

## What this suggests for the project

- Keep **CLAP as the default** for "find songs like this" when genre-like similarity is the goal.
- The spectrogram spaces are best used for what they uniquely offer: **cheap, explainable, sound-picture similarity** (brightness and texture), and Experimental music, not as a booster for CLAP.
- If fusion is wanted later, it needs **unequal weights** that trust CLAP more. Learning those weights fairly needs an artist-disjoint training split; that is a separate piece of work and was not done here.

## Limitations

- **Genre is a coarse proxy** for "sounds similar". A higher P@10 means a better match to genre labels, not that listeners would agree.
- **CSLS is switched off** for the spectrogram spaces so every space is ranked the same way. The apps use it; Section 4b of [SPECTROGRAM_ANALYSIS.md](SPECTROGRAM_ANALYSIS.md) measures its small effect.
- **CLAP's time** comes from a different run (the repository's CPU pilot, including model loading), so it is an upper bound. The other four were timed on the same laptop.
- **Handcrafted in joined vectors** uses cosine on its standardised vector rather than its own group distance, since joining needs vectors. Its rank-fusion results use its own distance.
- Questions 1 and 2 use **50 queries**; their intervals are correspondingly wider than Question 3's, which uses all 7,987 songs.
- Only **equal-weight** fusion was tested, by design, to keep the methods simple to explain.

## Files

| File | Purpose |
| --- | --- |
| `music_genome/meta.py` | Pure functions: scoring, rank fusion, P@10/mAP, Spearman, top-10 overlap, bootstrap, Holm, Shapley |
| `scripts/meta_analysis.py` | Loads the five caches, runs Questions 1 to 3, writes results and figures |
| `tests/test_meta.py` | Checks Handcrafted scores match Person 2's ranking, joined vectors equal averaged cosine, rank fusion, metrics, Shapley and Holm |
| `docs/images/meta_*.png` | The seven figures above |
