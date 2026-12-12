# How much does editing a recording change its representation?

Open **Analysis → Stability** to compare the original and edited versions of 250 songs. The saved results ship with the app and work with the audio-free catalog. The interactive view includes per-edit metrics, examples with large movements, a clustering comparison and CSV downloads of the sampled IDs and treatment strengths.

The opening charts show original-song recovery, clean top-ten neighbour retention and edited genre precision@10 for all 15 representations. Gold ticks mark clean genre precision. Expand **Genre precision drop and uncertainty** for paired changes and 95% bootstrap intervals, or **Compare audio modifications** for heatmaps. Each representation has its own collapsible panel with all three per-edit metrics, distances and song examples. The comparison, clustering, methods and export sections can also collapse.

## What changed in this sample?

| Representation | Original recording ranked first | Genre precision@10, clean → edited | Genre clustering ARI, clean → edited |
| --- | ---: | ---: | ---: |
| CLAP | 87.2% | 45.7% → 40.9% | .057 → .064 |
| MERT | 89.2% | 22.5% → 20.9% | .003 → .001 |
| Handcrafted | 98.0% | 27.7% → 26.0% | −.001 → −.006 |
| STFT + PCA | 55.6% | 23.3% → 19.3% | .058 → .020 |
| CQT + HOG | 98.4% | 21.6% → 21.6% | −.001 → .002 |

**For finding music of the same genre**, CLAP led all fifteen spaces after editing. Its decline of 4.8 percentage points had a paired 95% interval of −6.9 to −2.8 points. Random neighbours gave 12.9%. **For recognizing the same recording**, CQT + HOG recovered 246 of 250 originals, and handcrafted recovered 245. CQT + HOG kept 78.2% of its original ten neighbours. Its genre precision changed by less than 0.1 points, with an interval of −1.1 to +1.2 points.

**The type of edit changes the comparison.** On the same 50 low-pass queries, MERT recovered 47 originals and CLAP recovered 24. On the same 50 pitch-shifted queries, CLAP recovered 49 and MERT recovered 26. Gain left every spectrogram representation able to recover the original song. Their peak-relative dB mapping removes most absolute-level information. For STFT + PCA, tempo edits reduced identity recovery to 15/50, while same-genre precision changed by only −0.2 points in that group.

**Nearby songs can share genre even when clusters mix genres.** All edited partitions had genre ARI below .07. In MERT's edited partition, 240 of 250 songs landed in one cluster. CLAP still placed about four same-genre songs among the ten nearest neighbours despite weak agreement at the level of eight whole-library clusters.

The five unchanged controls gave mean relative drift below 0.00001 in every space. Rounding, decoding and re-encoding alone produced much less movement than the principal treatment effects.

![Original recovery and genre precision change across fifteen representations and five edits](images/stability_250.png)

## Experiment

The sample is a uniform draw without replacement from labelled songs covered by all 15 representations. With seed 42, the draw contains 48 Instrumental, 37 International, 32 Folk, 30 Rock, 29 Experimental, 27 Electronic, 25 Pop and 22 Hip-Hop tracks. A shuffled assignment gives each edit 50 songs. Every representation receives exactly the same edited rendition of a given song. This design estimates performance in a mixed collection where each song experiences one edit. A comparison between edit types also reflects the particular songs assigned to each type.

| Edit | What happens to the audio |
| --- | --- |
| Gain | Lower the amplitude by a uniform 3–15 dB. Keep floating-point samples to avoid clipping or quantization. |
| Pitch | Shift up or down by a uniform 1–3 semitones while keeping duration. |
| Tempo | Draw a factor between 1.07 and 1.20. Speed up by that factor or slow down by its reciprocal with pitch preserved. |
| Noise | Add white Gaussian noise at a uniform 12–25 dB signal-to-noise ratio relative to each recording’s power. |
| Low-pass | Draw a cutoff from 1.8–4.5 kHz and attenuate higher frequencies with an eighth-order Butterworth filter run forward and backward. |

Each extractor follows its normal 30-second excerpt rule. Faster playback can yield a shorter input, and slower playback can move the ending outside the window. Pitch and tempo processing can introduce phase-vocoder artifacts. The study measures the whole edit as heard by the extractor. Gain models a level change. It does not simulate amplifier distortion.

The clean gallery consists of the same 250 songs with their original cached vectors. CLAP and MERT use their frozen checkpoints. Handcrafted descriptors use the stored scaler and equal group weights. Spectrogram descriptors use the existing tensor transforms and frozen PCA bases. Five songs are also decoded and re-encoded without an edit as a numerical control. No perturbed recording is added to the reference library.

## Reading the measurements

- **Relative drift** divides the edited-to-original distance by that song’s median clean distance to the other 249 tracks. Values near zero mean little movement. A value of one means the edit moved the representation as far as a typical different recording. This denominator makes the measure readable even for MERT, whose raw cosines are often high.
- **Same song ranks first** measures how often an edited query recovers its own recording from the 250 clean candidates. Chance is 1/250. **Neighbour retention** measures the fraction of the original ten other neighbours still present after the edit.
- **Genre precision@10** excludes the query’s own recording and asks how many of its ten nearest clean neighbours share the primary FMA genre. The paired change compares edited and clean queries on exactly the same songs. The 95% percentile interval resamples songs 1,000 times with a fixed gallery. Same-artist matches are allowed. These intervals describe query variation in this sample.
- **Clustering** uses average linkage and the eight represented genres as the requested cluster count. One run uses all clean vectors and a second uses all edited vectors. Adjusted Rand index (ARI) compares each partition with genre labels, and then compares the two partitions directly. A score of one means identical pair assignments. Zero is chance-level agreement. A stable partition can still group genres poorly.

Distances are one minus cosine except for handcrafted, which averages the six calibrated group distances. The study uses these distances directly throughout. The spectrogram UI additionally applies a hub correction to its ranking. Results concern a 250-song gallery and one draw of perturbations, so they do not establish invariance across the entire FMA collection.

## Reproduce

Run from the repository with the full audio catalog, features and pinned model weights installed:

```bash
.venv/bin/python scripts/analyse_stability.py
```

The extractor verifies each sampled recording and saves finished trial vectors in the ignored cache. Rerunning resumes from completed trials. The script writes the measured report to `music_genome/analysis/stability/results.json` and the shareable comparison plot to `docs/images/stability_250.png`.
