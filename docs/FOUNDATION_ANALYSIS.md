# Foundation embedding analysis

**Current interface:** Listening lab, Artist-disjoint probe, and CLAP-only Language correspondence. The earlier geometry, neighbourhood/hubness and centering sections below are retained as historical findings and are no longer shown or recomputed by the preparation workflow.

Measured on the 7,988-song FMA catalog using pinned, existing CLAP (512-D) and MERT (768-D) features. Seed 42; original cosine spaces, not UMAP/t-SNE coordinates. No reference embeddings were changed.

| Measure | CLAP | MERT |
| --- | ---: | ---: |
| Genre precision@10 (macro) | 63.0% | 39.2% |
| Different-artist precision@10 (micro) | 54.7% | 33.4% |
| Artist-disjoint balanced accuracy | 68.6% | 55.7% |
| Artist-disjoint macro F1 | 0.678 | 0.536 |
| Shared mean-direction norm | 0.594 | 0.897 |
| Centred effective rank | 48.3 | 101.4 |
| Never retrieved in top ten | 1.7% | 12.5% |
| Maximum neighbour-list appearances | 63 | 211 |

## Interpretation and methods

CLAP has higher genre retrieval and artist-disjoint probe scores in this catalog. Its 63.0% ordinary precision falls to 54.7% when known same-artist recordings are excluded; artist similarity contributes to apparent genre retrieval. MERT falls from 39.2% to 33.4%. Random micro precision is 12.49%. These are in-corpus neighbourhood diagnostics, not an independent retrieval test set. Unknown artist names cannot reliably exclude same artists.

Distinct-recording pair cosine has median 0.343 for CLAP and 0.816 for MERT, from 20,000 seeded pairs. MERT also has a stronger shared direction (mean unit-vector norm 0.897 versus 0.594). High MERT cosine therefore does not imply equivalent perceptual similarity. Retrieval pooling and scores have not been corrected or changed.

Effective rank is exp(entropy) of centred covariance eigenvalue shares on a seeded 1,500-song sample. It describes spread, not representation quality or the number of musically meaningful factors. MERT spreads its remaining centred variance across more directions, despite its stronger common direction.

Hubness counts every recording’s appearances across all leave-one-out top-ten lists. MERT’s largest hub appears 211 times versus CLAP’s 63; 12.5% of MERT recordings never appear versus 1.7% for CLAP. This describes concentration and is not automatically a defect. CLAP and MERT share only 8.3% of their top-ten neighbours on average; disagreement can be complementary and is not itself evidence of correctness.

The genre probe uses the same fixed artist-group split for both models: 5,787 training and 2,201 test recordings, zero known artist overlap. Balanced logistic regression has C=1 and no test-set tuning. Balanced accuracy averages recalls; macro F1 gives each genre equal weight. This is one exploratory split, without confidence intervals or repeated-split significance claims. Frozen pretrained embeddings are reused; unknown pretraining overlap is not ruled out.

## CLAP language correspondence

Three fixed English prompts per genre are encoded by the same pinned CLAP checkpoint. Average and L2-normalise the three text vectors; choose the greatest text/audio cosine. Ensemble balanced accuracy is 48.4%, macro F1 0.466; uniform-label chance is 12.5%. No downstream text classifier is trained. Median top-two cosine margin is 0.059; it is not calibrated confidence.

| Prompt template | Balanced accuracy | Agreement with ensemble |
| --- | ---: | ---: |
| This is a recording of {} music. | 42.8% | 77.5% |
| A song in the {} genre. | 47.1% | 70.8% |
| The sound of {} music. | 43.1% | 75.4% |

The ensemble improves over each individual wording here, but prompts were not assessed on a separate prompt-selection set. Broad source labels such as International and Experimental are not precise acoustic descriptions. Genre confusion and mean cosine tables in the UI expose which labels align or overlap. Genre agreement alone cannot measure overall musical similarity.

| Text genre query | Precision@10 | Random baseline |
| --- | ---: | ---: |
| Electronic | 60.0% | 12.5% |
| Experimental | 50.0% | 12.5% |
| Folk | 0.0% | 12.5% |
| Hip-Hop | 90.0% | 12.5% |
| Instrumental | 30.0% | 12.5% |
| International | 100.0% | 12.5% |
| Pop | 100.0% | 12.5% |
| Rock | 40.0% | 12.5% |

The reverse-direction table ranks all audio using each genre text vector. Six additional fixed descriptions explore voice, piano, drums/energy, acoustic calm, synthesizers and distorted guitar. Their top-eight results and listening controls are available in Analysis → CLAP → Language correspondence. Instrument, mood and tempo descriptions have no independent labels here; these are qualitative examples, not accuracy measurements. The prompts are English only; this study does not establish multilingual correspondence. MERT has no aligned text encoder and is not evaluated by applying CLAP text vectors to its space.

## Reproduce and inspect

Run `.venv/bin/python scripts/analyse_foundation.py` with local pinned CLAP weights; it loads offline. Results are atomically saved to `cache/fma_small/analysis/foundation.json`, with manifest fingerprint, exact feature-file hashes, encoder configurations and seed. `--without-language` computes only numeric diagnostics. The UI rejects reports after reference features or the manifest change. Existing source data, feature caches and PCA models are reused unchanged.

Analysis implementation lives under `music_genome/analysis/foundation/` (metrics, language, UI); comparison and handcrafted studies have their own folders. Earlier handcrafted import paths remain compatibility adapters. Spectrogram analysis was already modular and remains in its existing modules. Every UI section exposes a help tooltip describing its question, metric and evaluation scope.

## Extended experiments: centering and controlled language

Analysis now groups CLAP and MERT under Foundation models. Each model has Geometry, Neighbours & hubness, Artist-disjoint probe, Centering experiment and Listening lab; Language correspondence exists only for CLAP. Handcrafted ablation follows Foundation models; Representation comparison is last. Charts label both axes, including units/fractions. Duplicate cross-model overlap metrics were consolidated into Representation comparison, and the repeated handcrafted prose summary was removed.

Centering subtracts the full reference mean and re-normalises vectors, then evaluates the same 512 seeded queries against every reference. This is exploratory in-corpus geometry intervention, not held-out accuracy or a deployed search change.

| Model | Original macro precision@10 | Centred macro precision@10 | Top-ten overlap before/after |
| --- | ---: | ---: | ---: |
| CLAP | 62.82% | 63.64% | 84.4% |
| MERT | 40.11% | 41.10% | 50.0% |

MERT changes half its top-ten neighbours after centering, but genre precision improves by only about one percentage point on this sample. Lowering raw cosine is therefore different from establishing a better retrieval system. No significance claim is made for this single exploratory sample.

Controlled CLAP contrasts hold sentence structure approximately fixed while changing an intended attribute. Text cosine quantifies prompt similarity; overlap counts shared songs in their top-twenty sets. These are behavioural probes, without independent instrument/tempo/mood labels.

| Contrast | Text cosine | Top-20 overlap |
| --- | ---: | ---: |
| Acoustic → electronic | 0.488 | 0% |
| Slow → fast | 0.349 | 0% |
| Instrumental → vocals | 0.567 | 0% |
| Piano → guitar | 0.587 | 0% |
| Calm → energetic | 0.530 | 0% |
| Negation: with → without drums | 0.777 | 20% |

The with/without-drums pair has higher text cosine and more shared retrievals than these other contrasts. This is a negation stress test, not proof that either list actually contains/omits drums. Combined prompts (fast+piano, electronic+calm, guitar+vocals) report overlap with each ingredient’s independent retrieval set; listening examples support qualitative inspection rather than a compositional-accuracy claim.

## Listening lab and decoder feasibility

The current CLAP/MERT encoders have no waveform decoder; their pooled vectors omit timing and phase. AudioLDM demonstrates generative conditioning on CLAP representations, but matching encoder/conditioning spaces is essential. [AudioLDM2 documentation](https://huggingface.co/docs/diffusers/en/api/pipelines/audioldm2) specifies `laion/clap-htsat-unfused` plus Flan-T5 and AudioMAE-related generation components, whereas this app uses `laion/larger_clap_general`. Equal vector dimensionality does not establish checkpoint compatibility or provide an inverse of our reference vectors. No generator is downloaded and no generated music is claimed.

For both models, the lab accepts 2–4 ordered song waypoints. It L2-normalises linear mixtures at intermediate positions, retrieves the nearest unused library recording, and keeps endpoints exactly. The graph shows cosine to the start/end and fit to each interpolated target. This is SMOTE-inspired vector interpolation used for retrieval, without class balancing, a decoder or synthesis. The optional WAV preview crossfades four-second source excerpts at 16 kHz with 0.5-second linear fades. It edits existing waveforms and does not establish tempo/key continuity or perceptual smoothness. Original audio remains untouched.

CLAP additionally supports semantic steering: `normalise(audio + strength * normalise(text_target - text_source))`, followed by exact cosine retrieval excluding the source song. Strength zero equals ordinary audio retrieval. This is an inspectable semantic-arithmetic hypothesis; it does not edit the source audio.

Run `.venv/bin/python scripts/analyse_experiments.py` after the foundation report to prepare paired centering and the checkpoint-matched text bank. The text bank is numerical NPZ with manifest/reference feature hashes; its checksum is recorded in the report. UI interactions use these cached vectors and never load model weights. Implementation: `experiments.py`, `semantic.py`, `lab_ui.py` and `charts.py` under the existing foundation analysis folder.

## Listening comparison and synchronized previews

The Listening lab now has separate Navigate between songs and Steer a song tabs (steering is CLAP-only). Navigation previews every selected waypoint before building the route. Steering previews its source immediately and lets the user preview each retrieved destination.

After building a route, Create comparison previews prepares the vector-guided route and a random route. Both retain the identical first/last recordings and playlist length. Random middle recordings are sampled uniformly without replacement from the full catalog, excluding endpoints; seed 42 is repeatable and editable. With more than two waypoints, the random control retains only the first and last, deliberately not the interior waypoints. Both use up-to-four-second excerpts and the same 0.5-second linear crossfade setting, bounded to half each adjacent excerpt for short tracks.

Each preview has its own audio controls and a synchronized timeline. Starting either comparison pauses the other. The cursor follows the HTML audio element’s currentTime; pause, seek and finish update the display. During an overlap, two cards show their titles, artists, excerpt positions and linear amplitude mix gains. These gains follow the same fade durations used in the audio construction. They are not perceived loudness percentages. Timeline segments seek to each excerpt’s actual start, which can be inside a crossfade. Download controls export each preview as WAV.

The audio builder returns sample-derived start/end/fade metadata together with the WAV (`experiments.montage_with_timeline`). The shared renderer (`timeline_player.py`, `player_assets/timeline.js` and `.css`) consumes those intervals for both route types. It uses requestAnimationFrame only while playing and reads the audio clock on every update; there is no independent progress timer or decorative equalizer.

## Inline previews and automatic comparison

All Listening lab recording previews now live inside their tables: chosen waypoints, bridge results, random middle songs, steering source and steered results. Each row has Play/Pause/Stop and elapsed time, using the common browser audio controller. The separate inspection selectors and detached recording players were removed. Crossfade players remain visible side by side and coordinate playback with row previews.

Building a bridge now prepares both crossfades automatically; the explicit preparation button and spinner are gone. Changing the random seed automatically refreshes its cached audio. The optional cosine progression curve is inside How the math works, along with equations and concrete explanations of cosine, normalised interpolation, greedy nearest-unused selection, random controls, text steering and linear fade gains. Playback timelines remain outside the dropdown.

## Expanded bidirectional steering

All 16 controlled contrast pairs can be used Forward or Reverse, yielding 32 directions. Reverse swaps the identical source/target text vectors: `d_reverse = normalise(t_source − t_target) = −d_forward`. Strength remains nonnegative, with zero returning ordinary song retrieval. Changing direction invalidates the previous results until retrieval is run again.

New pairs cover happy/sad, bright/dark, soft/loud, sparse/dense, smooth/distorted, percussion/melody, strings/brass, live/studio, jazz/rock and classical/hip-hop, alongside the original contrasts. The bank was rebuilt offline with the pinned corpus-matched CLAP checkpoint; cached source features and downloaded audio are reused. These are exploratory descriptions, not verified perceptual attribute axes.

## Random-route target fit and song-name search

In both CLAP and MERT navigation, **Refresh random songs** advances the displayed comparison seed and resamples intermediate songs, updating their scores and crossfade together. The first/last songs and vector-guided route are retained. **Pick random waypoints** chooses a new set of two to four route songs while preserving the current waypoint count. Build the bridge after choosing those new waypoints.

The listening comparison now plots guided and random recordings against the **same intended intermediate vector at each step**. Both curves use cosine to that target; the random songs do not define a separate interpolation path. Endpoint fit is one by construction. Interior values vary with the seed and available recordings. Random-row tables expose the same target/start/end scores. `path_targets` and `route_scores` are shared by both paths, including multiple-waypoint routes.

Song inputs use the shared Streamlit `ui/song_picker.py` helper. Click a field and type part of the song title, artist or track ID; the matching list displays title, artist and stable ID. It supports full-library query forms, ordered waypoints, steering, and song selectors inside language studies. Selection values remain IDs, and result-only selectors stay restricted to their result set.
