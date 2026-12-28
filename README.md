# When Hard Negatives Give Away the Answer in Cross-Modal Retrieval

This repository accompanies the anonymous manuscript. It tests how choosing distractors around the correct target changes retrieval scores. The fixed-gallery audit holds candidates and gallery weights constant, changes which candidate is the target, and uses the corresponding real query. Coverage-maximin designs a distribution over galleries from visual features alone. The decoder study evaluates the same scoring rules on real and independent queries.

**Start here.** The offline checks use synthetic inputs and small numerical summaries. No participant recordings, query features, individual predictions, model files or upstream code checkouts are bundled. 
## Layout

| Path | Contents |
|---|---|
| `run.py`, `configs/workflow.json` | Ordered, explicit argument lists. Each command runs from the repository root. |
| `research/rsvp_benchmark/` | Data preparation, visual features, models, training, frozen scoring, resampling, optimization, controls and reporting. |
| `experiments/visual_eeg_pilot/`, `research/icme_visual_eeg/` | Shared feature and recording loaders. |
| `download_datasets.py`, `download_tools/`, `tools/` | Acquisition, integrity checks, aggregation and lightweight tests. |
| `configs/` | Observed environment, upstream revisions, input checksums and intervention settings. |
| `paper_icml/scripts/`, `paper_icml2027_en/scripts/` | Numerical table rows, plots and final English layouts. |
| `reference/` | Small aggregate checks for the manuscript. Training and gallery selection never read these values. |

## Environment and offline checks

Use Python 3.12 in a fresh virtual environment **outside** the checkout for the pristine check. The observed environment was Windows with PyTorch 2.12.0 and CUDA 13.0. Select a [PyTorch build](https://pytorch.org/get-started/locally/) for your driver, including matching torchvision and torchaudio wheels. The recorded packages are in `configs/observed_environment.json`. The requirements pin the numerical stack and leave the audio extension to the wheel resolver. They also list the plotting dependency tabulate explicitly. Full training and some feature extractors require CUDA.

```sh
python -m venv ../retrieval-env
# Activate ../retrieval-env/bin/activate on POSIX or ..\retrieval-env\Scripts\Activate.ps1 in PowerShell.
python -m pip install -r requirements.txt
python -m pip check
python -B tools/check_release.py --pristine --environment
python -B tools/check_commands.py
python -B -m unittest discover -s research/rsvp_benchmark -p "test_*.py"
python -B tools/smoke.py
python -B tools/preview.py
python -B tools/aggregate.py --section heldout --heldout reference/heldout.csv
```

The release check verifies the SHA-256 manifest, source syntax and paths. The command check parses arguments without training. The smoke test covers encoder gradients, sampling, intervention losses and numerical identities. The preview command uses only [aggregate plot coordinates](reference/plot_values.json) to draw Figures 6, 9, 10 and 11 under `outputs/preview/`. The last command rebuilds Table 8 in `outputs/core/`. Omit `--pristine` after downloading inputs or producing local outputs.

For acquisition install Git, Git LFS and curl. For full figures, install licensed Times New Roman fonts. For Figure 1 place the four faces (`times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf`) in `fonts/` or pass their directory via `--fonts`. For Figures 4–11 and 13, install Ghostscript (`gs`, `gswin64c`, or the TeX Live `rungs` wrapper) or pass its executable via `--gs`. The offline previews can use DejaVu Serif. Table commands write numerical rows and do not require TeX.

## Inputs

Run from this directory. Use authorized access and the original terms for each dataset, checkpoint and upstream implementation. Source checkouts retain their licenses. The acquisition steps can be large. Inspect the selected stages before starting them.

```sh
python run.py recordings
python tools/assets.py sources base models
python run.py recordings --execute
python tools/assets.py evd flickr
# Complete the manual inputs below before checking all assets.
python tools/assets.py verify
```

- `sources` checks out the nine revisions in [sources.json](configs/sources.json) under the indicated directories. The external stage separately fetches the pinned [NICE](https://github.com/eeyhsong/NICE-EEG) files. Keep the upstream directory names and original license files. Resolve Git LFS pointers before loading weights.
- `base` fetches the two published ViT-H/14 feature files specified in [the loader manifest](experiments/visual_eeg_pilot/assets/manifest.json) and the [ORHA stimuli](https://osf.io/3mwje/). `models` retrieves DINO, DINOv2, CLIP and the listed text, audio and image model assets. Some upstream URLs use a mutable branch. The recorded digests identify the files used.
- `recordings` obtains [THINGS-EEG2 derivatives](https://osf.io/anp5v/), [THINGS raw sessions and stimuli](https://data.nemar.org/nm000232/v1.1.1/), [Alljoined](https://data.nemar.org/nm000134/v1.0.2/) and [ORHA](https://openneuro.org/datasets/ds005363). `evd` adds the test and training runs for participants 1–3, sessions 1–4. Keep the release manifests and original archive names. The first step writes `datasets/download_manifest.json`.
- `flickr` retrieves the nine Flickr30k test shards and the Flickr8k image and text archives. `verify` covers the 63 files in [assets.sha256](configs/assets.sha256) relative to `datasets/` plus the two feature files. Recording downloads use their own release manifests. A failed checksum requires the matching release of the input.

Expected paths after staging, relative to `datasets/`:

```text
THINGS-EEG2_17ch_100Hz/sub-XX.zip
THINGS-EEG2_NEMAR_v1.1.1/{stimuli,sub-XX}/
Alljoined_NEMAR_v1.0.2/
ORHA_ds005363/
ORHA_Stimuli_OSF/{stimuli.zip,manifest.json}
NeuroDisc_public_weights/{dino_vitbase16_pretrain.pth,dreamsim_official/}
Visual_EEG_frontier_lite/{author_*/,RN50.pt,dinov2_vits14_pretrain.pth,u2netp.onnx}
ViEEG_ICML2026_2365e1b/
NICE_ICLR2024_a7709d81/
CrossModalAudit/{COCO2017,Flickr30k,Flickr8k_Audio,models}/
ExternalRetrievalAudit/{DINOv2,genecis,openai-clip,visual_genome}/
```

**Additional inputs to stage manually**

| Source | Destination under `datasets/` |
|---|---|
| [DreamSim](https://github.com/ssundaram21/dreamsim), single DINO ViT-B/16 adapter | `NeuroDisc_public_weights/dreamsim_official/dino_vitb16_single_lora/{adapter_config.json,adapter_model.safetensors}` |
| [U²-Net](https://github.com/danielgatis/rembg/releases) and [LaBraM](https://github.com/935963004/LaBraM) if missing after checkout | `Visual_EEG_frontier_lite/u2netp.onnx` and `Visual_EEG_frontier_lite/author_LaBraM/checkpoints/labram-base.pth` |
| [COCO 2017](https://cocodataset.org/#download), validation images and the validation captions from the train/val annotation archive | `CrossModalAudit/COCO2017/{val2017.zip,captions_val2017.json}` |
| [Karpathy splits](https://www-cs-faculty.stanford.edu/people/karpathy/deepimagesent/) | `CrossModalAudit/Flickr30k/caption_datasets.zip` |
| [Flickr8k Audio](https://sls.csail.mit.edu/downloads/placesaudio/downloads.cgi) and [Wav2CLIP](https://github.com/descriptinc/lyrebird-wav2clip/releases/tag/v0.1.0-alpha) | `CrossModalAudit/Flickr8k_Audio/flickr_audio.tar.gz` and `CrossModalAudit/models/wav2clip.pt` |
| [GeneCIS checkpoint instructions](https://github.com/facebookresearch/genecis/blob/0c5c968c01b8ccffcc0990af2b430d21d7a12f49/DOWNLOAD.md) | `ExternalRetrievalAudit/{vitb16_backbone.pt,vitb16_combiner_head.pt}`. The first external command retrieves the referenced Visual Genome images. |

## Execution

`python run.py` lists stages. By default the runner prints each command. Add `--execute` to run it. Stages run in the supplied order and stop on error. They do not infer prerequisites. Run the following groups in order after staging the inputs. For a single stage, `--start` and `--stop` select one-based inclusive command numbers. For example, `python run.py panel --start 1 --stop 3` previews the first three commands. Check existing outputs before resuming. Use a separate working copy for new settings.

```sh
python run.py things cohorts protocols --execute
python run.py panel controls --execute
python run.py geometry budget heldout --execute
python run.py external transfer --execute
python run.py comparison decoder calibration --execute
python run.py tables --execute
python run.py figures --execute
```

1. **Queries and scores.** `things` reserves the exploratory split, samples disjoint fitting, validation and held-out concepts, extracts visual targets and saves model scores. [The THINGS configuration](research/rsvp_benchmark/neurodisc_benchmark_config.json) fixes 1,200/120/120 concepts, four images per concept and 24 draws at one and four trials. The official test pool has 200 images. `cohorts` prepares Alljoined photo events and ORHA folds, then generates the alternate visual views. `protocols` reuses frozen scores for Random, Target-Hard, Balanced-Hard and Symmetric-Hard.
2. **Model comparisons.** `panel` evaluates NeuroBridge, AlignVis, ViEEG, UBP, AVDE, EEGNet, ShallowConvNet and DeepConvNet with shared retrieval evaluation. The adapters implement the study's training conditions. Inspect `gallery_recent_baselines.py` and `gallery_external_baselines.py` for backbone and batch settings. `controls` includes repetition, prior, shuffle and learned calibration comparisons.
3. **Design.** `geometry` builds candidate supports, solves constrained designs and runs the threshold, coverage and exposure controls. `budget` integrates galleries and measures finite-query error. `heldout` uses 480-image pools. Geometry uses image features only. Keep the design and scoring steps separate.
4. **External tests.** `external` reconstructs EVD-Bench Hard-10, runs NICE-BASE and audits the four official GeneCIS tasks. `transfer` extracts text, image and speech features, builds the seven 1,000-image pools, runs the ETG-first optimization and replays the frozen designs. Its [mixture configuration](research/rsvp_benchmark/crossmodal_coverage_etg_mixture.json) applies to transfer only.
5. **Decoder and ablations.** `comparison` builds reference scores, pair controls and the kernel simulation. `decoder` fits individual and joint models, including the matched intervention, repeat and adaptation arms. `calibration` restores the three saved arm descriptors in `configs/control_arms.json`, selects settings on validation data, then scores held-out queries and independent references.

## Reading the evaluation

For a gallery of size `K` the uniform baseline is `1/K`. Centrality is the mean similarity to the other candidates. The prior intervention adds the within-gallery standardized centrality to the standardized query score at equal weight. In Balanced-Hard each candidate supplies its own query with weight `1/K`. Fixing gallery probabilities alone does not fix marginal target frequencies. Matched analyses additionally control those frequencies. Use the paired contrast calculated before rounding, in percentage points (pp). Do not subtract rounded percentages or treat seeds and trials as independent participants.

Table 7 reports similarity, leakage, frequency bias, difficulty disparity, easy-target gap, hard-pair coverage and query-budget errors under exact gallery integration. Compare BEE at the same query budget. The calibration analysis subtracts the change for independent queries from the change for paired queries. Selection uses validation scores. The individual table builders preserve the resampling unit for each analysis.

## Paper index

Numbers refer to the anonymous two-column manuscript including its single-column appendix. The job column gives the stage and command number **after** its input stages. For example, `python run.py tables --start 9 --stop 9 --execute` rebuilds Table 7 after training and budget evaluation. Paths below omit `.tex` for row fragments. Experiment results live in `research/rsvp_benchmark/results/`. Derived rows go to `paper_icml/tables/`, core CSV/JSON files to `outputs/core/`, and Table 7 to `outputs/table7/`.

| Table | Input and job | Output or comparison |
|---|---|---|
| 1 | panel → tables 1 | `table01.csv`, three visual spaces, eight candidates |
| 2 | external → tables 1 | `table02_local.csv` combines NICE-BASE with the local Combiner replay. |
| 3, 4 | protocols and controls → tables 3 | `reversal` for paired intervals, `protocol_accuracy` for raw and fused scores |
| 5 | controls → tables 4 | `learned`, balanced-test NLL on two splits |
| 6 | panel → tables 1 | `table06.csv`, Kendall's tau-b for eight models |
| 7 | geometry and budget → tables 9 | `table7.csv`, `folds.csv` and `model_errors.csv` |
| 8 | heldout → tables 1 | `table08.csv` from `gallery_heldout_summary_v1.csv`, native and similarity-matched designs |
| 9, 10 | transfer → tables 6 | `crossmodal_gallery` and `crossmodal_models` |
| 11, 12 | transfer → tables 7 | `coverage_transfer_etg_metrics` and `coverage_transfer_etg_budget` |
| 13 | decoder and calibration → tables 8 | `decoder_qdg`, four-way attribution |
| 14, 15 | panel → tables 2 then 5 | `model_panel`, `model_multishot`. Job 2 adds the Random replay. |
| 16 | protocols → tables 3 | `protocol_accuracy_averaged` |
| 17 | comparison, decoder and calibration → tables 8 | `decoder_core` |
| 18, 19, 20 | same → tables 8 | `decoder_full_{things,alljoined,orha}`, respectively |
| 21, 22 | same → tables 8 | `decoder_qdg_eight`, `decoder_cost`. Timings depend on hardware. |
| 23, 24, 25 | same → tables 8 | `decoder_ablation_{things,alljoined,orha}`, respectively |
| 26, 27 | same → tables 8 | `decoder_adapt` and `decoder_scale` |

### Figure reproduction

Run the table stage first. Figure 1 uses outputs from Figure 2 and Table 3. Each job below is a one-based index in `python run.py figures`. Plots are written under `paper_icml/figures/`. The standard experiment environment runs all seven jobs. PDF font conversion, installed fonts and renderer versions may affect appearance.

| Figure | Job | Output under `paper_icml/figures/` and input |
|---|---|---|
| 1 | 7 | `framework/figure1_gallery_blue.pdf` from the four stimuli, frozen gallery scores, paired contrasts and gallery weights |
| 2, 3 | 1 | `eeg_evidence/real_fixed_gallery.pdf` and `leakage_across_spaces.pdf` from recorded epochs, original images and gallery statistics |
| 4, 5 | 2 | `varied/public_benchmark_audit.pdf` and `eeg_shuffle_controls.pdf` from nine NICE fits, GeneCIS gallery-only resampling and paired participant records |
| 6 | 4 | `varied/learned.pdf` from both calibration splits, including coefficient magnitudes and paired intervals |
| 7 | 6 | `varied/paired_models.pdf` from eight-model rankings and participant-level gaps |
| 8 | 3 → 6 | Job 3 recomputes the 22-point ORHA frontier in `outputs/orha4_boundary.json`. Job 6 checks its input digests and writes `varied/tradeoff.pdf`. |
| 9 | 6 | `varied/crossmodal_reversal.pdf` from matched and original gallery results across all three transfer datasets |
| 10 | 6 | `varied/coverage_transfer_gains.pdf` from seven pools and per-model errors at 32 queries and 16 galleries per query |
| 11 | 6 | `varied/decoder_query_attribution.pdf` from genuine and independent query gains in `selected_attribution.csv` |
| 12 | 5 | `eeg_evidence/scalp_erp_topographies.pdf` from the three cohorts, six windows and a shared electrode reference |
| 13 | 6 | `varied/decoder_protocol_gains.pdf` from paired participant scores, recomputing 12 means and paired intervals |

To repeat the verification after the full table and figure stages, run

```sh
python -B tools/check_replay.py --figures
python -B tools/preview.py --results research/rsvp_benchmark/results
```

The first command compares 31 table outputs to the archived release, checks the ORHA frontier and renders the 13 PDFs. Omit `--figures` for tables alone. The second independently extracts the plotted coordinates of four figures and compares them against the offline snapshot. These are strict archived-replay checks. New optimization runs, timing measurements and independently fitted networks can yield different values.

To redraw only Figure 9 after `transfer`, use

```sh
python -B paper_icml2027_en/scripts/build_appendix_figures.py --only 9 --out paper_icml/figures/varied --preview outputs/preview
```

To use the exact plotting stack for Figures 4–11 and 13, activate a separate Python 3.13 environment and install `requirements-figures.txt`. Run figure jobs 2, 4 and 6 in that environment after the normal stages, including job 3. This option affects rendering only. For recordings stored on a separate volume, pass the recording root to `python paper_icml/scripts/build_scalp_topographies.py --data PATH` after preparing the ORHA cohort and Alljoined image map.

## Evidence and limitations

- **Table 2.** EVD-Bench uses a reconstructed protocol and an independent NICE-BASE implementation, with subjects 1–3, seeds 0, 1 and 2, split 20261126 and 12,000 paired participant draws after seed averaging. Use the cohort summary for NICE. The auxiliary NEAR replay in the external audit is a separate diagnostic. 
- **Seeds.** The archived training runs use 20261123 and 20261124. The THINGS design uses 20261125 and the archived reference sampling uses 20261127. The manuscript also describes separate runs with 20000023, 20000024 and 20000027. Their run records were unavailable. This release keeps the archived settings. Each stage may have additional sampling and optimization seeds in its script or configuration.
- **Reconstruction.** The workflow links the surviving implementations and settings. Some preliminary gallery support and warm-start runs lack complete historical command lines. Unrecorded flags use the saved program defaults. Time-limited LP solves may differ across machines. The ORHA DINO-base extraction entry point reconstructs a missing export step. Its 64 × 768 output matched the archived array element by element. The `reference/` files support numerical checks without substituting for missing training runs.
- **Verification scope.** Archived scores and designs were replayed through all nine table jobs and all 13 figure builders. The scalp plot was also recomputed from raw recordings. The remaining checks cover syntax, command parsing, model construction, gradients, statistical controls and input digests. A fresh acquisition of all datasets and a complete training run were not repeated. Availability of upstream resources and hardware-dependent execution times may change.

Keep `SHA256SUMS` with the source snapshot. Run experiments in a working copy and keep downloaded resources, generated outputs and local credentials outside the distributed file list.
