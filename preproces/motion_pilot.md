# EgoDex local motion pilot

Can patch matching entropy, motion direction entropy, local vector coherence, and spatial clustering identify regions moving relative to the background more accurately than feature change alone? Each method gets the same budget of 26 patches per clip pair.

The experiment uses RGB video and frozen V-JEPA 2 features. It requires no training and reads no HDF5 files, hand annotations, object masks, or camera poses.

## Run the pilot

Copy `motion_pilot.py` into `preproces/` on the server. Run the following commands from the project root. The script also works as a standalone file with `python /path/to/motion_pilot.py`. The existing `ll-jepa` environment needs torch, torchvision, transformers, numpy, opencv-python-headless, and Pillow 10.1 or later.

```bash
conda activate ll-jepa
cd ~/ucr_work/Long-Latent-JEPA
CUDA_VISIBLE_DEVICES=1 python -m preproces.motion_pilot --count 8 --out visualizations/motion_v1
```

Adjust the GPU index as needed. For a quick check, use `--clips 6 --count 5 --out visualizations/motion_smoke`. Choose a new output directory for each run because the script refuses to overwrite an existing directory.

By default, the script visits distinct tasks in the order listed in `TASKS`. Within each task, it selects the shortest MP4 filename with at least 32 video frames, breaking ties alphabetically. It skips missing tasks and continues down the list. The selected paths are saved in `run.json`.

To repeat a specific sample, supply 5 to 10 existing files with at least 16 frames each. The example assumes these paths exist under the Part 1 directory.

```bash
python -m preproces.motion_pilot --out visualizations/motion_fixed --episodes \
  add_remove_lid/0.mp4 build_unstack_lego/0.mp4 clean_surface/0.mp4 \
  flip_pages/0.mp4 crumple_flatten_paper/0.mp4
```

| Option | Default path |
|---|---|
| `--part` | `/data/ycg/ucr_work/egodex/part1` |
| `--checkpoint` | `/data/ycg/ucr_work/jepa` |
| `--cache` | `/data/ycg/ucr_work/egodex_embeddings` |

The script checks cached files under `part1/<task>/<id>.pt` against the video path, frame indices, tensor shape, and checkpoint path. A path check cannot detect weights replaced at the same location. Missing features are extracted with the frozen encoder. Use `--fresh` to force extraction. Both modes leave the cache unchanged.

Each video contributes up to the first 36 complete 8-frame clips by default. The script drops incomplete trailing clips. At 30 FPS, this covers up to 9.6 seconds. Increasing `--clips` extends the time window and increases memory use.

## Read the outputs

Each video produces `motion.gif` at roughly half speed, `middle.png` for the middle clip pair, `features.npz` for patch data, and `pairs.csv` for pair metrics. The top-level `summary.csv` contains one row per video.

Every comparison uses two consecutive clips. The background image is the last frame of the earlier clip. The display shows both end-frame indices and times in seconds. Each arrow connects a source patch in the earlier clip to its match in the later clip using the same image coordinates. Displacements are computed independently for each pair, with no accumulation from the first frame.

| Left | Center | Right |
|---|---|---|
| RGB crop seen by the encoder | Feature change at fixed coordinates | Valid raw matches |
| Match entropy | Local motion direction entropy | Local vector coherence |
| Motion after global translation removal | Connected motion regions | Combined importance score |

Heatmaps run from dark (0) to yellow (1). Feature change is capped at 1 for display only. Gray indicates insufficient local evidence. Cluster colors apply only within one pair. Arrow lengths show displacement in the displayed coordinate system. Each patch spans 16 model-input pixels. Positive x points right and positive y points down. These displacements do not measure physical velocity.

In `features.npz`, `xy` has shape `[256, 2]`, `frames` stores clip end-frame indices, and `fps` stores the video frame rate. The remaining arrays use the clip-pair index as their first dimension. Reshape scalar maps from `[pairs, 256]` to `[pairs, 16, 16]` in row-major order. The last dimension of `raw` and `residual` holds `(dx, dy)`. Each pair has one shared 2D translation, `shift`.

Pair `i` uses `frames[i]` and `frames[i+1]`. **Write the result to memory only after the later clip ends** to avoid using future observations.

## Compute the features

1. **Cosine similarity (`similarity`)**. Select the last temporal slice of each clip's `[4, 16, 16, 1024]` embedding. It includes context from the full clip. L2-normalize each 1024-dimensional patch vector. Compute all cross-clip dot products to form a 256 × 256 matrix `C`. Each row represents a source patch and each column a destination patch. The row maximum `similarity[i]` lies approximately in [−1, 1]. It is an uncalibrated cosine score.

2. **Fixed-position change (`change`)**. Compute `1 − C[i,i]`, which ranges from 0 to 2. This compares the same image coordinates across clips. Lighting, occlusion, viewpoint, and context changes can all produce high values.

3. **Displacement (`raw`, `magnitude`, `valid`)**. Set `j = argmax C[i,:]`. Compute `raw[i] = xy[j] − xy[i]` and its Euclidean length `magnitude[i]` in patches. The magnitude baseline includes all best matches, including unreliable jumps. A match is valid if the best reverse match for j is i, similarity is at least 0.5, and length is at most 5 patches. Adjust these thresholds with `--sim` and `--max-jump`. Keep zero displacements for background estimation.

4. **Match entropy (`match_entropy`)**. Compute `p[i,j] = softmax(C[i,:] / τ)[j]` with `--tau 0.07` by default. Then compute `Hmatch[i] = −Σⱼ p[i,j] ln(p[i,j]) / ln(256)`. A uniform distribution has entropy 1. Softmax assigns probabilities even when no true match exists, so a confident mismatch can have low entropy.

5. **Global translation and residual motion (`shift`, `residual`, `active`)**. Take the componentwise median of valid displacements to estimate translation g. Compute `r[i] = raw[i] − g`. With fewer than 12 valid matches, set `global_ok=0`, store a zero placeholder for g, and disable all residual candidates. An active patch requires a valid global estimate, a valid match, and `‖r[i]‖ ≥ 0.5`. The estimate assumes that the background dominates and moves approximately by translation. Rotation, depth parallax, and large foreground regions moving together can violate this assumption.

6. **Motion strength (`strength`)**. Active patches receive `S = ‖r‖ / (‖r‖ + σ)`. Other patches receive zero. With the default `--sigma 1`, a one-patch displacement scores 0.5. The score approaches 1 as displacement increases.

7. **Neighborhood support (`support`)**. Count active neighbors within Chebyshev distance `--radius` of each source patch. The default radius of 2 gives a 5 × 5 window clipped at image edges. Include the center if active. Each neighbor's weight w is its maximum cosine similarity. If the center is inactive or fewer than three active patches contribute, the next two features are NaN and contribute zero to their respective scores.

8. **Direction entropy (`motion_entropy`)**. Use `atan2(dy, dx)` on residual vectors to assign directions to eight bins centered at 0°, 45°, …, 315°. Sum w per bin and divide by total weight to obtain q. Compute `Hdir = −Σ q ln(q) / ln(8)`, treating empty bins as zero contributions. Low entropy means motion concentrates in a few directions. Bin boundaries can split nearly identical directions.

9. **Vector coherence (`coherence`)**. Compute `Coh = ‖Σ w r‖ / (Σ w ‖r‖ + 10⁻⁹)`. Aligned motion approaches 1. Equal and opposite weighted vectors cancel toward 0. Rotation and deformation can also cause cancellation. Direction entropy weights votes by similarity. Coherence also accounts for displacement length.

10. **Motion clusters (`labels`)**. Treat active patches as graph nodes. Connect immediate horizontal, vertical, or diagonal neighbors when the Euclidean distance between their residual vectors is at most 1.1 patches. Keep connected components containing at least three nodes. Zero denotes an ungrouped patch. Positive IDs are local to the pair. Chains of neighbors can merge different objects.

11. **Score comparisons**. Compare direction entropy and coherence separately to avoid penalizing directional spread twice. Treat all thresholds as initial hypotheses.

| Score | Formula |
|---|---|
| `coherence_score` | S × Coh |
| `entropy_score` | S × (1 − Hdir) |
| `cluster_score` | S × 1[labels > 0] |
| `importance` | S × Coh × (1 − Hmatch) |
| `cluster_importance` | importance × 1[labels > 0] |

## Evaluate the pilot

Compute Farnebäck optical flow between the two RGB end frames. Within each 16 × 16 patch, take the median of each flow component and divide by 16 to convert pixels to patches. Subtract the componentwise median across all patches. The remaining vector length is `proxy`. This evaluation signal never enters the scores. It shares the RGB inputs and global translation assumption with the JEPA estimate, so both methods can fail together.

- **Compare equal budgets.** Each `<method>_top26` column reports mean proxy motion at the 26 highest-scoring positions out of 256. If a tie crosses the cutoff, split the remaining selection weight equally among tied positions. This avoids favoring the upper-left corner. When all scores are zero, the result equals the full-image `proxy_mean`.
- **Measure the gain.** Compute `gain_over_change = importance_top26 − change_top26` in patches. A positive value means the combined score selected regions with greater relative RGB motion. Compare `strength_top26` with `coherence_score_top26`, `entropy_score_top26`, and `cluster_score_top26` to evaluate each addition. Compare `importance_top26` with `coherence_score_top26` to isolate the contribution of match entropy.
- **Review individual videos.** The pair table also reports `valid_fraction`, `active_fraction`, `global_ok`, `regions`, `shift_x`, `shift_y`, and `importance_mean`. The summary averages pairs within each video, so `global_ok` becomes a pass rate. The terminal reports overall gain with equal weight per video. Check the sign and failure cases for each video because adjacent pairs are correlated.
- **Inspect difficult cases.** Look for hands and objects moving together, rapid camera rotation, stationary hands, and disappearing objects. High scores during stillness or near-zero `active_fraction` warrant checking patch matches and translation compensation.

The pilot evaluates relative motion localization. It cannot establish hand–object separation, action causality, or long-term prediction gains. To test memory value next, hold the current observation, action, and token budget fixed and compare future prediction errors using selected history versus control history.
