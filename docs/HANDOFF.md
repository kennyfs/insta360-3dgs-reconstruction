# Handoff: 360-video → people-free 3DGS walkthrough (Toyosato pipeline)

Living document. It is written so that a **fresh session** can apply this pipeline to another site captured the same way, for example 旧鎌掛小学校 (Insta360 ONE X2 video plus some photos). Read it together with:

- `docs/INSV_NOTES.md`: the verified details of the ONE X2 file format, lens model and rig convention.
- `DECISIONS.md`: why things are done this way, with measurements.
- `PROGRESS.md`: a chronological log.
- `PLAN.md`: goals and milestones for Toyosato.

Status markers: ✅ verified in the Toyosato run, 🟡 implemented but not yet validated end to end, ⏳ planned.

---

## 1. Environment and hard rules

The user's CLAUDE.md is the authority. The summary below covers the rules that actually bit us.

- **University CPU workstations** have no GPU and a hard limit on runnable threads. About 64 runnable threads gets the account killed, so stay at 32 or fewer.
  - Never call `torch.set_num_threads`. Ultralytics calls it internally, so monkeypatch it before import: `torch.set_num_threads = lambda n: None`.
  - Set thread counts only through `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS`.
  - Launch heavy jobs with `systemd-run --user --scope -p CPUQuota=2600% -p TasksMax=200 ...` and stop them with `systemctl --user stop run-*.scope`.
  - ffmpeg spawns many threads by default (we saw 78–121). Cap every stage: per-input `-threads 2`, `scale=...:threads=1`, `-filter_threads 2 -filter_complex_threads 2`, and an output `-threads 1`. ✅
  - Measure runnable threads with `grep -l 'State:.R' /proc/PID/task/*/status | wc -l`.
- **Scratch space.** Home is tiny, so everything big goes to `T=/tmp/$USER/toyosato` (tmpfs on the workstation). Source `~/toyosato/env.sh` first; it sets up the venv in `$T/venv`, the uv cache and thread variables.
- **Google Drive.** Use rclone remote `gd:` (root = the project folder). Raw inputs are read-only. Working outputs go to `gd:work/`.
- **colab CLI session state is shared across accounts by default and gets pruned.** `~/.config/colab-cli/sessions.json` is one file for both accounts, and on every sync the CLI deletes local sessions that the *current* account's server does not list. A `new` attempt on account `main` therefore deleted A's running training session, even though the VM kept training. `scripts/colabw` now passes `--config ~/.config/colab-cli/sessions_<acct>.json`. To recover a lost entry, write `{"NAME": {"name": "NAME", "token": "", "url": "", "endpoint": "<endpoint from colab sessions>", "token_expires_at": null, "variant": "GPU", "accelerator": "L4", "machine_shape": "STANDARD"}}` into that file; the CLI refreshes the token and URL from the server.
- **Colab sessions are reclaimed after about 30 min idle**: a job ended, nothing ran, and the session was gone with a 404. Chain jobs, or accept the cost of re-creating sessions. L4 availability fluctuates. `scripts/colab_get_gpu.sh` retries every few minutes, never spending more than about 60 s per attempt, and launches the job when a session comes up. `scripts/colab_launch.sh` uploads the credentials and code, then starts a job.
- **Colab.** Use the `colab` CLI through `scripts/colabw` (account `A` by default, `COLAB_ACCOUNT=<account B>` for the other).
  - `colabw new -s NAME --gpu L4` gives up after about 50 s; the user's rule is to give up within about 60 s if no accelerator is available.
  - `exec` dies after 30 s without output. Run long jobs as `nohup bash script.sh &` launched from a tiny Python `subprocess.Popen`, then poll the log with short `exec` calls.
  - `colab upload` fails with HTTP 500 on big files. Move big data through Drive (rclone) or rsync instead.
- **Transfers.**

  | Route | Measured speed |
  |---|---|
  | the workstation → Drive | 1.5 GB in 65 s |
  | Drive → Colab | about 37 MB/s |
  | Colab → the workstation via rsync | about 11.6 MB/s |
  | Colab → Drive, single file | 1.8 MB/s (use 4 or more parallel transfers) |

  Colab reaches the workstation only through the restricted key `$XFER_KEY`. On the workstation that key is locked to `rrsync -no-del $T/xfer`, so remote paths are relative to `xfer/`. Copy the key only to Colab VMs.
- **GPU choice.** Pick by throughput per CU.
  - L4: 12 vCPU, 52 GB RAM, 23 GB VRAM, about 2.3 CU/hr. Clearly better than T4.
  - T4: 2 vCPU, 1.24 CU/hr. Its 2 vCPUs make it CPU-bound.
  - Ask the user before any long A100 or G4 run.
- **gsplat 1.5.3 with torch 2.14 (cu130, py3.13) on Colab.**
  - PyPI ships only a pure-Python wheel, so the CUDA extension is JIT-compiled on first use: about 270 s on L4.
  - Building a wheel with `pip wheel` fails because torch 2.14 headers need C++20 (`std::strong_ordering`). Patch `setup.py` to `-std=c++20` for both nvcc and cxx (see `colab/build_gsplat.sh`).
  - Cheapest path, ✅: tar `/root/.cache/torch_extensions` after the first JIT build (13 MB, sm_89) to `gd:work/env/torch_ext_gsplat_sm89.tgz`. `colab/setup_vm.sh` restores it on new L4 VMs.

## 2. Pipeline (scripts in `~/toyosato/scripts`, Colab jobs in `~/toyosato/colab`)

1. **Inventory** (`inventory.py`). Builds `data_inventory/` from the videos and photos. Lens calibration is read from the INSV trailer with telemetry-parser. ✅
2. **Proxies and contact sheets** (`make_proxies.sh`, `contact_sheets.py`). Crude equirect keyframes, used to index what each segment shows; the result is `docs/coverage_index.md`. ✅
3. **Frame selection.**
   - `frame_stats.py` records per-frame sharpness for each lens, the image difference between frames, and IMU data.
   - `select_frames.py` picks frames every 0.33 s, drops blurry frames using a rolling-median-relative sharpness, and takes a frame every 2 s when the camera is still. ✅
4. **Virtual pinhole rig** (`render_views.py`, `toyo/views.py`, `toyo/lens.py`).
   - Each frame gives 10 views: per lens, C/L/R/U/D, 90° FOV, 1440², f=720, side views 55° off-axis, together covering about 98.6% of the sphere.
   - cam_from_rig is exact by construction, so intrinsics and the rig are frozen in BA.
   - Decoding uses PyAV in lockstep. Frame i of `_00_` pairs with frame i of `_10_`. ✅
5. **Person masks** (`person_masks2.py`). 🟡
   - **detect** (GPU on Colab, about 6.7 img/s on L4): YOLO11l-seg person instances, then CLIP (ViT-B-32, laion2b) scores "real person" against "anime cutout / poster / figurine" on each crop. Results go to `inst/*.json` with boxes, p_real and polygons.
   - **compose** (CPU, about 40 img/s): builds the training mask as valid area, minus a nadir cone of 30° around rig +y (stick and hand), minus dilated real instances, minus the **photographer zone**.
   - **Pitfall 1: the site has many life-size anime standees and posters.** Plain YOLO masks them all, which removes content the user wants kept. CLIP filtering fixes most of this.
   - **Pitfall 2: CLIP scores the photographer's distorted close-up as not-real** (p ≈ 0.2–0.3). The fix is the zone rule. Any person box covering pixels in at least 30% of a view's frames defines the static zone, and any box at least 30% inside it counts as real. Pixels in at least 50% of frames are always masked; on Toyosato that is 29% of L0D, 5.6% of L0R and 2.7% of L1D.
   - **Pitfall 3: ViT-B-32 with the v1 prompts misses many real people.** Seated visitors seen from behind scored p_real 0.05–0.29, and so did the photographer's companion and shop staff.
     - Those visitors sat still for minutes, so the splat reconstructed them, which showed up as blurry visitors at the tea-hall tables in the renders.
     - In a hand-checked sample of 200 large boxes with p_real below 0.3, about 9% were real people.
     - **Fix, ✅ used for M0 v3:**
       1. Re-score every instance with `scripts/rescore_people.py` on the GPU. It adds `p_b32v2` (v2 prompts, which add people seen from behind and seated as "real" and photo prints as "fake"), `p_l14v1` and `p_l14v2` (ViT-L-14, laion2b_s32b_b82k).
       2. Store `p_max = max(p_real, p_b32v2, p_l14v2)`.
       3. Run compose with `--p_key p_max` (threshold 0.3).
     - On the labelled hard cases, real-person recall rose from 0 to 0.69, with 8% of standees masked. Across all 6631 instances that masks 183 more.
     - The remaining misses are mostly the photographer's face close-ups. They move with the camera, so they become floaters rather than static content, and pruning removes them.
     - Photo prints of real people get masked in most views and blur a little.
   - Masks for SfM are simpler. `person_masks.py` (YOLO only, CPU) is fine there, because masking a standee costs SfM nothing.
6. **SfM** (`run_sfm.py`, pycolmap 4.2.1 on CPU). 🟡
   - SIFT is limited to 4096 features and **`max_num_orientations=1`**; the default can yield about 11k features per image.
   - Extraction uses `camera_mode=PER_FOLDER`, followed by `apply_rig_config` (reference view L1C).
   - **Do not use `match_sequential` with `expand_rig_images`.** It matches all 8×8 view combinations for each frame pair, about 290k pairs and about 1 h for 508 frames, and most of those combinations look in opposite directions. Use `--pairs smart` instead: frame offsets 1..10 plus 16/32/64 within a segment, and only view pairs whose axes are at most 60° apart. That gives 16 view pairs and about 98k pairs; matching took 617 s at 24 threads.
   - Retrieval for loop closure and cross-segment links uses the vocab tree `vocab_tree_faiss_flickr100K_words256K.bin` from the COLMAP 3.11.1 release assets. Queries are every second frame of L1C, L1L, L1R, L0L and L0R, with k = 15.
   - Mapping uses `global_mapping` (GLOMAP) with every refine flag off.
   - Measured on M0 (508 frames × 8 views = 4064 images, the workstation at 24 threads):

     | Stage | Time |
     |---|---|
     | Extraction | 303 s |
     | Smart sequential matching | 617 s |
     | Vocab tree matching (1270 queries) | 569 s, of which indexing about 150 s |
     | Rotation averaging | 2 s |
     | Global positioning | 445 s |
     | Bundle adjustment, 3 iterations | 355 s |

     All three library segments ended up in a single connected component.
   - **Pitfall: scale blow-up on weakly linked parts.** Toyosato's outdoor-to-doorway stretch had about 7–9× the scale of the interior. Detect it by computing the walking speed between consecutive frames; it should be 0.3–1.5 m/s. Fix by dropping or reconstructing those frames separately (`export_scene.py --drop`).
   - **Gravity:** `scripts/gravity_align.py` takes the dominant floor/ceiling normals of the point cloud. The plain mean of camera axes was off by 6.8°, because the stick is often tilted (median per-frame tilt about 20°). Pass the result to `export_scene.py --transform` to put up along +Z.
7. **Export** (`export_scene.py`). Builds the w2c of all 10 views from the rig pose, so views not used in SfM still get poses. Writes `scene.json` and `points.npy`; holdout frames are those with `fi % 25 == 12`. 🟡
8. **Train.** 🟡
   - **Main trainer: the official gsplat `simple_trainer.py`** (v1.5.3 examples, vendored in `colab/ref/`), driven by `colab/m0_full.sh`.
     - `colab/ref/datasets/colmap.py` is a drop-in parser that reads our `scene.json` and masks. Env `TOYO_ONLY` selects a frame subset.
     - It beat our own `colab/train_gs.py` by about 1.2 dB on the same data. `train_gs.py` is kept for diagnostics: it logs scale quantiles and supports `--max_scale_m`.
     - Settings: MCMC, `--antialiased`, `--data_factor 2`, masks zero both the GT and the render.
   - **Pitfall: opacity collapse on spread-out captures.**
     - **Symptom.** Above roughly 300 frames (086+087, or all of M0), MCMC training ended as flat-colour fog: holdout PSNR about 13, and renders that are a single mean colour.
       - Every segment and every half-segment trained fine on its own.
       - It is not a pose problem. Checked by bisection, and by comparing model-pose inliers with free-E inliers on cross-segment pairs that BA never saw.
     - **Measured.** Share of gaussians with opacity below 0.005 (dead): 5% when trained on 087 alone, 22–25% for 087+088 and for 086 alone, and 98.6–99% in the collapsed runs. The share grows with how spread out the views are.
     - **Mechanism (hypothesis, consistent with the data).** The opacity and scale regularisers act on every gaussian on every step. Adam with `eps=1e-15` turns their tiny gradient into a full learning-rate step.
       - A gaussian that is rarely in view therefore gets mostly regulariser steps, and its opacity goes to 0.
       - MCMC then relocates and noises the dead ones. Its position noise is strongest on low-opacity gaussians and scales with covariance, so they also grow big, which drives memory up to about 13 GB.
     - **Fix: `--visible_adam`** (gsplat SelectiveAdam), which updates only the gaussians in view.
       - On all of M0, with the production 40k schedule, the 0.4 m clamp and `TOYO_NORM=scale`, holdout PSNR at the 7k eval was 22.4 dB with `--visible_adam` and 13.1 dB (collapsed) without it.
       - The clamp (env `TOYO_MAX_SCALE_M`, patched into `simple_trainer.py`) avoided collapse only on 7k-step schedules: 086+087 reached 20.7 dB, all of M0 17.9 dB. It is kept as a safety net.
       - The default (ADC) strategy is a working fallback: 20.1 dB at 7k on all of M0, with only 0.72M gaussians.
   - **Hypothesis, unverified: avoid metric coordinates with MCMC.**
     - gsplat's MCMC position noise is `covariance × lr_means × noise_lr`, which is not scale-invariant.
     - A metric-coordinate run (median camera radius about 8 m) gave 14.5 dB at 7k, against 13.1 for the scale-normalised run with the same settings, so this alone did not explain the collapse.
     - Training uses `TOYO_NORM=scale` anyway: translate and uniformly scale so that the median camera distance is 1, without rotating (the scene is already gravity-aligned). The transform is saved to `toyo_transform.json`.
     - `scripts/ply_unnormalize.py` maps the exported PLY back to scene coordinates (`xyz/s + c`, `log_scale − log s`); quaternions and SH are unchanged.
   - `colab/m0_post.sh` turns the official checkpoint into the `render_path.py` format and renders the fly-through MP4s and stills.
   - **Result on M0 v2.** 473 frames, 40k steps, 2M gaussians, about 45 min on L4. Holdout PSNR 26.6, SSIM 0.88, LPIPS 0.227. The user rated it "okay, but some points float in the air".
   - **One-shot job: `colab/m0_chain.sh`.** It runs new masks → train → prune → renders → push to the workstation. Copy it and change the paths for a new site.
8b. **Floater pruning** (`colab/prune_splats.py`, GPU, about 10 min for 1514 views). ✅
   - Importance of a gaussian is its blending weight summed over the unmasked pixels of one training view, maximised over every third training view. It is computed by backpropagating a constant one-channel render.
   - On M0, keeping only gaussians with importance ≥ 2 kept 43% of them and cost 0.016 dB of holdout PSNR. Threshold 1 kept 49% for −0.005 dB.
   - Ghost blobs in front of standees faded visibly. Floaters that do contribute to some training view (a black blob near a shelf, haze in a narrow corridor) stay.
8b2. **Static people: 3D voting** (`colab/person_vote.py`, run by `colab/m0_vote.sh`, about 8 min on L4 for 2270 views). ✅ used for M0 v4
   - **Problem.** Visitors who sit still for minutes survive in the splat. 2D masks cover them only in the views where the detector found them, and every view that missed them (far, small, occluded) teaches a person. Robust-loss methods (SpotLessSplats and the like) cannot help, because these people are consistent across views; see `docs/related_work.md`.
   - **Method.**
     - Vote masks come from `person_masks2.py --mode compose --vote_dir masks_vote`: 255 = clean, 128 = real person, 0 = other.
     - For each training view, render a constant 2-channel feature and backprop channel 0 × clean pixels plus channel 1 × person pixels. That gives each gaussian's weight on each pixel class.
     - **Use one vote per view (`--rule count`), not summed weights.** Summed weights let near views dominate, and since the photographer hides the floor next to the path in many near views, that voted the floor away and left dark holes.
     - Also leave out of the vote masks the instances inside the photographer zone and any box larger than 15% of the image.
     - Delete gaussians that are mostly on person pixels in at least 50% of the views that see them (minimum 3 votes).
   - **Result on M0.** 1578 gaussians deleted for −0.01 dB. Both seated visitors are gone, and the floor is intact.
   - **Possible next step (from the literature):** instead of deleting, render the voted gaussians into every view as extra masks and retrain, so that the area behind the people is supervised.
8c. **Review.**
   - `scripts/audit_people.py` runs YOLO and CLIP (v1 prompts) on rendered frames and makes a sheet of flagged crops. Blurry renders of anime posters also get flagged, so read the sheet yourself.
   - For an independent opinion, the user approved `agy -p "..." --model gemini-4-neon-medium --add-dir DIR`. Give it contact sheets and concrete questions, not your conclusions.
   - **The user's rule: blur where the camera passes through or very close to an object is expected and is not a defect.** Floaters are points or blobs hanging in free space.
9. **Viewer** (`viewer/index.html`). 🟡
   - three.js 0.180 with Spark 2.4.0, both vendored in `viewer/lib` so the viewer works offline.
   - `SparkRenderer({blurAmount: 0.3})` because training used antialiasing.
   - `scripts/make_viewer_meta.py` computes the gravity-levelling quaternion, the start pose and the capture-path waypoints.
   - PLY → SPZ conversion is done with Spark's own `transcodeSpz` under Node: `$T/tools/spz/ply2spz.mjs`. SPZ is roughly 10× smaller, which matters because the user's home link runs at about 400 KB/s.
   - Do not bake the rotation into the SPZ, because SH would not be rotated. Rotate the SplatMesh instead.
   - Verified: Spark writes SPZ v3 with flags=1 (antialiased). Positions are stored exactly as in the PLY, with no axis flip; the max error is 2e-4 at 12 fractional bits. Checked with an independent Python decoder.

## 2b. Setting up a new ws machine (what the workstation has; nothing here is on NFS except `~`)

- **Workspace.** `T=/tmp/$USER/<site>` is local to each machine. Copy `env.sh` and change `T`. Home (`~`, NFS) is shared by all ws machines but tiny.
- **Python venv** (uv, Python 3.12) in `$T/venv`. Install pycolmap 4.2.1, opencv-python(-headless) 5.1, torch 2.15 + torchvision 0.29 from the CPU index, ultralytics 8.4, open-clip-torch 4.2, telemetry-parser 0.4, scipy, matplotlib, pillow, imageio and av (PyAV 19).
  - Prefix pip/uv installs with `systemd-run` limits, because builds spawn many threads.
- **Models** in `$T/models`:
  - `yolo11l-seg.pt`, from the ultralytics assets release v8.3.0;
  - `vocab_tree_faiss_flickr100K_words256K.bin`, from the COLMAP 3.11.1 release assets;
  - the open_clip cache, filled on first use.
- **Tools.**
  - ffmpeg and node 26 are system binaries (`/usr/bin`).
  - rclone is a static binary in `$T/tools`.
  - The SPZ converter is `$T/tools/spz`. Recreate it with `npm init -y && npm i @sparkjsdev/spark@2.4.0 three@0.180.0`, set `"type": "module"`, and copy `ply2spz.mjs` from `viewer/tools/` in the repo.
- **Accounts and credentials** live in `~` and are already shared:
  - Colab CLI: `colab`, `agy` in `~/.local/bin`; ADC files in `~/colab_<account>/adc.json` (one per account); session state in `~/.config/colab-cli/sessions_<acct>.json`.
  - rclone config: `~/.config/rclone/rclone.conf`. Remote `gd` has `root_folder_id` set to the Toyosato folder. For another site, add a new remote with the same token and that site's folder id. Do not edit `gd`.
- **Colab → ws transfers.** The key `$XFER_KEY` is allowed (in `~/.ssh/authorized_keys`, shared over NFS) only as `rrsync -no-del $T/xfer`.
  - On any ws machine it therefore writes into that machine's own `$T/xfer`. Create that directory on the new machine.
  - Private settings (paths with the user id, the workstation address `WS_SSH`, Colab account names, the xfer key path) live in the gitignored `local.env` (template: `local.env.example`). `scripts/colab_launch.sh` ships `WS_SSH` to the VM as `vm.env`, and the job scripts rsync to `$WS_SSH`.
- **Publishing.** The GitHub backup has one branch per site. Run `scripts/install_hooks.sh` once per clone: the hooks run `scripts/privacy_check.sh` against a pattern file kept outside the repo. `\b` in GNU grep does not fire next to CJK characters, so write patterns as `(^|[^a-z0-9_])word([^a-z0-9_]|$)`.
- **Running two sites at once:**
  - Give the Colab sessions different name prefixes, and never stop another site's sessions.
  - Both sites spend CU from the same two accounts.
  - Clone the repo (`git clone ~/toyosato ~/<site>`) instead of editing the Toyosato working tree.

## 3. Site-specific inputs (these change per site)

- The list of segments and their content (`docs/coverage_index.md`), plus segments to exclude. For Toyosato, segment 092 was off campus.
- Frame rate per segment. Toyosato's 087 and 088 were 25 fps rather than 29.97.
- Scope: cover everything that was captured, not only the areas the user named.
- Scale and gravity references, such as corridor lengths from public sources (`docs/reference.md`).

## 4. Open issues and next steps

- Will cross-segment links come from the vocab tree alone? The fallback is CLIP or DINO retrieval, or extra pairs.
- Similar-looking floors could merge wrongly. In Toyosato, 082 and 083 are corridors on different floors. Check the result against floor heights.
  - **This happened on M1 (2026-12-01).** The 6-segment global model registered every frame with 0.83 px reprojection error and was still wrong. Vocab-tree pairs matched the west wing to the east wing and one floor to another (274 verified pairs between 082 and 083, all aliased; the true neighbours, 11 s apart, had none). Signs: a segment started 34 m from where the previous one ended; two floors 1 m apart; "walking speed" up to 5 m/s.
  - Check every model with `scripts/sfm_check.py MODEL GRAVITY_T.json OUT.png` (speed and height per segment) and against the recording times.
  - Tools: `run_sfm.py --steps map --map_segs 082 --tag B1` maps a subset of segments from the existing database; `--db` points it at a filtered copy made by `scripts/db_drop_pairs.py` (e.g. without the vocab pairs).
- **Set the focal length as known before verification.** Our databases had `prior_focal_length = 0` on every camera, so COLMAP verified every pair with a fundamental matrix (config 3/6, never 2). That is degenerate on planar views (close walls, small rooms, stair landings), and GLOMAP broke exactly there. `scripts/reverify_calibrated.py IN.db OUT.db` sets the prior and re-verifies the stored matches (5–9 min for 190k pairs). `run_sfm.py` now sets it after extraction and in the rig cameras.
- **Look-alike places within one segment** (two identical stair flights): `scripts/db_drop_far.py IN OUT SEG:FROM-TO --max_gap 300` drops pairs more than 10 s apart inside that range.
- **Cheap checks after every model:** `sfm_check.py` (speed, height per segment); a relative-speed scan (jumps > 2.5× the median); `plot_windows.py` (points coloured by time window; misplaced rooms overlap); `traj_inside.py SCENE_DIR --plot` (path inside the rooms; doorways show up as crossings and are fine).
- **`systemd-run -p TasksMax` too low deadlocks silently.** Each pycolmap process starts about 100 threads at import; four processes under TasksMax=400 hung for 46 min with empty logs and 0% CPU. Use TasksMax ≥ 2000 (it caps thread creation, not runnable threads) and give every waiter a deadline plus a log-growth check.
- Photos are not used yet. They are planned for M1 gaps.
- LOD and streaming for the full site: Spark supports `lod` and paged splats.
