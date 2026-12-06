# Handoff: 360-video → people-free 3DGS walkthrough (Toyosato pipeline)

Living document. It is written so that a **fresh session** can apply this pipeline to another site captured the same way, for example 旧鎌掛小学校 (Insta360 ONE X2 video plus some photos). Read it together with:

- `docs/INSV_NOTES.md`: the verified details of the ONE X2 file format, lens model and rig convention.
- `sites/<site>/DECISIONS.md`: why things are done this way at that site, with measurements.
- `sites/<site>/PROGRESS.md`: a chronological log per site.
- `sites/toyosato/PLAN.md`: goals and milestones for Toyosato.

One repo, one copy of the code; each site has `sites/<site>/` (site.env, docs, data_inventory, viewer/site.json). `env.sh` picks the site from `$SITE` or `.site` (`scripts/site.sh NAME`).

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
- **Scratch space.** Home is tiny, so everything big goes to `$DATA` (a large local disk, set in `local.env`): the site's workspace `T=$DATA/$SITE`, shared tools in `$ENVD=$DATA/env`. Source `env.sh` first; it picks the site and sets up the venv in `$ENVD/venv`, the uv cache and thread variables.
- **Google Drive.** Use the site's rclone remote `$GD` (`gd:` for Toyosato, `gk:` for Kaigake; root = the site's Drive folder). Raw inputs are read-only. Working outputs go to `gd:work/`.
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

## 2. Pipeline (scripts in `scripts/`, Colab jobs in `colab/`)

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

- **Workspace.** `$DATA` (set in `local.env`) is local to each machine. Home (`~`, NFS) is shared by all ws machines but tiny.
- **Python venv** (uv, Python 3.12) in `$T/venv`. Install pycolmap 4.2.1, opencv-python(-headless) 5.1, torch 2.15 + torchvision 0.29 from the CPU index, ultralytics 8.4, open-clip-torch 4.2, telemetry-parser 0.4, scipy, matplotlib, pillow, imageio and av (PyAV 19).
  - Prefix pip/uv installs with `systemd-run` limits, because builds spawn many threads.
- **Models** in `$ENVD/models`:
  - `yolo11l-seg.pt`, from the ultralytics assets release v8.3.0;
  - `vocab_tree_faiss_flickr100K_words256K.bin`, from the COLMAP 3.11.1 release assets;
  - the open_clip cache, filled on first use.
- **Tools.**
  - ffmpeg and node 26 are system binaries (`/usr/bin`).
  - rclone is a static binary in `$ENVD/tools`.
  - The SPZ converter is `$ENVD/tools/spz`. Recreate it with `npm init -y && npm i @sparkjsdev/spark@2.4.0 three@0.180.0`, set `"type": "module"`, and copy `ply2spz.mjs` from `viewer/tools/` in the repo.
- **Accounts and credentials** live in `~` and are already shared:
  - Colab CLI: `colab`, `agy` in `~/.local/bin`; ADC files in `~/colab_<account>/adc.json` (one per account); session state in `~/.config/colab-cli/sessions_<acct>.json`.
  - rclone config: `~/.config/rclone/rclone.conf`. Remote `gd` has `root_folder_id` set to the Toyosato folder. For another site, add a new remote with the same token and that site's folder id. Do not edit `gd`.
- **Colab → ws transfers.** The key `$XFER_KEY` is allowed (in `~/.ssh/authorized_keys`, shared over NFS) only as `rrsync -no-del $XFER` (`$DATA/xfer`).
  - On any ws machine it therefore writes into that machine's own `$XFER`. Create that directory on the new machine.
  - Private settings (paths with the user id, the workstation address `WS_SSH`, Colab account names, the xfer key path) live in the gitignored `local.env` (template: `local.env.example`). `scripts/colab_launch.sh` ships `WS_SSH` to the VM as `vm.env`, and the job scripts rsync to `$WS_SSH`.
- **Publishing.** The GitHub backup is one branch (`main`) for all sites. Run `scripts/install_hooks.sh` once per clone: the hooks run `scripts/privacy_check.sh` against a pattern file kept outside the repo. `\b` in GNU grep does not fire next to CJK characters, so write patterns as `(^|[^a-z0-9_])word([^a-z0-9_]|$)`.
- **Sites take turns** (one working tree): finish or park one site's jobs before switching with `scripts/site.sh`. All sites spend CU from the same accounts.

## 3. Site-specific inputs (these change per site)

- The list of segments and their content (`docs/coverage_index.md`), plus segments to exclude. For Toyosato, segment 092 was off campus.
- Frame rate per segment. Toyosato's 087 and 088 were 25 fps rather than 29.97.
- Scope: cover everything that was captured, not only the areas the user named.
- Scale and gravity references, such as corridor lengths from public sources (`docs/reference.md`).

## 3b. Kaigake (second site): what differed from Toyosato

- **Input.** One take, `VID_20260628_120306_{00,10}_371.insv`: **24 fps**, 459 s, GOP 12 (Toyosato: 29.97/25 fps, GOP 16).
  Same camera and factory calibration as Toyosato. All indoors, two floors linked once by a staircase (318–345 s).
  Six indoor ONE X2 panoramas (already stitched equirects, 6080×3040) of two 2F rooms; three outdoor ones (not used).
- **Mounting.** The camera sits on a pole on the photographer's backpack, above and behind the head, tilted about
  40–50° from the Toyosato hold. L0D looks forward and roughly level, over the back of the head. L1D looks down at the
  backpack and shoulders, and L1C sometimes catches the feet.
  - Consequences: rig +y is not world down, so use `gravity_align.py --init pca` (smallest principal axis of the camera
    path) instead of the camera-y prior. Fly-throughs and the viewer use the forward view `L0D` instead of `L1C`.
- **Photographer masks.** YOLO finds the head in L0D in 96% of frames, but finds the backpack in L1D in only 41%, and CLIP
  scores it low (median p 0.27). The Toyosato rule ("box in ≥ 50% of frames → always mask") masked 0% of L1D.
  - New `person_masks2.py --zone_cond 0.3`: always mask the pixels covered by photographer instances in ≥ 30% of the
    frames where the photographer was detected. L1D always-masked: 0 → 18%.
- **SfM without waiting for full detection.** Run CPU YOLO+CLIP on every 10th frame (1,390 images, 6 workers × 4 threads,
  about 200 s, about 7 img/s, comparable to an L4). `scripts/sfm_masks.py` then builds conservative per-view masks
  (photographer zone, nadir cone and the subsample's people), so SfM starts while Colab runs full detection.
- **SfM views and pairs.**
  - Views: L1C,L0C,L0L,L0R,L0D,L1L,L1R,L1U (L1D is the backpack, L0U points straight up).
  - Retrieval: a single take has no cross-segment links, and revisits compete with temporal neighbours in the
    vocab-tree top-k. `run_sfm.py --vocab_min_gap 240 --vocab_keep 6` takes 40 candidates per query, drops those less
    than 10 s apart and keeps 6. Query views are the level and side views L0D,L1U,L0L,L0R,L1L,L1R.
- **pycolmap matching runs two thread pools.** The matcher and the geometric verifier each get `num_threads`, so
  `--threads 26` gave peaks of 53 runnable threads (sampled), well past the 32 limit and close to the account monitor's
  kill threshold. `run_sfm.py --match_threads` (default `threads // 2`) caps matching; extraction, retrieval and mapping
  use one pool. Restarting the match step skips pairs already in the database.
- **Faster view rendering.** `render_views.py --chunk i/n` seeks to the chunk's keyframe and pairs the two lenses by pts.
  Its output is bit-identical to decoding from the start. Six chunks with `--dec_threads 2 --cv_threads 1` render
  13,860 views in about 5 min. Keep systemd `TasksMax` ≥ 200: at 120, PyAV thread creation failed with EAGAIN.
- **Colab.** L4 was often unavailable on both accounts. For detection, T4 is better per CU (measured 7–8 img/s at 1.24 CU/h; Toyosato L4: 6.7 img/s at 2.33 CU/h)
  A second concurrent session on one account was refused,
  so run the view groups one after another on the same VM.
- **Drive.** rclone's shared client_id can hit a project-wide 403 `rateLimitExceeded`. Upload big files with
  `rclone copyto` and `--tpslimit` (it retries) rather than streaming `rcat`. Colab jobs fall back to rsync-pulling from
  the workstation's xfer directory.


- **A weakly linked room was misplaced by the global mapper; fix it locally, not globally.** The start classroom
  (0–16.5 s) joins the rest only through a doorway, with few observations at 19.5–21 s. GLOMAP's global positioning
  put it in the wrong place: the walking speed over 16.5–20 s came out 5× the median (`sfm_checks.py`, speed.png).
  - What did NOT work: adding exhaustive pairs across the weak link (8–26 s, 95k pairs) and re-running global mapping.
    The link was fixed, but the new solve broke elsewhere (a 48× jump at 99 s and a 3× scale change after 262 s).
    Global positioning is not stable under small changes of the view graph on this capture.
  - What worked: `scripts/reregister_frames.py DB IMAGES MODEL OUT --frames 0-484`. It deregisters the misplaced
    frames and continues incremental mapping with `fix_existing_frames`, so only those frames are re-registered and
    refined. 60 rig frames took 13 min; all other poses stay identical. Result: 0 speed jumps.
  - Run `sfm_checks.py` on every model. A registered-frames count of 100% says nothing about such errors.
- **Steps must scale with the number of images.** A 3000-step smoke run on all 13,860 images gave fog (PSNR 14.6):
  each image was seen 0.2 times, so the Gaussians were still the initial dots. Smoke-test on a subset of frames
  (`TOYO_ONLY`), and size the full run by passes per image (Toyosato M0: 40k steps for 4,730 images, about 8.5 passes).
- **Colab VM layout** (`scripts/colab_launch.sh`): code in `/content/code` (with `sites/$SITE`), `/content/rclone.conf`,
  `/content/xfer_key`; `vm.env` exports `SITE`, `GD`, `WS_SSH`. Data and results dirs are named per job.

- **Viewer and publishing.** One viewer (`viewer/`) for all sites. Site texts (title, about line, scene names per
  language) are `sites/<site>/viewer/site.json`, loaded next to `scenes.json`; `scripts/pages_deploy.sh` copies it into
  the deploy folder if missing.
  - `scripts/kai_post.sh RUN` does everything after training on the workstation: install the SOG parts from the VM
    (or make SPZ parts here), viewer metadata, `scenes.json` with `parts` and `bytes`.
  - Check the page on a Colab VM (`colab/kai_viewer_check.sh`), not on the workstation CPU.
  - Publish with `scripts/pages_deploy.sh` (settings in `local.env`). Publish only after the privacy audit
    (`colab/kai_audit.sh`) passes and the user has approved.

- **Look-alike rooms break the global SfM even when every check passes.** Four similar classrooms along one corridor
  overlapped in the global model. Some of them also had verified pairs with 2F classrooms. Speed and height checks
  were clean; the user saw it in the top-down path.
  - Detect: plot top-down, per time window, the points whose whole track lies in that window
    (`roomplot`-style; overlapping rectangles = aliasing).
  - Fix: in a copy of the database, delete `two_view_geometries` rows between different rooms (and between them and
    later segments) when `|dt| > 8 s`. Keep same-room, corridor-to-corridor and doorway pairs. Then run
    `reregister_frames.py` on the affected frames with the rest fixed (397 frames took 57 min: every global BA over
    the full model costs about 10 min).
  - Also check `SELECT prior_focal_length FROM cameras`. Here it is 0, so all pairs were verified with a fundamental
    matrix (config 3), which degenerates on planar views. The other site's `reverify_calibrated.py` fixes it.
- **Do not continue a converged MCMC run with the default schedule.** The means LR (and the MCMC noise, which scales
  with it) restarts at 100× its final value. Holdout PSNR of the unchanged part fell from 24.6 to 18.8 in 5k steps.
  A re-posed part needs as many passes as a new run anyway, so after a pose fix that touches a large share of the
  images, train from scratch.
- **Air clearing** (`TOYO_AIR_R_M`, `TOYO_AIR_DOWN_M` in the trainer): the photographer is masked in every frame, so
  floaters grow around the camera path and in the body column below it, exactly where a viewer flies. Every 200
  steps, splats there are made transparent and MCMC relocates them. Set the column depth below the lowest camera
  height above the floor (here p10 = 1.31 m → 1.0 m).
- **Excluding a whole room is too coarse** for a person who must not appear. Triangulate the person and mask a small
  box fail-closed in all views of the time range (`scripts/box_masks.py`), then drop the splats inside the box.

- **Densified frames (v4) without a new SfM.** `scripts/select_spatial.py` picks frames evenly in space (every 0.1 m of
  path or 8° of rotation, the sharpest frame mid-bin). `scripts/localize_frames.py` localizes them against the fixed
  model: SIFT per view, matched to the same view of ±2 registered neighbours, then
  `estimate_and_refine_generalized_absolute_pose` for the whole rig (self-test: median 0.4 mm, max 0.06°).
  `scripts/add_localized.py` appends them (skipping frames within 12 of a holdout frame). 1,386 → 5,229 frames.
  Read the database through read-only sqlite in workers: pycolmap's `Database.open` fails under concurrency.
- **Spirula (final trainer, run s4).** `colab/kai_chain.sh TRAINER=spirula` (full resolution, `--mask-mode ignore`,
  `--background-transparency-suppression random`, no skybox indoors).
  - Size by passes: one step uses views/800 images, so 800 steps = one pass. 4000 steps (5 passes) at 52k views took
    2 h 14 min on an L4; holdout gains in the last 500 steps were 0.2 dB. Cap 3M.
  - Resumable: `--steps-per-save 500`; a loop syncs `outputs/run` (the checkpoint is `run.tar`) to Drive every 5 min,
    and a restart passes `--resume`. The Spirula binary is cached on Drive (the build takes 20–30 min).
  - Spirula keeps its built-in viewer alive after training by default: pass `--disable-viewer 1 --keep-viewer-alive 0`
    (the flag needs a value; a bare `--disable-viewer` makes it exit at once). `colab/kai_spguard.py` stops a lingering
    process anyway.
  - With a skybox, use `--background-transparency-suppression none`, or the sky never trains (found by the other site).
  - `colab/kai_midcheck_ply.sh` scores every checkpoint PLY on a fifth of the holdout during training.
- **Colab reclaims sessions with no kernel activity after about 20–30 min**, even while a detached job runs. Two L4s
  were lost that way after monitoring switched to a status file pushed by rsync. Run `scripts/kai_watch.sh SESSION RUN`
  as its own systemd unit: one short exec every 5 min that reads the real status. The workstation's restricted rsync
  allows one transfer at a time, so concurrent pushes from the VM must retry.
- **Viewer files are SOG, made on the VM's GPU.** `colab/kai_sog.sh` runs `scripts/kai_scene_parts.sh` (scene coords,
  staff box exclusion, `OUT_SCALE` 0.95, k-d split at 1M) and `splat-transform -w --sog-version 2`. Spark 2.4 parses
  only SOG v1/v2; splat-transform ≥ 3.13 writes v3 by default, which renders as long streaks. `kai_post.sh` installs the
  SOG parts and falls back to SPZ made on the workstation.
- **No rendering on the workstations** (user rule). Viewer checks run on the VM: `colab/kai_viewer_check.sh` (headless
  Chromium with ANGLE on Vulkan gets the L4; screenshots along the route plus console errors).
- **Output scale.** A satellite image with a scale bar showed the reconstruction about 5% too large; `OUT_SCALE=0.95`
  is applied in post-processing only (viewer speed and eye height).
- **Published:** https://kaigake-3dgs.pages.dev (s4 only). Redeploy with `VIEWER=$T/deploy scripts/pages_deploy.sh`
  from a folder that holds only public scenes.

### Privacy exclusions at Kaigake (people and a room)
- **People: a verified allowlist, not a classifier threshold.** At a site with few visitors, most YOLO hits (conf 0.2)
  are furniture, bags, tarps, plush toys, standees and posters, and the CLIP real-vs-drawn scores call photographic
  objects "real" (≈1.0). No threshold on CLIP (v1/v2/v3 prompts, B-32 or L-14) or YOLO confidence separates them
  from the true cases (a poster scored 0.89 conf, a real reflection 0.56).
  The workflow that worked:
  1. Ask the user which real people appear. Here: the photographer, the photographer's reflections, and one staff member.
  2. `scripts/review_people.py ROOT OUT --tracks --chrono` builds one tile per track of non-zone detections (505 tracks, 8 sheets).
  3. Write the true events to `data_inventory/people_allow.json` (views, frame range, optional box, optional
     `max_nadir_deg` for the photographer's own feet near the rig's down axis).
  4. Compose with `person_masks2.py --mode compose --zone_cond 0.3 --allow data_inventory/people_allow.json`.
     Zone instances (the photographer's head and backpack) are always masked. Outside the zone, only allowlisted
     events are masked.
  Missing a faint reflection leaves a small ghost. Masking a standee in most of its frames deletes it from the model,
  which is what the user complained about.
- **A room in use (the staff room) is not modelled at all.** `scripts/room_exclude.py`:
  1. `probe` builds the corridor frame and suggests the wall offset.
  2. `make` defines the room box.
  3. `masks` writes fail-closed exclusion masks: the whole box footprint, in every image that observes an SfM point
     inside the box, plus neighbours. Compose takes them with `--extra DIR`.
  4. `points` drops the initial points inside the box.
  5. `ply` drops the trained Gaussians inside the box.
  The guarantee comes from the masks, not from step 5: Gaussians on the glass plane can carry the interior's colours.
  Before sharing anything near the room, check renders from training poses and from novel views straight through the glass.

### Kaigake: what lives where (restore after /tmp is cleared)
`$T` is tmpfs and gets cleared. Everything needed to continue is on Drive or regenerated by `scripts/kai_restore.sh STAGE...`
(full restore: `tools state sfm views train out site`). `scripts/kai_backup.sh` re-uploads the bundles that exist only in
`$T` (run it after changing the SfM model, detections, room boxes or site files).

| What | On Drive (`gk:work/kai/`) | Restore stage |
|---|---|---|
| Final SfM model `sfm/rereg2/sparse` + database `sfm/database_noalias.db` + `align3/final.json` | `state/sfm_final.tar.zst` (5.8 GB) | `sfm` |
| Detections `views*/inst`, `train_v2` (base for `add_localized.py`), `loc_add*.json`, `frames_add*.json`, `sel/`, `room/` (staff box and masks), `review/accepted.json`, `post_s4/`, site `lib/` and `scenes.json` | `state/kai_state.tar.zst` (58 MB) | `state` |
| View images (13,860 + 38,430 added) | `views_L0.tar`, `views_L1.tar`, `kai_views_add_all.tar` | `views` |
| s4 training input | `train_v4/` | `train` |
| s4 results: `spirula.ply`, `prune/pruned_2.0.ply` + `importance.pt`, `sog/`, eval, stills, fly-throughs | `out_s4/` | `out` (without the big PLYs) |
| s4 resumable checkpoint (`run.tar`) | `out_s4/sp_run/` | read by `kai_chain.sh` directly |
| v3 (previous model): `prune/pruned_2.0.ply`, privacy `audit/`, fly-throughs | `out_v3/` | — |
| Spirula binary, gsplat JIT cache | `spirula_build.tar`, `../env/torch_ext_gsplat_sm89.tgz` | read by the Colab chain |
| Python venv, rclone, wrangler, spz, vocab tree | — (network) | `tools` |
| Raw videos and photos | Drive root (read-only) | `raw` |
| Logs | — (selected ones in the gitignored `local/logs_kai/`; the Drive folder is shared) | — |

Deleted on 2026-12-03 (in the Drive trash): the smoke, subset and v1 runs except their small stats; v3 checkpoints,
renders and raw PLY; s4 `ckpts/` (gsplat conversion), `pruned_4.0.ply` and `sp_run/run.ply` (identical to `spirula.ply`).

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
