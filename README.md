# insta360-3dgs-reconstruction

People-free 3D Gaussian Splatting walk-throughs of old Japanese school buildings, reconstructed from Insta360 ONE X2
360° video (raw dual-fisheye `.insv`, no Insta360 SDK) and viewed in the browser with three.js + Spark (SPZ).

Sites (one copy of the code, a folder per site): `sites/toyosato` (豊郷小学校旧校舎群), `sites/kaigake`
(しゃくなげ学校（旧鎌掛小学校）). Pick one with `scripts/site.sh NAME` (or `SITE=NAME`); `env.sh` loads its settings.

- Method, pitfalls and setup: `docs/HANDOFF.md`
- ONE X2 file format, lens model and rig convention: `docs/INSV_NOTES.md`
- Site log and decisions: `sites/<site>/PROGRESS.md`, `sites/<site>/DECISIONS.md`

Pipeline: frame selection → virtual pinhole rig (10 views per frame from the factory calibration) → person masks
(YOLO11-seg + CLIP re-scoring + photographer zone) → pycolmap/GLOMAP SfM with a rig → gsplat MCMC training on Colab →
floater pruning → SPZ + viewer.

Machine-specific and private settings are kept out of the repo: copy `local.env.example` to `local.env` (gitignored).
Run `scripts/install_hooks.sh` once per clone; the hooks run `scripts/privacy_check.sh` before every commit and push.

## License

GPL-3.0 (`LICENSE.md`). The vendored gsplat example code in `colab/ref/` keeps its Apache-2.0 license (`colab/ref/LICENSE`,
`colab/ref/NOTICE.md`); Apache-2.0 code can be combined with GPL-3.0 code.
