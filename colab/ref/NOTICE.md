# Third-party code: gsplat examples

The files in this folder are vendored from the examples of **gsplat v1.5.3**
(https://github.com/nerfstudio-project/gsplat), licensed under the Apache License 2.0 (`LICENSE` in this folder).
Copyright the gsplat authors.

Changes made here:
- `datasets/colmap.py` is replaced by a parser for this project's `scene.json` (rig views, masks, `TOYO_*` env options).
- `simple_trainer.py`: an optional per-gaussian scale clamp (`TOYO_MAX_SCALE_M`), applied after each optimizer step.
- `gsplat_viewer.py`, `nerfview.py` and `viser.py` are small stubs, so that training runs without the interactive viewer.
- The other files are unchanged.
