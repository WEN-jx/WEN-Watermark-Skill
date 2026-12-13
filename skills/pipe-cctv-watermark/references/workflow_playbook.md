# CCTV Pipe Watermark & Delivery Playbook

## 1. Engine Architecture (`batch_process_v2_clean.py`)

- **Top-Right OSD (`TR`)**: Handles `YYYY-MM-DD HH:MM:SS` with adaptive contrast polarity detection (`HIGH`, `MEDIUM`, `LOW`, `POLARITY_CONFLICT`, `INVALID`) and supports skipping already-converted `2026` clips cleanly.
- **Mid-Screen Date (`DT`)**: Uses pre-cleaned `0..9` white-core (`wa`) + black-border (`ba`) glyph templates (`dt_standard_glyphs.npz`) with enclosed interior hole zeroing (`wa + ba <= 1.0`) and strict boundary guards (`E1_GuardOnly`) so background pipe walls never get darkened or speckled.
- **Per-Frame Presence Guard**: Skips drawing on rare flicker frames where OSD is absent.
- **Date Gate**: Validates calendar dates (e.g., rejects `0229` on non-leap years, `1131`, invalid month `14`) before committing pixel changes.

## 2. Why Motion-Frame Contact Sheets Work

- Sampling 14 frames strictly within `[15%, 85%]` avoids intro/outro title cards and static black/overexposed segments.
- Selecting frames by `0.60 * normalized_motion_diff + 0.40 * normalized_laplacian_sharpness` surfaces moving pipe inspection frames where watermark contrast and artifact checks are immediately legible to human reviewers.
- Separating `RT` sheets and `DT` sheets (max 50 tiles/PNG, non-overlapping `#001` badge padding on the right) prevents cognitive overload during final QC.

## 3. Resolving OCR False Positives on Contact Sheets

When automating `RT == DT` checks on contact sheets:
1. Do not mix glyph packs whose cell padding/baseline centers differ (`0/1/3/4` vs `6/8/9` shifts cause false `3->8` or `0->6/9` confusion).
2. Calibrate empirical median `0..9` templates directly from a handful of visually verified sheet tiles at the exact sheet scale (`cv2.TM_CCOEFF_NORMED` with coherent joint shift + `+-1px` jitter).
3. Whenever pipe specular glare or water droplets lower correlation below `0.55`, confirm directly against clean multi-frame samples from the actual `.mp4` rather than trusting a single-frame crop.

## 4. Clean Delivery Packaging

- Never mix raw original videos (`YYYY=2022/2023`) with processed `2026` videos.
- Always check filename collisions **before** copying or stripping day digits (`_YYYYMMDD.mp4` -> `_YYYYMM.mp4`).
- Copy atomically (`*.tmp_copy` -> `os.replace`), exclude `处理失败` and intermediate `已修改` folders, verify exact byte parity with the source `已修改` corpus, and perform a stratified spot check reading actual video frames inside the final output directory.
