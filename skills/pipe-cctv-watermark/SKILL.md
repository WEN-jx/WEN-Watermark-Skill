---
name: pipe-cctv-watermark
description: >-
  End-to-end pipeline for batch updating year/date watermarks on CCTV pipe
  inspection videos (TR top-right timestamp and optional DT mid-screen date),
  generating RT/DT motion-frame visual audit sheets, empirically verifying RT/DT
  date consistency, and packaging a renamed standalone delivery folder. Use when
  modifying OSD dates on pipe/CCTV video datasets, generating contact sheets for
  human review, or building a clean renamed deliverable directory.
---

# Pipe CCTV Watermark & Date Delivery Suite

End-to-end four-stage engineering runbook for large-scale CCTV pipeline inspection video date updates without touching original source files.

## Core Principles

1. **Preserve Originals**: Never overwrite raw source videos in place unless explicitly requested. Output processed videos to `<dir>/已修改/` or a separate root directory, and isolate any unreadable or failed-verification clips to `处理失败/`.
2. **Engine Selection**:
   - Primary clean engine: [batch_process_v2_clean.py](./scripts/batch_process_v2_clean.py) paired with [dt_standard_glyphs.npz](./scripts/dt_standard_glyphs.npz).
   - Fallback conservative engine (`88eaddd` baseline): [batch_process_v2_dev.py](./scripts/batch_process_v2_dev.py) for difficult noisy-background single clips if needed.
3. **Zero-Leak Validation**: Rely on screen OCR + multi-frame voting (not filename dates alone), verify calendar validity, and verify post-encode resolution, frame count, and digit dominance before atomic rename.

## Workflow Stages

### Stage 1: Batch Watermark Date Update

Prepare a UTF-8 `date_map.csv` (`old_date,new_date` columns, see [date_map.example.csv](./references/date_map.example.csv)), then run:

```powershell
python ./scripts/batch_process_v2_clean.py -i "<INPUT_DIR>" --date-map "<DATE_MAP_CSV>" -w 4
```

- Do **not** pass `--only-mid-date` when processing mixed datasets that include TR-only videos (without mid-screen DT).
- For mixed-date folders, let the engine read actual screen dates and resolve per-video date mapping automatically.
- To verify already generated videos without re-encoding, run with `--verify-only`.

### Stage 2: Motion-Frame Audit Sheets (`RT` & `DT` Separated)

Generate human-reviewable PNG contact sheets from modified videos only (sampling 14 frames inside `15%~85%` to pick crisp, moving pipe frames):

```powershell
python ./scripts/stage2_audit_sheets.py --src-root "<SRC_ROOT>" --out-root "<AUDIT_SHEETS_DIR>"
```

- Renders **RT** (`YYYY-MM-DD HH:MM:SS`) and **DT** (`检测日期：YYYY-MM-DD`) into **separate** vertical contact sheets (up to 50 tiles per PNG, non-overlapping `#001` badges at bottom-right).
- Outputs `00_sheet_mapping.csv` mapping every sequence number back to its exact file path.

### Stage 3: Pixel-Level RT vs DT Verification

Verify that all paired `RT` and `DT` timestamps in the contact sheets match and all `RT`-only videos show target year digits:

```powershell
python ./scripts/verify_rt_dt_sheets.py --sheet-root "<AUDIT_SHEETS_DIR>" --out-dir "<AUDIT_CHECK_DIR>"
```

- Uses template correlation (`cv2.TM_CCOEFF_NORMED`) calibrated directly from verified clean tiles in the sheets (avoiding font/centering drift across `0`/`1`/`3`/`6`).
- Emits `audit_rt_dt.csv` plus side-by-side PNG collages of any low-confidence or glare-obscured items for quick visual or clean-frame video confirmation.

### Stage 4: Clean Delivery Folder & Filename Date Suffix Update

Build a standalone clean delivery directory `<DST_ROOT>` containing non-video reports unchanged and replacing original videos with verified modified MP4s renamed according to on-screen month/date:

```powershell
python ./scripts/finalize_renamed_delivery.py --src-root "<SRC_ROOT>" --dst-root "<DST_ROOT>" --audit-csv "<AUDIT_CSV>" --date-fmt YYYYMM
```

- Excludes `处理失败` and eliminates intermediate `已修改` subfolders so the deliverable mirrors the original directory tree cleanly.
- Performs atomic `.tmp_copy` + `os.replace`, checks zero filename collisions, verifies exact byte parity against all source modified MP4s, and spot-checks rendered video frames.

## Reference Playbook

Read [workflow_playbook.md](./references/workflow_playbook.md) for detailed troubleshooting on digit glyph quality, GPU (`h264_amf`) vs CPU encoding, glare occlusion probing, and date-gate rules.
