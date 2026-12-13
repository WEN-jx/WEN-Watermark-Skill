# WEN-Watermark-Skill

Antigravity skill and generalized engineering toolkit for batch updating OSD timestamps/dates on CCTV pipe inspection videos, generating separated `RT`/`DT` motion-frame visual audit sheets, verifying cross-watermark date consistency, and building clean renamed delivery folders.

## Repository Layout

```text
WEN-Watermark-Skill/
├── README.md
└── skills/
    └── pipe-cctv-watermark/
        ├── SKILL.md
        ├── references/
        │   ├── date_map.example.csv
        │   └── workflow_playbook.md
        └── scripts/
            ├── batch_process_v2_clean.py      # Clean V3 watermark update engine
            ├── batch_process_v2_dev.py        # Fallback conservative engine (88eaddd baseline)
            ├── dt_standard_glyphs.npz         # Standard 0..9 cleaned DT glyph pack
            ├── stage2_audit_sheets.py         # Separate RT/DT motion-frame audit sheet generator
            ├── verify_rt_dt_sheets.py         # Automated RT vs DT correspondence verifier
            ├── finalize_renamed_delivery.py   # Atomic renamed delivery folder builder + verifier
            └── tests/
                └── test_clean_v3.py           # Offline & invariant unit tests
```

## Quick Start

### 1. Install Skill Globally (Antigravity)

Copy `skills/pipe-cctv-watermark/` into `~/.gemini/config/skills/pipe-cctv-watermark/` (on Windows: `%USERPROFILE%\.gemini\config\skills\pipe-cctv-watermark\`).

### 2. Run Unit Tests

```bash
python skills/pipe-cctv-watermark/scripts/tests/test_clean_v3.py
```

### 3. Pipeline Commands

1. **Batch Watermark Update**:
   ```bash
   python skills/pipe-cctv-watermark/scripts/batch_process_v2_clean.py -i "<INPUT_DIR>" --date-map date_map.csv -w 4
   ```
2. **Generate Audit Contact Sheets (RT & DT Separate)**:
   ```bash
   python skills/pipe-cctv-watermark/scripts/stage2_audit_sheets.py --src-root "<INPUT_DIR>" --out-root "<SHEETS_DIR>"
   ```
3. **Verify RT vs DT Consistency**:
   ```bash
   python skills/pipe-cctv-watermark/scripts/verify_rt_dt_sheets.py --sheet-root "<SHEETS_DIR>" --out-dir "<AUDIT_OUT>"
   ```
4. **Build Clean Renamed Delivery Folder**:
   ```bash
   python skills/pipe-cctv-watermark/scripts/finalize_renamed_delivery.py --src-root "<INPUT_DIR>" --dst-root "<DELIVERY_DIR>" --date-fmt YYYYMM
   ```

## Requirements

- Python 3.10+
- `opencv-python`, `numpy`, `pillow`
- `ffmpeg` on `PATH` (supports AMD `h264_amf`, NVIDIA `h264_nvenc`, Intel `h264_qsv`, or CPU `libx264`)
