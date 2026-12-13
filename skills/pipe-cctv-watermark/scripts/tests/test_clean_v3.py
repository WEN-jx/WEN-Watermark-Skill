"""Clean V3 verification tests: invariants, five-state tree, date gate, and synthetic TR/DT checks."""

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))
import batch_process_v2_clean as bp  # noqa: E402


def test_clean_code_and_params() -> None:
    src = (SCRIPTS_DIR / "batch_process_v2_clean.py").read_text(encoding="utf-8")
    for tok in ("_dt1_extract_grain", "_dt1_tile_grain", "_dt1_bg_cell", "FIX_6_DOT_FINAL", "_DT6_AG", "_DT5_SHARPEN"):
        assert tok not in src, f"Forbidden legacy patch token found: {tok}"
    assert "np.where(soft_w < 1e-4, 0.0, soft_w)" in src
    assert "np.maximum(em_f, cv2.GaussianBlur(em_f, (3, 3), 0.50))" in src
    assert "def _has_tr_2026(" in src
    assert bp._DT_W_PCT == 90
    assert bp._DT_B_PCT == 10
    assert bp._DT_EDGE_FLOOR == 0.0
    assert bp._DT_RENDER_SOFT == 0.0
    assert bp._DT_KW_GAIN == 1.02
    assert bp._DT_KB_GAIN == 1.08
    assert bp.RECON_SCHEME == "E1_GuardOnly"


def test_std_glyph_pack() -> None:
    bp._init_worker()
    z = np.load(SCRIPTS_DIR / "dt_standard_glyphs.npz")
    assert len(z.files) == 40
    for sz in ("big", "sm"):
        expected_shape = (27, 27) if sz == "big" else (20, 19)
        for d in "0123456789":
            wa, ba = z[f"wa{d}_{sz}"], z[f"ba{d}_{sz}"]
            assert wa.shape == expected_shape and ba.shape == expected_shape
            assert float((wa + ba).max()) <= 1.0 + 1e-6
        for ch in ("0", "4", "6", "8", "9"):
            wa, ba = z[f"wa{ch}_{sz}"], z[f"ba{ch}_{sz}"]
            wall = ((wa > 0.25) | (ba > 0.25)).astype(np.uint8)
            pad = np.pad(wall, 1, mode="constant", constant_values=0)
            ff = pad.copy()
            cv2.floodFill(ff, np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8), (0, 0), 2)
            holes = ff[1:-1, 1:-1] == 0
            assert np.any(holes)
            assert int(np.sum(wa[holes] > 0)) == 0 and int(np.sum(ba[holes] > 0)) == 0
    for key in ("dt_big", "dt_small"):
        assert set(bp._CTX[key]["digits"].keys()) == set("0123456789")
    assert set(bp._get_scaled_dt_pack(0.75)["digits"].keys()) == set("0123456789")


def test_tr_classify_five_state() -> None:
    fn = bp._tr_classify_five_state
    assert fn(float("nan"), 0.7, 30.0, 2.0) == "INVALID"
    assert fn(0.30, 0.30, 50.0, 2.0) == "INVALID"
    assert fn(0.75, -0.75, 25.0, 2.0) == "POLARITY_CONFLICT"
    assert fn(0.70, 0.70, 42.0, 0.4) == "HIGH"
    assert fn(0.65, 0.65, 18.0, 1.0) == "MEDIUM"
    assert fn(0.65, 0.65, 8.0, 1.5) == "LOW"


def test_date_calendar_and_gate() -> None:
    assert bp._date_calendar_ok("20240229")[0]
    assert bp._date_calendar_ok("20261119")[0]
    assert not bp._date_calendar_ok("20260229")[0]
    assert not bp._date_calendar_ok("20261131")[0]
    diffs = bp._diffs_from("20230319", "20261119")
    assert bp._validate_date_decision("20230319", "20261119", diffs)[0]
    assert not bp._validate_date_decision("20230319", "20261211", diffs)[0]


def test_low_contrast_tr_read_and_2026_skip() -> None:
    bp._init_worker()
    tr_pack = bp._CTX["tr_big"]
    digits = tr_pack["digits"]
    th, tw = tr_pack["th"], tr_pack["tw"]

    canvas = np.full((360, 640), 110.0, dtype=np.float32)
    x1, y1 = 420, 20
    for pos, ch in enumerate("20221116"):
        dx = bp._pos_dx(pos, tr_pack)
        canvas[y1:y1 + th, x1 + dx:x1 + dx + tw] += 28.0 * digits[ch]["a_3"][:, :, 0]
    g = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    d, c = bp._read_tr_screen_date([g], (y1, y1 + th, x1, x1 + tw), tr_pack)
    assert d == "20221116" and c >= 0.60
    assert not bp._has_tr_2026([g, g.copy()])

    canvas26 = np.full((360, 640), 110.0, dtype=np.float32)
    for pos, ch in enumerate("20261116"):
        dx = bp._pos_dx(pos, tr_pack)
        canvas26[y1:y1 + th, x1 + dx:x1 + dx + tw] += 90.0 * digits[ch]["a_3"][:, :, 0]
    assert bp._has_tr_2026([np.clip(np.round(canvas26), 0, 255).astype(np.uint8)] * 2)


def test_optional_fixture_videos() -> None:
    cfg_env = os.environ.get("PIPE_TEST_FIXTURE_JSON", "")
    if not cfg_env or not Path(cfg_env).is_file():
        print("test_optional_fixture_videos: SKIPPED (no PIPE_TEST_FIXTURE_JSON)")
        return
    bp._init_worker()
    cfg = json.loads(Path(cfg_env).read_text(encoding="utf-8"))
    for vid_str, info in cfg["videos"].items():
        cap = cv2.VideoCapture(vid_str)
        assert cap.isOpened()
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        grays = bp._sample_video_grays(cap, nf)
        cap.release()
        _, dt_res = bp.locate_watermarks_for_video(grays)
        assert dt_res is not None
        screen, _ = bp._read_screen_date(grays, dt_res[0], dt_res[1])
        assert screen == info["screen"]


if __name__ == "__main__":
    test_clean_code_and_params()
    print("test_clean_code_and_params: OK")
    test_std_glyph_pack()
    print("test_std_glyph_pack: OK")
    test_tr_classify_five_state()
    print("test_tr_classify_five_state: OK")
    test_date_calendar_and_gate()
    print("test_date_calendar_and_gate: OK")
    test_low_contrast_tr_read_and_2026_skip()
    print("test_low_contrast_tr_read_and_2026_skip: OK")
    test_optional_fixture_videos()
