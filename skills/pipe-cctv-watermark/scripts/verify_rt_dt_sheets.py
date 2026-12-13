#!/usr/bin/env python3
"""Verify RT vs DT timestamp correspondence across Stage 2 audit contact sheets.

Supports both engine-template scoring and empirical median template calibration,
writing a per-video audit CSV and suspect visual collages for human confirmation.
"""

import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent


def load_tile(sheet_img: np.ndarray, idx_in_sheet: int, is_dt: bool) -> np.ndarray:
    pad_outer, gap_x, gap_y, right_badge_pad = 10, 12, 6, 54
    tile_w, tile_h = 540, (54 if is_dt else 46)
    full_tile_w = tile_w + right_badge_pad
    col = 0 if idx_in_sheet < 25 else 1
    row = idx_in_sheet if idx_in_sheet < 25 else (idx_in_sheet - 25)
    x0 = pad_outer + col * (full_tile_w + gap_x)
    y0 = pad_outer + row * (tile_h + gap_y)
    nw = 500 if is_dt else 376
    return sheet_img[y0 + 2:y0 + 2 + (tile_h - 4), x0 + 2:x0 + 2 + nw]


def get_geometry():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import batch_process_v2_clean as clean

    clean._init_worker()
    tr = clean._CTX["tr_big"]
    dt = clean._CTX["dt_big"]

    pitch_t = clean._pos_dx(1, tr) - clean._pos_dx(0, tr)
    tl_rel = clean._pos_dx(0, tr) - 10
    tr_rel = clean._pos_dx(7, tr) + tr["tw"] + int(round(10.5 * pitch_t))
    scale_t = min(536 / (tr_rel - tl_rel), 42 / (tr["th"] + 14))
    spec_rt = {
        "th": max(5, int(round(tr["th"] * scale_t))),
        "tw": max(4, int(round(tr["tw"] * scale_t))),
        "y0": int(round(7 * scale_t)),
        "xs": [int(round((clean._pos_dx(pos, tr) - tl_rel) * scale_t)) for pos in range(8)],
        "tmpls": {},
    }
    for d, di in tr["digits"].items():
        spec_rt["tmpls"][d] = cv2.resize(di["a_3"][:, :, 0], (spec_rt["tw"], spec_rt["th"]), interpolation=cv2.INTER_AREA).astype(np.float32)

    pitch_d = clean._pos_dx(1, dt) - clean._pos_dx(0, dt)
    dl_rel = clean._pos_dx(0, dt) - int(round(5.4 * pitch_d))
    dr_rel = clean._pos_dx(7, dt) + dt["tw"] + 14
    scale_d = min(536 / (dr_rel - dl_rel), 50 / (dt["th"] + 16))
    spec_dt = {
        "th": max(5, int(round(dt["th"] * scale_d))),
        "tw": max(4, int(round(dt["tw"] * scale_d))),
        "y0": int(round(8 * scale_d)),
        "xs": [int(round((clean._pos_dx(pos, dt) - dl_rel) * scale_d)) for pos in range(8)],
        "tmpls": {},
    }
    for d, di in dt["digits"].items():
        signed = (di["wa_n"][:, :, 0] - di["ba_n"][:, :, 0]).astype(np.float32)
        spec_dt["tmpls"][d] = cv2.resize(signed, (spec_dt["tw"], spec_dt["th"]), interpolation=cv2.INTER_AREA).astype(np.float32)

    return {"RT": spec_rt, "DT": spec_dt}


def match_tile_fast(gray: np.ndarray, spec: dict, is_dt: bool):
    th, tw, y0, xs, tmpls = spec["th"], spec["tw"], spec["y0"], spec["xs"], spec["tmpls"]
    r_glob, r_full, pad_b = 2, 3, 4
    gp = cv2.copyMakeBorder(gray, pad_b, pad_b, pad_b, pad_b, cv2.BORDER_REPLICATE)
    shift_scores = np.zeros((2 * r_glob + 1, 2 * r_glob + 1), dtype=np.float32)
    per_pos_maps = []

    for pos in range(8):
        px, py = xs[pos] + pad_b, y0 + pad_b
        roi = gp[py - r_full:py + th + r_full, px - r_full:px + tw + r_full]
        d_maps = {}
        best_map = np.full((2 * r_glob + 1, 2 * r_glob + 1), -1.0, dtype=np.float32)
        for d, tmpl in tmpls.items():
            res = cv2.matchTemplate(roi, tmpl, cv2.TM_CCOEFF_NORMED)
            if not is_dt:
                res = np.abs(res)
            d_maps[d] = res
            best_map = np.maximum(best_map, res[1:6, 1:6])
        per_pos_maps.append(d_maps)
        shift_scores += best_map

    bi, bj = np.unravel_index(int(np.argmax(shift_scores)), shift_scores.shape)
    digits_out, min_score, min_margin = [], 9.0, 9.0
    for pos in range(8):
        per_d = {d: float(rmap[bi:bi + 3, bj:bj + 3].max()) for d, rmap in per_pos_maps[pos].items()}
        srt = sorted(per_d.items(), key=lambda kv: -kv[1])
        digits_out.append(srt[0][0])
        min_score = min(min_score, srt[0][1])
        min_margin = min(min_margin, srt[0][1] - srt[1][1])

    raw = "".join(digits_out)
    return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}", round(min_score, 3), round(min_margin, 3)


def valid_date(s: str) -> bool:
    if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])", s):
        return False
    m, d = int(s[5:7]), int(s[8:10])
    if m in (4, 6, 9, 11) and d > 30:
        return False
    if m == 2 and d > 29:
        return False
    return True


def render_suspect_collage(items: list, out_path: Path, title: str):
    if not items:
        return
    font = ImageFont.load_default()
    for fp in (r"C:\Windows\Fonts\msyh.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(fp).is_file():
            font = ImageFont.truetype(fp, 13)
            break
    row_h, w_total = 62, 1380
    canvas = Image.new("RGB", (w_total, 38 + row_h * len(items)), (20, 24, 30))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 8), title, font=font, fill=(250, 204, 21))
    for i, it in enumerate(items):
        y0 = 36 + i * row_h
        draw.rectangle([8, y0, w_total - 8, y0 + row_h - 4], fill=(32, 36, 44), outline=(70, 80, 95))
        canvas.paste(Image.fromarray(cv2.cvtColor(it["rt_crop"], cv2.COLOR_BGR2RGB)), (14, y0 + 8))
        if it.get("dt_crop") is not None:
            canvas.paste(Image.fromarray(cv2.cvtColor(it["dt_crop"], cv2.COLOR_BGR2RGB)), (402, y0 + 4))
        draw.text((914, y0 + 18), it["label"], font=font, fill=(240, 245, 250))
    canvas.save(str(out_path))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify RT vs DT consistency across Stage 2 audit sheets.")
    parser.add_argument("--sheet-root", required=True, help="Directory holding Stage 2 PNGs and 00_截图视频编号对照表.csv.")
    parser.add_argument("--out-dir", required=True, help="Output directory for audit CSV and suspect PNG collages.")
    parser.add_argument("--target-year", default="2026", help="Expected 4-digit year prefix (default: 2026).")
    args = parser.parse_args()

    t0 = time.time()
    sheet_root = Path(args.sheet_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = get_geometry()

    with open(sheet_root / "00_截图视频编号对照表.csv", encoding="utf-8-sig") as f:
        csv_rows = list(csv.DictReader(f))

    rt_seqs, dt_seqs = defaultdict(list), defaultdict(list)
    for r in csv_rows:
        seq = int(r["编号"])
        if r["RT截图文件名"]:
            rt_seqs[r["RT截图文件名"]].append(seq)
        if r["DT截图文件名"]:
            dt_seqs[r["DT截图文件名"]].append(seq)
    rt_pos = {sn: {s: i for i, s in enumerate(sorted(ss))} for sn, ss in rt_seqs.items()}
    dt_pos = {sn: {s: i for i, s in enumerate(sorted(ss))} for sn, ss in dt_seqs.items()}

    rt_res, dt_res = {}, {}
    for sn, pmap in sorted(rt_pos.items()):
        img = cv2.imdecode(np.fromfile(str(sheet_root / sn), dtype=np.uint8), cv2.IMREAD_COLOR)
        for seq, idx in pmap.items():
            crop = load_tile(img, idx, is_dt=False)
            dstr, ms, mm = match_tile_fast(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32), specs["RT"], False)
            rt_res[(sn, seq)] = (dstr, ms, mm, crop)
    for sn, pmap in sorted(dt_pos.items()):
        img = cv2.imdecode(np.fromfile(str(sheet_root / sn), dtype=np.uint8), cv2.IMREAD_COLOR)
        for seq, idx in pmap.items():
            crop = load_tile(img, idx, is_dt=True)
            dstr, ms, mm = match_tile_fast(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32), specs["DT"], True)
            dt_res[(sn, seq)] = (dstr, ms, mm, crop)

    audit_rows, suspects = [], []
    paired = matched = 0
    for r in csv_rows:
        st, seq = r["街道"], int(r["编号"])
        rt_sn, dt_sn = r["RT截图文件名"], r["DT截图文件名"]
        rt_d, rt_ms, rt_mm, rt_c = rt_res[(rt_sn, seq)]
        bad_rt = not rt_d.startswith(args.target_year + "-") or not valid_date(rt_d)
        dt_d, dt_ms, dt_mm, eq = "", "", "", ""
        if dt_sn:
            dt_d, dt_ms, dt_mm, dt_c = dt_res[(dt_sn, seq)]
            paired += 1
            eq = (rt_d == dt_d)
            if eq:
                matched += 1
            if (not eq) or bad_rt or rt_ms < 0.55 or dt_ms < 0.55:
                suspects.append({"rt_crop": rt_c, "dt_crop": dt_c, "label": f"{st} #{seq:03d} | RT:{rt_d}({rt_ms}) | DT:{dt_d}({dt_ms})"})
        elif bad_rt or rt_ms < 0.55:
            suspects.append({"rt_crop": rt_c, "dt_crop": None, "label": f"{st} #{seq:03d} | RT:{rt_d}({rt_ms})"})

        audit_rows.append({
            "街道": st, "编号": f"{seq:03d}", "文件名": r["文件名"],
            "RT截图": rt_sn, "DT截图": dt_sn,
            "RT识别日期": rt_d, "RT最低分": rt_ms, "RT最小边际": rt_mm,
            "DT识别日期": dt_d, "DT最低分": dt_ms, "DT最小边际": dt_mm,
            "RT与DT一致": eq,
        })

    with open(out_dir / "audit_rt_dt.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
        w.writeheader()
        w.writerows(audit_rows)
    for ci in range(0, len(suspects), 40):
        render_suspect_collage(suspects[ci:ci + 40], out_dir / f"suspects_{ci // 40 + 1}.png", f"Suspects {ci+1}-{min(len(suspects), ci+40)}")

    print(f"DONE in {time.time()-t0:.1f}s | total={len(csv_rows)} | paired={paired} | exact_match={matched} | suspects={len(suspects)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
