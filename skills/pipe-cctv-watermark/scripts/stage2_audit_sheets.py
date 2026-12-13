#!/usr/bin/env python3
"""Stage 2 Motion-Frame Audit Sheet Generator (RT & DT Separated).

Reads ONLY modified videos inside `<src_root>/**/<subfolder_name>/*.mp4`, picks crisp
moving pipe frames inside 15%~85%, and renders separated vertical contact sheets
for top-right timestamp (RT) and mid-screen detection date (DT).
"""

import argparse
import concurrent.futures
import csv
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".mts"}
_ENGINE = None


def natural_key(s: str):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", s)]


def _init_worker():
    global _ENGINE
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import batch_process_v2_clean as clean

    clean._init_worker()
    _ENGINE = clean


def _select_motion_frame(cap: cv2.VideoCapture, nframes: int) -> Tuple[int, Optional[np.ndarray], List[np.ndarray]]:
    """Sample 14 frames inside [15%, 85%], filter black/overexposed, pick clearest moving frame."""
    if nframes <= 1:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, f = cap.read()
        if ok and f is not None:
            return 0, f, [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)]
        return 0, None, []

    lo = max(0, int(round(nframes * 0.15)))
    hi = min(nframes - 1, max(lo, int(round(nframes * 0.85))))
    idxs = [lo] if hi == lo else sorted({int(round(lo + (hi - lo) * i / 13.0)) for i in range(14)})

    frames: List[Tuple[int, np.ndarray, np.ndarray]] = []
    for fi in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        if ok and f is not None:
            frames.append((fi, f, cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)))
    if not frames:
        return 0, None, []

    grays_all = [g for _, _, g in frames]
    h, w = frames[0][2].shape[:2]
    cy1, cy2 = int(h * 0.25), int(h * 0.75)
    cx1, cx2 = int(w * 0.20), int(w * 0.80)

    valid_indices, rois, sharps, means = [], [], [], []
    for idx_i, (_, _, g) in enumerate(frames):
        roi = g[cy1:cy2, cx1:cx2]
        roi_sm = cv2.resize(roi, (max(16, roi.shape[1] // 2), max(16, roi.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        m = float(np.mean(roi_sm))
        means.append(m)
        rois.append(roi_sm.astype(np.float32))
        sharps.append(float(cv2.Laplacian(roi_sm, cv2.CV_32F).var()))
        if 25.0 <= m <= 235.0:
            valid_indices.append(idx_i)

    if not valid_indices:
        best_i = min(range(len(frames)), key=lambda i: abs(means[i] - 128.0))
        return frames[best_i][0], frames[best_i][1], grays_all
    if len(valid_indices) == 1:
        bi = valid_indices[0]
        return frames[bi][0], frames[bi][1], grays_all

    motions = {}
    for pos, idx_i in enumerate(valid_indices):
        diffs = []
        if pos > 0:
            diffs.append(float(np.mean(np.abs(rois[idx_i] - rois[valid_indices[pos - 1]]))))
        if pos + 1 < len(valid_indices):
            diffs.append(float(np.mean(np.abs(rois[idx_i] - rois[valid_indices[pos + 1]]))))
        motions[idx_i] = float(np.mean(diffs)) if diffs else 0.0

    m_max = max((motions[i] for i in valid_indices), default=1.0)
    s_max = max((sharps[i] for i in valid_indices), default=1.0)
    best_i = max(
        valid_indices,
        key=lambda i: 0.60 * (motions[i] / (m_max + 1e-6)) + 0.40 * (sharps[i] / (s_max + 1e-6)),
    )
    return frames[best_i][0], frames[best_i][1], grays_all


def _process_one_modified_video(task: Tuple[int, str, str]) -> dict:
    seq_no, folder_name, mod_str = task
    mod_p = Path(mod_str)
    eng = _ENGINE
    cap = cv2.VideoCapture(mod_str)
    if not cap.isOpened():
        return {"seq": seq_no, "folder": folder_name, "mod_path": mod_str, "ok": False, "err": "cannot open video"}
    try:
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fi, frame, grays = _select_motion_frame(cap, nf)
        if frame is None:
            return {"seq": seq_no, "folder": folder_name, "mod_path": mod_str, "ok": False, "err": "no frame"}
        h, w = frame.shape[:2]
        step = max(1, len(grays) // 7)
        tr_info, dt_info = eng.locate_watermarks_for_video(grays[::step][:7])

        if tr_info is not None:
            ty1, ty2, tx1, _ = tr_info[0]
            tpk = tr_info[1]
            pitch_t = eng._pos_dx(1, tpk) - eng._pos_dx(0, tpk)
            tl = max(0, tx1 + eng._pos_dx(0, tpk) - 10)
            tr_r = min(w, tx1 + eng._pos_dx(7, tpk) + tpk["tw"] + int(round(10.5 * pitch_t)))
            rt_crop = frame[max(0, ty1 - 7):min(h, ty2 + 7), tl:tr_r]
        else:
            rt_crop = frame[0:min(h, int(h * 0.08)), max(0, int(w * 0.62)):w]

        dt_bytes = None
        has_dt = False
        if dt_info is not None:
            has_dt = True
            dy1, dy2, dx1, _ = dt_info[0]
            dpk = dt_info[1]
            pitch_d = eng._pos_dx(1, dpk) - eng._pos_dx(0, dpk)
            dl = max(0, dx1 + eng._pos_dx(0, dpk) - int(round(5.4 * pitch_d)))
            dr = min(w, dx1 + eng._pos_dx(7, dpk) + dpk["tw"] + 14)
            dt_crop = frame[max(0, dy1 - 8):min(h, dy2 + 8), dl:dr]
            ok_e, buf_d = cv2.imencode(".png", dt_crop)
            if ok_e:
                dt_bytes = buf_d.tobytes()

        ok_r, buf_r = cv2.imencode(".png", rt_crop)
        rt_bytes = buf_r.tobytes() if ok_r else None
        return {
            "seq": seq_no,
            "folder": folder_name,
            "mod_path": mod_str,
            "filename": mod_p.name,
            "ok": rt_bytes is not None,
            "frame_idx": fi,
            "has_dt": has_dt,
            "rt_bytes": rt_bytes,
            "dt_bytes": dt_bytes,
            "err": "",
        }
    except Exception as exc:
        return {"seq": seq_no, "folder": folder_name, "mod_path": mod_str, "ok": False, "err": repr(exc)}
    finally:
        cap.release()


def _load_font() -> ImageFont.FreeTypeFont:
    for cand in (r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(cand).is_file():
            return ImageFont.truetype(cand, 13)
    return ImageFont.load_default()


def _render_sheet(items: List[Tuple[int, bytes]], out_path: Path, tile_w: int, tile_h: int, badge_font) -> None:
    n = len(items)
    assert 1 <= n <= 50
    cols = 1 if n <= 25 else 2
    rows_per_col = n if cols == 1 else 25
    pad_outer, gap_x, gap_y, right_badge_pad = 10, 12, 6, 54
    full_tile_w = tile_w + right_badge_pad
    canvas_w = pad_outer * 2 + cols * full_tile_w + (cols - 1) * gap_x
    canvas_h = pad_outer * 2 + rows_per_col * tile_h + (rows_per_col - 1) * gap_y
    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)

    for idx, (seq_no, png_bytes) in enumerate(items):
        col = 0 if idx < 25 else 1
        row = idx if idx < 25 else (idx - 25)
        x0 = pad_outer + col * (full_tile_w + gap_x)
        y0 = pad_outer + row * (tile_h + gap_y)
        draw.rectangle([x0, y0, x0 + full_tile_w - 1, y0 + tile_h - 1], fill=(28, 32, 40), outline=(55, 65, 80), width=1)
        bgr = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            ch, cw = bgr.shape[:2]
            scale = min((tile_w - 4) / max(1, cw), (tile_h - 4) / max(1, ch))
            nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
            interp = cv2.INTER_NEAREST if scale >= 1.5 else cv2.INTER_AREA
            rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=interp), cv2.COLOR_BGR2RGB)
            canvas.paste(Image.fromarray(rgb), (x0 + 2, y0 + (tile_h - nh) // 2))
        tag = f"#{seq_no:03d}"
        bbox = draw.textbbox((0, 0), tag, font=badge_font)
        tw_txt, th_txt = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx, by = x0 + full_tile_w - tw_txt - 6, y0 + tile_h - th_txt - 5
        draw.rectangle([bx - 3, by - 1, bx + tw_txt + 3, by + th_txt + 2], fill=(15, 23, 42))
        draw.text((bx, by), tag, font=badge_font, fill=(250, 204, 21))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="PNG")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate separated RT/DT visual audit sheets from modified videos.")
    parser.add_argument("--src-root", required=True, help="Root directory containing street/batch folders.")
    parser.add_argument("--out-root", required=True, help="Output directory for RT/DT audit sheets and mapping CSV.")
    parser.add_argument("--subfolder-name", default="已修改", help="Modified video subfolder name (default: 已修改).")
    parser.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 4) // 2)))
    args = parser.parse_args()

    t0 = time.time()
    src_root = Path(args.src_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    badge_font = _load_font()

    all_subdirs = sorted([p for p in src_root.iterdir() if p.is_dir() and p.name != "处理失败"], key=lambda p: natural_key(p.name))
    missing_logs, mapping_rows = [], []
    total_rt_sheets = total_dt_sheets = total_ok = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as executor:
        for sdir in all_subdirs:
            src_videos: List[Path] = []
            for r, _, files in os.walk(sdir):
                rp = Path(r)
                if rp.name == args.subfolder_name or "处理失败" in rp.parts:
                    continue
                for fn in files:
                    p = rp / fn
                    if p.suffix.lower() in VIDEO_EXTS and not fn.startswith(".") and ".tmp." not in fn:
                        src_videos.append(p)
            src_videos.sort(key=lambda p: natural_key(p.name))
            if not src_videos:
                continue

            tasks = []
            for seq_no, src_p in enumerate(src_videos, 1):
                mod_p = src_p.parent / args.subfolder_name / src_p.name
                if not mod_p.is_file() or mod_p.stat().st_size == 0:
                    missing_logs.append(f"{sdir.name} | #{seq_no:03d} | missing: {mod_p}")
                    continue
                tasks.append((seq_no, sdir.name, str(mod_p)))
            if not tasks:
                continue

            results = sorted(executor.map(_process_one_modified_video, tasks), key=lambda r: r["seq"])
            rt_items, dt_items, res_by_seq = [], [], {}
            for res in results:
                if not res.get("ok"):
                    missing_logs.append(f"{sdir.name} | #{res['seq']:03d} | error: {res.get('err')}")
                    continue
                total_ok += 1
                res_by_seq[res["seq"]] = res
                rt_items.append((res["seq"], res["rt_bytes"]))
                if res["has_dt"] and res["dt_bytes"] is not None:
                    dt_items.append((res["seq"], res["dt_bytes"]))

            rt_sheet_map = {}
            for start in range(0, len(rt_items), 50):
                batch = rt_items[start:start + 50]
                fname = f"{sdir.name}_RT_{batch[0][0]:03d}-{batch[-1][0]:03d}.png"
                _render_sheet(batch, out_root / fname, 540, 46, badge_font)
                total_rt_sheets += 1
                for seq_no, _ in batch:
                    rt_sheet_map[seq_no] = fname

            dt_sheet_map = {}
            for start in range(0, len(dt_items), 50):
                batch = dt_items[start:start + 50]
                fname = f"{sdir.name}_DT_{batch[0][0]:03d}-{batch[-1][0]:03d}.png"
                _render_sheet(batch, out_root / fname, 540, 54, badge_font)
                total_dt_sheets += 1
                for seq_no, _ in batch:
                    dt_sheet_map[seq_no] = fname

            for seq_no in sorted(res_by_seq.keys()):
                res = res_by_seq[seq_no]
                mapping_rows.append({
                    "街道": sdir.name,
                    "编号": f"{seq_no:03d}",
                    "标序": f"#{seq_no:03d}",
                    "文件名": res["filename"],
                    "已修改路径": res["mod_path"],
                    "选用动态帧号": res["frame_idx"],
                    "有无DT": "有DT" if res["has_dt"] else "无DT",
                    "RT截图文件名": rt_sheet_map.get(seq_no, ""),
                    "DT截图文件名": dt_sheet_map.get(seq_no, ""),
                })
            print(f"[DONE] {sdir.name}: {len(res_by_seq)}/{len(src_videos)} videos", flush=True)

    if mapping_rows:
        with open(out_root / "00_截图视频编号对照表.csv", "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(mapping_rows[0].keys()))
            w.writeheader()
            w.writerows(mapping_rows)
    (out_root / "00_缺失已修改日志.txt").write_text(
        ("\n".join(missing_logs) + "\n") if missing_logs else "无缺失：全部视频均从 已修改\\ 成片目录成功截取。\n",
        encoding="utf-8",
    )
    print(f"COMPLETED in {time.time()-t0:.1f}s | videos={total_ok} | RT={total_rt_sheets} | DT={total_dt_sheets} | missing={len(missing_logs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
