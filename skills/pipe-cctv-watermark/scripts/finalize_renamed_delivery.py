#!/usr/bin/env python3
"""Build standalone clean delivery directory with renamed 2026 modified videos.

Mirrors the source folder tree excluding failure/intermediate subfolders, keeps
all non-video documents untouched, atomically copies modified videos, and
renames trailing _YYYYMMDD suffixes to match verified on-screen dates.
"""

import argparse
import csv
import os
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".ts", ".mts"}
COPY_BUFSIZE = 4 * 1024 * 1024


def _init_engine():
    if str(SCRIPT_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPT_DIR))
    import batch_process_v2_clean as clean

    clean._init_worker()
    return clean


def probe_video_date(mod_p: Path, eng) -> str:
    cap = cv2.VideoCapture(str(mod_p))
    if not cap.isOpened():
        return ""
    nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    grays = []
    for q in (0.18, 0.36, 0.54, 0.72, 0.86):
        fi = min(max(0, int(round(nf * q))), max(0, nf - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, fr = cap.read()
        if ok and fr is not None:
            grays.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY))
    cap.release()
    ti, di = eng.locate_watermarks_for_video(grays)
    if di:
        d, _ = eng._read_screen_date(grays, di[0], di[1])
        if re.fullmatch(r"20\d{6}", d):
            return d
    if ti:
        d, _ = eng._read_tr_screen_date(grays, ti[0], ti[1])
        if re.fullmatch(r"20\d{6}", d):
            return d
    return ""


def format_suffix(screen_yyyymmdd: str, fmt: str) -> str:
    if fmt == "YYYYMM":
        return screen_yyyymmdd[:6]
    if fmt == "YYMM":
        return screen_yyyymmdd[2:6]
    if fmt == "YYYYMMDD":
        return screen_yyyymmdd
    raise ValueError(f"Unsupported date-fmt: {fmt}")


def safe_copy_file(src: Path, dst: Path, expected_size: int) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == expected_size:
        return False
    tmp = dst.with_name(dst.name + ".tmp_copy")
    if tmp.exists():
        tmp.unlink()
    with open(src, "rb") as fsrc, open(tmp, "wb") as fdst:
        shutil.copyfileobj(fsrc, fdst, length=COPY_BUFSIZE)
    shutil.copystat(src, tmp)
    if tmp.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch: {src} -> {tmp}")
    os.replace(tmp, dst)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble clean renamed delivery folder from modified videos.")
    parser.add_argument("--src-root", required=True, help="Original dataset root directory.")
    parser.add_argument("--dst-root", required=True, help="New clean delivery root directory.")
    parser.add_argument("--subfolder-name", default="已修改", help="Modified subfolder name (default: 已修改).")
    parser.add_argument("--date-fmt", choices=["YYYYMM", "YYMM", "YYYYMMDD"], default="YYYYMM", help="Suffix format.")
    parser.add_argument("--audit-csv", default=None, help="Optional precomputed audit_rt_dt.csv to skip video decode when confident.")
    parser.add_argument("--dry-run", action="store_true", help="Plan and check collisions without copying bytes.")
    args = parser.parse_args()

    t0 = time.time()
    src_root, dst_root = Path(args.src_root), Path(args.dst_root)
    eng = _init_engine()

    audit_lookup = {}
    if args.audit_csv and Path(args.audit_csv).is_file():
        with open(args.audit_csv, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                audit_lookup[(r.get("街道", ""), r.get("文件名", ""))] = r

    dir_rels, mod_videos, other_files = [], [], []
    for dp_str, dirnames, filenames in os.walk(src_root):
        dp = Path(dp_str)
        if "处理失败" in dp.parts:
            continue
        in_mod = dp.name == args.subfolder_name
        if not in_mod and dp != src_root:
            dir_rels.append(dp.relative_to(src_root))
        for fn in sorted(filenames):
            fp = dp / fn
            if fn.startswith(".") or fn.lower() in {"thumbs.db", "desktop.ini"}:
                continue
            if fp.suffix.lower() in VIDEO_EXTS:
                if in_mod:
                    mod_videos.append(fp)
            else:
                other_files.append((fp, fp.relative_to(src_root), fp.stat().st_size))

    plan = []
    seen = defaultdict(list)
    for mp in mod_videos:
        m = re.search(r"_(\d{8})(\.[^.]+)$", mp.name, re.I)
        if not m:
            raise RuntimeError(f"Filename does not end with _YYYYMMDD.ext: {mp}")
        prefix, ext = mp.name[:m.start()], m.group(2)
        scr = ""
        # Try audit lookup first if high confidence
        rel_dir = mp.parent.parent.relative_to(src_root)
        street_guess = rel_dir.parts[0] if rel_dir.parts else ""
        ar = audit_lookup.get((street_guess, mp.name))
        if ar:
            dt_d = ar.get("DT识别日期", "").replace("-", "")
            rt_d = ar.get("RT识别日期", "").replace("-", "")
            if re.fullmatch(r"2026(11|12)\d\d", dt_d) and float(ar.get("DT最低分") or 0) >= 0.55:
                scr = dt_d
            elif re.fullmatch(r"2026(11|12)\d\d", rt_d) and float(ar.get("RT最低分") or 0) >= 0.60:
                scr = rt_d
        if not scr:
            scr = probe_video_date(mp, eng)
        if not re.fullmatch(r"20\d{6}", scr):
            raise RuntimeError(f"Could not decode valid 20YYYYMMDD date from {mp}: got {scr!r}")
        new_name = f"{prefix}_{format_suffix(scr, args.date_fmt)}{ext}"
        dst_rel = rel_dir / new_name
        seen[str(dst_rel)].append(str(mp))
        plan.append((mp, dst_root / dst_rel, mp.stat().st_size, scr))

    collisions = {k: v for k, v in seen.items() if len(v) > 1}
    if collisions:
        raise RuntimeError(f"Filename collisions detected: {list(collisions.items())[:5]}")

    print(f"PLAN OK: videos={len(plan)}, docs={len(other_files)}, collisions=0")
    if args.dry_run:
        return 0

    dst_root.mkdir(parents=True, exist_ok=True)
    for dr in dir_rels:
        (dst_root / dr).mkdir(parents=True, exist_ok=True)
    for src_p, rel_p, sz in other_files:
        safe_copy_file(src_p, dst_root / rel_p, sz)
    for idx, (src_p, dst_p, sz, _) in enumerate(plan, 1):
        safe_copy_file(src_p, dst_p, sz)
        if idx % 100 == 0 or idx == len(plan):
            print(f"  Copied {idx}/{len(plan)} ({time.time()-t0:.1f}s)", flush=True)

    print(f"DELIVERY COMPLETE at {dst_root} in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
