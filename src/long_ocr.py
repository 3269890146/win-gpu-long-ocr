# -*- coding: utf-8 -*-
"""
win-gpu-long-ocr 核心引擎：Windows 本地离线 GPU（DirectML）长图/截图极速转文字。

核心职责：
1. 智能无损重叠切片：自动判断长截图高宽比，按约 1:1.15 切片并保留约 14% 垂直重叠，避免长图上传被压缩发糊或腰斩文字行；
2. 零 CUDA 配置 GPU 加速：优先启用 onnxruntime-directml（兼容 NVIDIA / AMD / Intel 显卡）单进程流水线跑 RapidOCR，不可用时自动平滑回退至 CPU 多进程；
3. 前后双向语义防冲突去重：合并相邻切片时，对数字（含小数）与否定/极性词执行冲突守卫，防止拼缝误识别静默覆盖正确内容，并精准标注待核切片；
4. 可选单/多选图标几何识别：开启 --detect-markers 时，基于 OpenCV 轮廓角点与填充率识别行首单选圆圈（○）、多选方框（□）与字母项，保护数字/条款号不误伤；
5. 全场景输出：支持纯文本（TXT）、结构化 JSON、UTF-8 原子写盘与 Windows 原生 Unicode 剪贴板零乱码写入。
"""
import argparse
import concurrent.futures
import ctypes
import glob
import json
import logging
import os
import re
import sys
import time
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# 支持的常见位图格式
SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

# 条款号前缀数字提取与度量单位判定（无回溯，保护 B.1.25mm / A.10mm 等数字选项不被误判成条款号）
_RULE_ID_NUM_HEAD_RE = re.compile(r"^([A-Fa-f])\s*\.\s*([1-9]\d*(?:\s*\.\s*\d+)*)")
_OPTION_UNIT_AFTER_NUM_RE = re.compile(
    r"^\s*(?:mm|cm|dm|km|m|kg|mg|g|ml|l|rpm|ms|us|ns|s|h|min|kv|mv|v|ma|a|kw|w|kn|n|gpa|mpa|kpa|pa|dba|db|mhz|khz|hz|mω|kω|mΩ|kΩ|Ω|ω|%|％|°|℃|°c|/|毫米|厘米|分米|米|千米|千克|公斤|克|毫升|升|秒|分钟|小时|英寸|英尺|倍|圈|个|次|组|件|支|人|辆|项|天|年|分)(?![A-Za-z])",
    re.IGNORECASE,
)

# 仅当行首 0 紧跟典型中文选项句首长词时才视作圆圈残影，绝不损伤 0分 / 0.9mm / 0° / 0
_ZERO_RADIO_RE = re.compile(
    r"^0(?=(?:允许|禁止|不得|不能|不可|必须|严禁|所有|任何|可以|应当|需要|如果|若|当|关于|下列))"
)

# 多进程 CPU 回退时的每进程单例 OCR 实例
_CPU_OCR = None


def _init_cpu_worker() -> None:
    """CPU 多进程降级路径：每个子进程仅初始化一次 RapidOCR 模型，避免重复加载开销。"""
    global _CPU_OCR
    from rapidocr_onnxruntime import RapidOCR

    _CPU_OCR = RapidOCR(
        use_cls=False,
        intra_op_num_threads=1,
        inter_op_num_threads=1,
        rec_batch_num=16,
    )


def _is_rule_id_prefix(text: str) -> bool:
    """无回溯判断行首是否为章节/条款编号（如 A.1.1、B.3.5.1），避免误伤 A.10mm / B.1.25mm 等选项。"""
    m = _RULE_ID_NUM_HEAD_RE.match(text)
    if not m:
        return False
    rest = text[m.end() :]
    if _OPTION_UNIT_AFTER_NUM_RE.match(rest):
        return False
    segs = re.findall(r"\d+", m.group(2))
    seg_cnt = len(segs)
    if seg_cnt >= 3:
        return (not rest) or bool(re.match(r"^(?:\.|\s|[\u4e00-\u9fff（(【\[:：-])", rest))
    if seg_cnt == 2:
        return bool(re.match(r"^\s*\.?\s*[\u4e00-\u9fff]", rest))
    return bool(re.match(r"^\s+[\u4e00-\u9fff]{2,}", rest))


def detect_leading_marker_info(gray: np.ndarray, box: Sequence[Sequence[float]], text: str) -> Tuple[str, bool]:
    """
    结合 OCR 首字符与 OpenCV 轮廓几何特征，识别行首单选圆圈（○）、多选方框（□）或字母选项（A./B.）。
    返回: (marker, is_weak_geo)
      - marker: 'RADIO' | 'CHECK' | 'ALPHA' | ''
      - is_weak_geo: True 表示仅由极弱外轮廓触发、无明确文字图标的候选
    """
    t = text.strip()
    if re.match(r"^[A-Ea-e][\.、\s]", t) and not _is_rule_id_prefix(t):
        return "ALPHA", False

    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    x0, y0 = int(min(xs)), int(min(ys))
    x1, y1 = int(max(xs)), int(max(ys))
    h = max(12, y1 - y0)
    H, W = gray.shape

    rx0 = max(0, int(x0 - h * 1.6))
    rx1 = min(W, int(x0 + h * 1.35))
    ry0 = max(0, int(y0 - h * 0.25))
    ry1 = min(H, int(y1 + h * 0.25))
    if rx1 - rx0 < 8 or ry1 - ry0 < 8:
        return "", False

    roi = gray[ry0:ry1, rx0:rx1]
    _, bw = cv2.threshold(roi, 185, 255, cv2.THRESH_BINARY_INV)
    contours, hierarchy = cv2.findContours(bw, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return "", False

    roi_h = ry1 - ry0
    candidates = []
    for idx, cnt in enumerate(contours):
        if hierarchy[0][idx][3] != -1:
            continue
        bx, by, bw_w, bw_h = cv2.boundingRect(cnt)
        if bx > (x0 - rx0) + h * 0.45:
            continue
        ref_h = min(h, 26)
        if bw_w < max(8, ref_h * 0.44) or bw_h < max(8, ref_h * 0.44):
            continue
        if bw_w > h * 1.25 or bw_h > h * 1.25:
            continue
        aspect = bw_w / float(bw_h)
        if not (0.80 <= aspect <= 1.25):
            continue

        # 排除紧贴上下笔画的普通汉字偏旁（如“口/日/可”）
        rx_check_end = min(bw.shape[1], bx + bw_w + max(3, int(h * 0.28)))
        above_ink = float(np.mean(bw[max(0, by - max(4, int(h * 0.32))) : by, bx:rx_check_end] > 0)) if by > 1 else 0.0
        below_end = min(roi_h, by + bw_h + max(4, int(h * 0.35)))
        below_ink = float(np.mean(bw[by + bw_h : below_end, bx:rx_check_end] > 0)) if below_end > by + bw_h else 0.0
        if above_ink > 0.05 or below_ink > 0.05:
            continue

        patch = bw[by : by + bw_h, bx : bx + bw_w]
        cy0, cy1 = int(bw_h * 0.30), max(int(bw_h * 0.30) + 1, int(bw_h * 0.70))
        cx0, cx1 = int(bw_w * 0.30), max(int(bw_w * 0.30) + 1, int(bw_w * 0.70))
        center_ink = float(np.mean(patch[cy0:cy1, cx0:cx1] > 0))
        if center_ink > 0.25:
            continue

        mid_y, mid_x = bw_h // 2, bw_w // 2
        pad = max(2, int(min(bw_w, bw_h) * 0.22))
        edges_ok = sum([
            int(np.any(patch[0:pad, mid_x - 1 : mid_x + 2] > 0)),
            int(np.any(patch[bw_h - pad : bw_h, mid_x - 1 : mid_x + 2] > 0)),
            int(np.any(patch[mid_y - 1 : mid_y + 2, 0:pad] > 0)),
            int(np.any(patch[mid_y - 1 : mid_y + 2, bw_w - pad : bw_w] > 0)),
        ])
        if edges_ok < 3:
            continue

        # 正方形 4 角存在黑像素，圆形 4 角留白
        c_sz = max(2, int(round(min(bw_w, bw_h) * 0.16)))
        corners = [
            patch[0:c_sz, 0:c_sz],
            patch[0:c_sz, bw_w - c_sz : bw_w],
            patch[bw_h - c_sz : bw_h, 0:c_sz],
            patch[bw_h - c_sz : bw_h, bw_w - c_sz : bw_w],
        ]
        corner_hits = sum(1 for c in corners if np.mean(c > 0) >= 0.18)
        area = cv2.contourArea(cnt)
        fill_ratio = area / float(bw_w * bw_h)
        has_inner = hierarchy[0][idx][2] != -1
        candidates.append((bx, corner_hits, fill_ratio, has_inner))

    if not candidates:
        if re.match(r"^[○●◎]", t):
            return "RADIO", False
        if re.match(r"^[□■囗]", t):
            return "CHECK", False
        return "", False

    candidates.sort(key=lambda item: item[0])
    _, corner_hits, fill_ratio, has_inner = candidates[0]
    has_explicit_text_icon = bool(re.match(r"^[○●◎□■囗]", t))
    is_weak_geo = (not has_explicit_text_icon) and (not has_inner) and (fill_ratio < 0.15)

    if corner_hits >= 3 or (corner_hits >= 2 and fill_ratio >= 0.86):
        return "CHECK", is_weak_geo
    if corner_hits <= 1:
        return "RADIO", is_weak_geo
    if re.match(r"^[□■囗]", t):
        return "CHECK", is_weak_geo
    if re.match(r"^[○●O0◎]", t):
        return "RADIO", is_weak_geo
    return ("CHECK" if fill_ratio >= 0.84 else "RADIO"), is_weak_geo


def clean_option_text(text: str, marker: str) -> str:
    """在启用选项图标识别时，无损剥离行首图标残影（保护 OEM / O2 / 0分 / 0.9mm 等正常内容）。"""
    orig = text.strip()
    s = orig
    if marker in ("RADIO", "CHECK"):
        s = re.sub(r"^[○●◎□■囗]\s*", "", s)
        s = re.sub(
            r"^[Oo](?=\s+|[\u4e00-\u9fff]|\d{2,}|\d+\s*(?:mm|cm|m|kg|rpm|°|%|L|V|A|Ω|kΩ|mΩ|MPa|kPa|dBA|秒|分|天|年|个|次|组|件|支|人|辆))\s*",
            "",
            s,
        )
        s = _ZERO_RADIO_RE.sub("", s)
    return s.strip() or orig


def imread_unicode(img_path: str) -> Optional[np.ndarray]:
    """兼容 Windows 中文路径的图片读取方法。"""
    if not os.path.isfile(img_path):
        return None
    data = np.fromfile(img_path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_png_unicode(img_path: str, img_bgr: np.ndarray) -> None:
    """兼容 Windows 中文路径的无损 PNG 写入方法。"""
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError(f"PNG 编码失败：{img_path}")
    buf.tofile(img_path)


def slice_image_bgr(
    img_bgr: np.ndarray,
    source_label: str,
    start_index: int = 1,
    ratio_threshold: float = 1.6,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    智能长图无损垂直重叠切片。
    规则：
    - 高宽比 <= 1.6 视为常规短图，原样直出不切片；
    - 超长图按片高约 1.15 * 宽（限制在 600–1500px）、重叠约 0.14 * 宽（限制在 90–200px）垂直切片；
    - 末片剩余高度不足片高 30% 时自动回拉起点至 65% 片高，避免产生极窄碎尾片。
    """
    h, w = img_bgr.shape[:2]
    ratio = float(h) / float(max(1, w))
    slices: List[Dict[str, Any]] = []
    manifest_lines: List[str] = []
    cur_idx = start_index

    if ratio <= ratio_threshold:
        name = f"{cur_idx:02d}.png"
        slices.append({"name": name, "img": img_bgr, "source": source_label, "y0": 0, "y1": h})
        manifest_lines.append(f"{name} | 来源: {source_label} | 原图 {w}x{h} | 未切片(原画质直出)")
        return slices, manifest_lines

    slice_h = int(round(w * 1.15))
    slice_h = max(600, min(1500, slice_h))

    overlap = int(round(w * 0.14))
    overlap = max(90, min(200, overlap))

    step = max(1, slice_h - overlap)
    y = 0
    part = 0
    while y < h:
        part += 1
        cur_h = min(slice_h, h - y)
        if y > 0 and cur_h < int(slice_h * 0.30):
            y = max(0, h - int(slice_h * 0.65))
            cur_h = h - y

        crop = img_bgr[y : y + cur_h, 0:w].copy()
        name = f"{cur_idx:02d}.png"
        y_end = y + cur_h
        slices.append({"name": name, "img": crop, "source": source_label, "y0": y, "y1": y_end})
        manifest_lines.append(f"{name} | 来源: {source_label} | 原图 {w}x{h} | 第{part}片 y={y}..{y_end} ({w}x{cur_h})")
        cur_idx += 1

        if y_end >= h:
            break
        y += step

    return slices, manifest_lines


def load_verified_slice_dir(slices_dir: str) -> List[Dict[str, Any]]:
    """
    从已切片目录加载 PNG，若存在 manifest.txt 则强制校验磁盘实际 PNG 集合与清单严格一致，
    防止被占用的历史旧切片静默混入识别结果。
    """
    disk_pngs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(slices_dir, "*.png")))
    manifest_path = os.path.join(slices_dir, "manifest.txt")
    if os.path.isfile(manifest_path):
        manifest_pngs = []
        with open(manifest_path, encoding="utf-8") as mf:
            for ln in mf:
                m = re.match(r"^\s*([^\s|]+\.png)\s*\|", ln, re.IGNORECASE)
                if m:
                    manifest_pngs.append(m.group(1).strip())
        if not manifest_pngs:
            raise RuntimeError("manifest.txt 中未包含任何有效 PNG 切片记录。")
        if sorted(manifest_pngs) != disk_pngs:
            raise RuntimeError(
                f"目录实际 PNG 集合 {disk_pngs} 与 manifest.txt 清单 {manifest_pngs} 不一致，拒绝混用旧切片！"
            )
        ordered = manifest_pngs
    else:
        ordered = disk_pngs

    loaded: List[Dict[str, Any]] = []
    for fn in ordered:
        full_p = os.path.join(slices_dir, fn)
        img = imread_unicode(full_p)
        if img is None:
            raise RuntimeError(f"无法读取切片图片：{full_p}")
        loaded.append({"name": fn, "img": img, "source": fn})
    return loaded


def ocr_single_slice(
    task: Tuple[str, np.ndarray, int, int, int, bool, bool],
    ocr: Any = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """
    对单张切片执行 RapidOCR 识别、边缘半截行剔除、同行合并、状态栏过滤及可选图标检测。
    """
    slice_name, img_bgr, idx, total, max_width, detect_markers, filter_status_bar = task
    if ocr is None:
        ocr = _CPU_OCR
    if ocr is None:
        from rapidocr_onnxruntime import RapidOCR

        ocr = RapidOCR(use_cls=False, intra_op_num_threads=1, inter_op_num_threads=1, rec_batch_num=16)

    if img_bgr is None or img_bgr.size == 0:
        return slice_name, []

    H, W = img_bgr.shape[:2]
    work_bgr = img_bgr
    # 超宽截图等比缩放提速（磁盘原切片保持无损原分辨率）
    if max_width > 0 and W > int(max_width * 1.09):
        scale = float(max_width) / float(W)
        work_bgr = cv2.resize(img_bgr, (max_width, max(1, int(round(H * scale)))), interpolation=cv2.INTER_AREA)
        H, W = work_bgr.shape[:2]

    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY) if detect_markers else None
    res, _ = ocr(work_bgr, use_det=True, use_cls=False, use_rec=True)
    if not res:
        return slice_name, []

    items = []
    for box, txt, score in res:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        y0, x0, y1, x1 = min(ys), min(xs), max(ys), max(xs)
        # 剔除非首片顶边或非末片底边被裁扁的半截残行（完整文字位于相邻重叠片）
        if idx > 0 and y0 <= 3:
            continue
        if idx < total - 1 and y1 >= H - 3:
            continue
        items.append((y0, x0, y1, x1, box, txt, float(score)))
    items.sort(key=lambda it: (it[0], it[1]))

    # 合并同一水平行的多个 OCR 文本框
    merged = []
    for it in items:
        y0, x0, y1, x1, box, txt, score = it
        if merged:
            py0, px0, py1, px1, pbox, ptxt, pscore = merged[-1]
            ph = max(10.0, py1 - py0)
            if abs(y0 - py0) < ph * 0.55 and x0 > px1 - 10:
                new_box = [[px0, min(py0, y0)], [x1, min(py0, y0)], [x1, max(py1, y1)], [px0, max(py1, y1)]]
                merged[-1] = (min(py0, y0), px0, max(py1, y1), x1, new_box, ptxt + " " + txt, min(pscore, score))
                continue
        merged.append(it)

    lines: List[Dict[str, Any]] = []
    for y0, x0, y1, x1, box, txt, score in merged:
        t = txt.strip()
        # 保留所有单汉字、字母、数字与完整数学/物理/单位符号，仅过滤空白或孤立噪点
        if not t or (
            len(t) <= 1
            and not re.match(r"^[\u4e00-\u9fffA-Za-z0-9±°Ωω≤≥%％<>+−\-×÷=≈≠\.∞√πηΔμφΦøØ℃‰∠/]$", t)
        ):
            continue

        # 严格限定仅在首片最顶栏（y0 < 95）过滤手机状态栏，绝不误删正文百分比、分数或时间
        if filter_status_bar and idx == 0 and y0 < 95:
            if (
                re.match(r"^\d{1,2}:\d{2}$", t)
                or re.search(r"(?:\bKB/s\b|\bMB/s\b|\b5G\b|\b4G\b|\bWi-?Fi\b|^\d{1,3}%$|\s\d{1,3}%$)", t, re.IGNORECASE)
                or re.match(r"^\d{1,2}/\d{1,2}$", t)
                or (x0 > W * 0.45 and re.match(r"^[\d\.\s:I|l/%]+$", t))
            ):
                continue
            t = re.sub(r"^\d{1,2}/\d{1,2}\s+", "", t)

        marker = ""
        is_weak_geo = False
        cleaned = t
        if detect_markers and gray is not None:
            marker, is_weak_geo = detect_leading_marker_info(gray, box, t)
            cleaned = clean_option_text(t, marker)
            if not cleaned:
                continue

        lines.append({
            "slice": slice_name,
            "x": int(x0),
            "x1": int(x1),
            "y": int(y0),
            "y1": int(y1),
            "h": int(max(10, y1 - y0)),
            "marker": marker,
            "weak_marker": bool(is_weak_geo),
            "raw_text": t,
            "text": cleaned,
            "score": round(score, 3),
        })
    return slice_name, lines


def has_semantic_conflict(t1: str, t2: str) -> bool:
    """
    前后双向语义冲突守卫：
    当两行存在不同数值（归一化小数点空格后比较）或相反否定/约束极性词与比较符时，
    禁止按字符相似度互相覆盖，防止切片拼缝处把正确数字或否定词静默吞掉。
    """
    s1 = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", t1)
    s2 = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", t2)
    nums1 = re.findall(r"\d+(?:\.\d+)?", s1)
    nums2 = re.findall(r"\d+(?:\.\d+)?", s2)
    if (nums1 or nums2) and nums1 != nums2:
        return True

    neg_pat = r"严禁|禁止|不允许|不得|不能|不可|不小|不大|不超|不低|不高|未|无|不|否|非|≤|≥|±|%|<|>"
    if re.findall(neg_pat, s1) != re.findall(neg_pat, s2):
        return True
    if ("允许" in s1 and "必须" in s2 and "必须" not in s1) or ("必须" in s1 and "允许" in s2 and "允许" not in s1):
        return True
    return False


def _is_overlap_frag(short_txt: str, full_txt: str) -> bool:
    """判断 short_txt 是否为 full_txt 在切片边缘被裁截的无冲突残影。"""
    if has_semantic_conflict(short_txt, full_txt):
        return False
    if len(short_txt) < len(full_txt) and short_txt[: max(2, len(short_txt) - 2)] in full_txt:
        return True
    return SequenceMatcher(None, short_txt, full_txt).ratio() >= 0.60


def merge_slices_dedup(slice_results: Sequence[Tuple[str, List[Dict[str, Any]]]]) -> List[Dict[str, Any]]:
    """
    合并多张切片识别结果，基于尾部与头部最佳锚点精准去除重叠重复行。
    特性：
    - 正常无冲突重叠：无缝保留新切片更完整的头部行；
    - 存在数值/否定词冲突时：公共无冲突行不重复，冲突行成对保留并附带 conflict_note / conflict_slices 供人工或 AI 核图。
    """
    all_lines: List[Dict[str, Any]] = []
    for _, lines in slice_results:
        if not lines:
            continue
        if not all_lines:
            all_lines.extend(lines)
            continue

        tail_n = min(12, len(all_lines))
        head_n = min(12, len(lines))
        best_cut_all = len(all_lines)
        best_start_new = 0
        best_score = 0
        best_conflict = None  # (match_count, -conflict_count, offset)

        for i in range(len(all_lines) - tail_n, len(all_lines)):
            for j in range(head_n):
                if (
                    not has_semantic_conflict(all_lines[i]["text"], lines[j]["text"])
                    and SequenceMatcher(None, all_lines[i]["text"], lines[j]["text"]).ratio() >= 0.78
                ):
                    m_cnt = 0
                    while i + m_cnt < len(all_lines) and j + m_cnt < len(lines):
                        if (
                            not has_semantic_conflict(all_lines[i + m_cnt]["text"], lines[j + m_cnt]["text"])
                            and SequenceMatcher(None, all_lines[i + m_cnt]["text"], lines[j + m_cnt]["text"]).ratio()
                            >= 0.75
                        ):
                            m_cnt += 1
                        else:
                            break

                    # 检查锚点前方即将跳过的对齐行，防止后锚点吞掉前方冲突
                    front_ok = True
                    front_conflict = False
                    if j > 0:
                        if i < j:
                            front_ok = False
                        else:
                            for k in range(1, j + 1):
                                pa = all_lines[i - k]["text"]
                                pb = lines[j - k]["text"]
                                if has_semantic_conflict(pa, pb):
                                    front_ok = False
                                    front_conflict = True
                                    break
                                if not _is_overlap_frag(pb, pa) and SequenceMatcher(None, pa, pb).ratio() < 0.75:
                                    front_ok = False
                                    break

                    # 检查锚点后方未匹配尾部，防止前锚点覆盖后续冲突
                    dist_to_end = len(all_lines) - (i + m_cnt)
                    back_ok = True
                    back_conflict = False
                    if dist_to_end > 0:
                        if (j + m_cnt) < len(lines) and has_semantic_conflict(
                            all_lines[i + m_cnt]["text"], lines[j + m_cnt]["text"]
                        ):
                            back_ok = False
                            back_conflict = True
                        elif dist_to_end > 1 or (j + m_cnt) >= len(lines):
                            back_ok = False
                        elif not _is_overlap_frag(all_lines[i + m_cnt]["text"], lines[j + m_cnt]["text"]):
                            back_ok = False

                    if front_ok and back_ok:
                        if m_cnt > best_score:
                            best_score = m_cnt
                            best_cut_all = i
                            best_start_new = j
                    elif (front_conflict or back_conflict) and i >= j:
                        offset = i - j
                        ov_len = min(len(lines), len(all_lines) - offset)
                        m_total = 0
                        c_total = 0
                        for b_idx in range(ov_len):
                            at = all_lines[offset + b_idx]["text"]
                            bt = lines[b_idx]["text"]
                            if not has_semantic_conflict(at, bt) and SequenceMatcher(None, at, bt).ratio() >= 0.75:
                                m_total += 1
                            elif has_semantic_conflict(at, bt):
                                c_total += 1
                        if m_total >= 1 and c_total >= 1:
                            cand = (m_total, -c_total, offset)
                            if best_conflict is None or cand[:2] > best_conflict[:2]:
                                best_conflict = cand

        if best_score >= 1:
            all_lines = all_lines[:best_cut_all] + lines[best_start_new:]
        elif best_conflict is not None:
            offset = best_conflict[2]
            ov_len = min(len(lines), len(all_lines) - offset)
            match_flags = [
                (
                    not has_semantic_conflict(all_lines[offset + b_idx]["text"], lines[b_idx]["text"])
                    and SequenceMatcher(None, all_lines[offset + b_idx]["text"], lines[b_idx]["text"]).ratio() >= 0.75
                )
                for b_idx in range(ov_len)
            ]
            last_match = max(idx for idx, ok in enumerate(match_flags) if ok)

            merged_tail = list(all_lines[:offset])
            for b_idx in range(last_match + 1):
                a_ln = all_lines[offset + b_idx]
                b_ln = lines[b_idx]
                if match_flags[b_idx]:
                    merged_tail.append(b_ln)
                else:
                    note = f"重叠冲突待核({a_ln['slice']}/{b_ln['slice']}: {a_ln['text'][:16]} vs {b_ln['text'][:16]})"
                    a_copy = dict(a_ln, conflict_note=note, conflict_slices=[a_ln["slice"], b_ln["slice"]])
                    b_copy = dict(b_ln, conflict_note=note, conflict_slices=[a_ln["slice"], b_ln["slice"]])
                    merged_tail.append(a_copy)
                    merged_tail.append(b_copy)

            rem_a = [dict(x) for x in all_lines[offset + last_match + 1 :]]
            rem_b = [dict(x) for x in lines[last_match + 1 :]]
            if rem_a and rem_b:
                a0, b0 = rem_a[0], rem_b[0]
                note = f"重叠冲突待核({a0['slice']}/{b0['slice']}: {a0['text'][:16]} vs {b0['text'][:16]})"
                a0["conflict_note"] = note
                a0["conflict_slices"] = [a0["slice"], b0["slice"]]
                b0["conflict_note"] = note
                b0["conflict_slices"] = [a0["slice"], b0["slice"]]
            merged_tail.extend(rem_a)
            merged_tail.extend(rem_b)
            all_lines = merged_tail
        else:
            all_lines.extend(lines)
    return all_lines


def copy_to_clipboard_win(text: str) -> bool:
    """使用 Windows 原生 Unicode 剪贴板 API 写入文本（64 位安全声明，中文零乱码）。"""
    if sys.platform != "win32":
        return False
    CF_UNICODETEXT = 13
    GMEM_MOVEABLE = 0x0002

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_bool
    user32.EmptyClipboard.argtypes = []
    user32.EmptyClipboard.restype = ctypes.c_bool
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = ctypes.c_bool

    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_bool
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.restype = ctypes.c_void_p

    raw = (text + "\x00").encode("utf-16-le")
    hglobal = kernel32.GlobalAlloc(GMEM_MOVEABLE, len(raw))
    if not hglobal:
        return False
    ptr = kernel32.GlobalLock(hglobal)
    if not ptr:
        kernel32.GlobalFree(hglobal)
        return False
    try:
        ctypes.memmove(ptr, raw, len(raw))
    finally:
        kernel32.GlobalUnlock(hglobal)

    # 剪贴板偶尔被其他程序短暂占用，最多重试 5 次
    opened = False
    for _ in range(5):
        if user32.OpenClipboard(None):
            opened = True
            break
        time.sleep(0.05)
    if not opened:
        kernel32.GlobalFree(hglobal)
        return False

    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(CF_UNICODETEXT, hglobal):
            kernel32.GlobalFree(hglobal)
            return False
        # SetClipboardData 成功后内存所有权转移给系统，禁止释放
        return True
    finally:
        user32.CloseClipboard()


def run_ocr_on_slices(
    slices: Sequence[Dict[str, Any]],
    *,
    force_cpu: bool = False,
    require_gpu: bool = False,
    max_width: int = 960,
    detect_markers: bool = False,
    filter_status_bar: bool = True,
    rec_batch_num: int = 32,
) -> Dict[str, Any]:
    """执行整批切片 OCR 与防冲突去重，返回完整结构化结果字典。"""
    t0 = time.perf_counter()
    total = len(slices)
    if total == 0:
        raise ValueError("待识别切片列表为空。")

    tasks = [
        (s["name"], s["img"], idx, total, max_width, detect_markers, filter_status_bar)
        for idx, s in enumerate(slices)
    ]

    backend_label = "CPU(多进程)"
    slice_results = None

    if not force_cpu:
        try:
            import onnxruntime as ort

            providers = ort.get_available_providers()
            if "DmlExecutionProvider" in providers:
                logging.getLogger("OrtInferSession").setLevel(logging.WARNING)
                from rapidocr_onnxruntime import RapidOCR

                gpu_ocr = RapidOCR(
                    use_cls=False,
                    det_use_dml=True,
                    rec_use_dml=True,
                    rec_batch_num=rec_batch_num,
                )
                slice_results = [ocr_single_slice(t, ocr=gpu_ocr) for t in tasks]
                backend_label = "GPU(DirectML)"
            elif require_gpu:
                raise RuntimeError(f"当前 onnxruntime 未检测到 DmlExecutionProvider（已安装：{providers}）")
        except Exception as exc:
            if require_gpu:
                raise
            print(f"[提示] DirectML GPU 加速初始化回退至 CPU：{exc}", file=sys.stderr)
            slice_results = None

    if slice_results is None:
        workers = min(8, os.cpu_count() or 4, total)
        if workers <= 1:
            _init_cpu_worker()
            slice_results = [ocr_single_slice(tasks[0], ocr=_CPU_OCR)]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_init_cpu_worker) as ex:
                slice_results = list(ex.map(ocr_single_slice, tasks))

    t_ocr = time.perf_counter()
    lines = merge_slices_dedup(slice_results)
    t_end = time.perf_counter()

    conflicts = []
    seen_notes = set()
    for ln in lines:
        note = ln.get("conflict_note")
        if note and note not in seen_notes:
            seen_notes.add(note)
            conflicts.append(note)

    return {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "backend": backend_label,
        "slice_count": total,
        "line_count": len(lines),
        "ocr_seconds": round(t_ocr - t0, 3),
        "total_seconds": round(t_end - t0, 3),
        "conflicts": conflicts,
        "lines": lines,
    }


def format_result_text(
    result: Dict[str, Any],
    *,
    include_header: bool = True,
    detect_markers: bool = False,
    low_conf_threshold: float = 0.85,
) -> str:
    """将结构化识别结果格式化为干净易读的纯文本。"""
    out_lines: List[str] = []
    if include_header:
        out_lines.append(
            f"生成时间: {result['generated_at']} | 后端: {result['backend']} | "
            f"切片数: {result['slice_count']} | 行数: {result['line_count']} | "
            f"OCR耗时: {result['ocr_seconds']:.2f}s | 总耗时: {result['total_seconds']:.2f}s"
        )
        if result["conflicts"]:
            out_lines.append("警告: 检测到切片接缝语义冲突，请优先核对对应切片原图：")
            for c in result["conflicts"]:
                out_lines.append(f"  - {c}")
        out_lines.append("=" * 60)

    marker_prefix = {"RADIO": "○ ", "CHECK": "□ ", "ALPHA": ""}
    for ln in result["lines"]:
        prefix = marker_prefix.get(ln.get("marker", ""), "") if detect_markers else ""
        suffix_tags = []
        if ln.get("conflict_note"):
            suffix_tags.append(ln["conflict_note"])
        elif float(ln.get("score", 1.0)) < low_conf_threshold:
            suffix_tags.append(f"低置信度:{ln['slice']}:{ln['score']:.2f}")
        tag_str = f"  [{' | '.join(suffix_tags)}]" if suffix_tags else ""
        out_lines.append(f"{prefix}{ln['text']}{tag_str}")

    return "\n".join(out_lines) + "\n"


def atomic_write_utf8(path: str, content: str) -> None:
    """使用纯 UTF-8 LF 原子写入目标文件，避免并发或异常中断产生半截文件。"""
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    os.replace(tmp_path, path)


def _collect_slices_from_inputs(
    inputs: Sequence[str],
    save_slices_dir: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """根据输入参数（切片目录或一张/多张原图）准备待识别切片，必要时落盘保存切片与 manifest.txt。"""
    if len(inputs) == 1 and os.path.isdir(inputs[0]):
        return load_verified_slice_dir(inputs[0])

    all_slices: List[Dict[str, Any]] = []
    manifest_lines = [f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}"]
    next_idx = 1

    for raw_p in inputs:
        if not os.path.isfile(raw_p):
            raise FileNotFoundError(f"输入文件不存在：{raw_p}")
        ext = os.path.splitext(raw_p)[1].lower()
        if ext not in SUPPORTED_EXTS:
            raise ValueError(f"不支持的图片格式（{ext}）：{raw_p}")
        img = imread_unicode(raw_p)
        if img is None:
            raise RuntimeError(f"无法解码图片文件：{raw_p}")
        part_slices, part_manifest = slice_image_bgr(img, os.path.basename(raw_p), start_index=next_idx)
        all_slices.extend(part_slices)
        manifest_lines.extend(part_manifest)
        next_idx += len(part_slices)

    if save_slices_dir:
        os.makedirs(save_slices_dir, exist_ok=True)
        for old_png in glob.glob(os.path.join(save_slices_dir, "*.png")):
            os.remove(old_png)
        for s in all_slices:
            imwrite_png_unicode(os.path.join(save_slices_dir, s["name"]), s["img"])
        manifest_lines.append(f"总切片数: {len(all_slices)}")
        atomic_write_utf8(os.path.join(save_slices_dir, "manifest.txt"), "\n".join(manifest_lines) + "\n")

    return all_slices


def build_arg_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="long_ocr.py",
        description="Windows 本地离线 GPU（DirectML + RapidOCR）长图/截图极速转文字工具",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="输入图片路径（支持多张长图），或包含已切片 PNG 与 manifest.txt 的目录路径",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="输出格式：text（默认纯文本）或 json（结构化坐标/置信度/冲突告警）",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="输出文件路径（UTF-8 LF 原子写入）；省略时打印至标准输出",
    )
    parser.add_argument(
        "--save-slices",
        default=None,
        help="将自动切出的无损高清切片与 manifest.txt 保存到指定目录，便于人工或 AI 核图兜底",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="识别完成后自动将纯文本结果复制到 Windows 系统剪贴板",
    )
    parser.add_argument(
        "--detect-markers",
        action="store_true",
        help="开启 OpenCV 像素几何识别，区分行首单选圆圈（○）、多选方框（□）与字母选项",
    )
    parser.add_argument(
        "--no-header",
        action="store_true",
        help="text 模式下隐藏顶部耗时/切片统计头，仅输出纯正文",
    )
    parser.add_argument(
        "--no-status-bar-filter",
        action="store_true",
        help="禁用首片顶栏（y<95）手机状态栏过滤",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=960,
        help="超宽图片识别缩放上限像素（默认 960，设为 0 则完全不缩放）",
    )
    parser.add_argument(
        "--low-conf",
        type=float,
        default=0.85,
        help="低于该置信度的行在 text 输出尾部附带待核提示（默认 0.85，设为 0 关闭）",
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--cpu", action="store_true", help="强制使用 CPU 多进程，不启用 DirectML GPU")
    mode_grp.add_argument("--gpu", action="store_true", help="强制要求 DirectML GPU，不可用时报错退出")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        slices = _collect_slices_from_inputs(args.inputs, save_slices_dir=args.save_slices)
        result = run_ocr_on_slices(
            slices,
            force_cpu=args.cpu,
            require_gpu=args.gpu,
            max_width=args.max_width,
            detect_markers=args.detect_markers,
            filter_status_bar=not args.no_status_bar_filter,
        )
    except Exception as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1

    text_body = format_result_text(
        result,
        include_header=not args.no_header,
        detect_markers=args.detect_markers,
        low_conf_threshold=args.low_conf,
    )
    out_content = (
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        if args.format == "json"
        else text_body
    )

    if args.output:
        atomic_write_utf8(args.output, out_content)
        print(
            f"[完成] 后端: {result['backend']} | 切片: {result['slice_count']} | "
            f"行数: {result['line_count']} | OCR: {result['ocr_seconds']:.2f}s | "
            f"总耗时: {result['total_seconds']:.2f}s | 输出: {args.output}"
        )
    else:
        sys.stdout.write(out_content)

    if args.copy:
        # 无论文件格式为何，写入剪贴板的均为最易粘贴的纯正文（无统计头时更清爽）
        clip_text = format_result_text(
            result,
            include_header=False,
            detect_markers=args.detect_markers,
            low_conf_threshold=0.0,
        )
        if copy_to_clipboard_win(clip_text):
            print("[剪贴板] 识别结果已自动复制，可直接 Ctrl+V 粘贴。", file=sys.stderr)
        else:
            print("[警告] 写入系统剪贴板失败（结果文件已正常保留）。", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
