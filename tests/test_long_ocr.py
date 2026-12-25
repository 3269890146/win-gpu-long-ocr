# -*- coding: utf-8 -*-
"""
win-gpu-long-ocr 自动化回归与端到端实测脚本（零外部私有素材依赖）。
用途：
1. 验证超长图无损重叠切片几何规则（常规短图直出 + 超长图多片重叠 + 末片防碎回拉）；
2. 验证前后双向数值/否定词语义冲突守卫（防止拼缝静默吞错、公共行零重复、标出双切片告警）；
3. 验证无回溯条款号保护与无损选项文本清洗（护住 B.1.25mm / 0.9mm / 0分 / OEM）；
4. 动态生成一张高清合成超长图，端到端实测 CLI（DirectML GPU 优先 / CPU 自动回退）切片、去重与 TXT/JSON 输出。
"""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

import long_ocr  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def test_slice_geometry() -> None:
    """测试 1：常规图直出与超长图重叠切片几何规则。"""
    short_img = np.full((800, 800, 3), 255, dtype=np.uint8)
    s_short, m_short = long_ocr.slice_image_bgr(short_img, "short.png")
    assert len(s_short) == 1 and s_short[0]["name"] == "01.png", f"短图应原样直出: {len(s_short)}"
    assert "未切片" in m_short[0]

    long_img = np.full((3200, 860, 3), 255, dtype=np.uint8)
    s_long, m_long = long_ocr.slice_image_bgr(long_img, "long.png")
    assert len(s_long) >= 4, f"3200px 超长图切片数异常: {len(s_long)}"
    assert s_long[0]["y0"] == 0 and s_long[-1]["y1"] == 3200
    # 检查相邻切片存在有效垂直重叠（>= 90px）
    for prev_s, cur_s in zip(s_long, s_long[1:]):
        ov = prev_s["y1"] - cur_s["y0"]
        assert ov >= 90, f"相邻切片重叠不足: {ov}px"
    assert len(m_long) == len(s_long)
    print(f"[PASS] 1. 长图无损重叠切片测试通过（860x3200 -> {len(s_long)} 片）")


def test_dedup_conflict_guard() -> None:
    """测试 2：前后双向语义冲突守卫与无冲突去重。"""
    def mk_ln(sl: str, txt: str, y: int) -> dict:
        return {
            "slice": sl,
            "x": 60,
            "x1": 500,
            "y": y,
            "y1": y + 24,
            "h": 24,
            "marker": "",
            "weak_marker": False,
            "raw_text": txt,
            "text": txt,
            "score": 0.99,
        }

    # 1) 小数点偶然空格差应正常去重，不产生重复行
    res_ok = long_ocr.merge_slices_dedup([
        ("01.png", [mk_ln("01.png", "壁厚至少为0.9mm和2.3mm", 700), mk_ln("01.png", "第二公共行", 740)]),
        ("02.png", [mk_ln("02.png", "壁厚至少为0. 9mm和2. 3mm", 40), mk_ln("02.png", "第二公共行", 80), mk_ln("02.png", "新内容行", 120)]),
    ])
    assert len(res_ok) == 3, f"正常重叠未去重: {[x['text'] for x in res_ok]}"

    # 2) 后锚点不得跳过前方数值冲突（150mm vs 250mm），且公共项 10mm / 20mm 不重复
    res_num = long_ocr.merge_slices_dedup([
        ("01.png", [mk_ln("01.png", "10mm", 660), mk_ln("01.png", "150mm", 700), mk_ln("01.png", "20mm", 740)]),
        ("02.png", [mk_ln("02.png", "10mm", 40), mk_ln("02.png", "250mm", 80), mk_ln("02.png", "20mm", 120), mk_ln("02.png", "40mm", 160)]),
    ])
    txts_num = [x["text"] for x in res_num]
    assert txts_num == ["10mm", "150mm", "250mm", "20mm", "40mm"], f"数值冲突保留或顺序异常: {txts_num}"
    assert any("重叠冲突待核(01.png/02.png" in x.get("conflict_note", "") for x in res_num)

    # 3) 否定极性词冲突（允许使用 vs 不允许使用）禁止覆盖
    res_neg = long_ocr.merge_slices_dedup([
        ("01.png", [mk_ln("01.png", "公共起行", 700), mk_ln("01.png", "允许使用快拆接头", 740)]),
        ("02.png", [mk_ln("02.png", "公共起行", 40), mk_ln("02.png", "不允许使用快拆接头", 80)]),
    ])
    txts_neg = [x["text"] for x in res_neg]
    assert txts_neg == ["公共起行", "允许使用快拆接头", "不允许使用快拆接头"], f"否定词冲突处理异常: {txts_neg}"
    assert any("01.png/02.png" in x.get("conflict_note", "") for x in res_neg)
    print("[PASS] 2. 前后双向数值与否定词防冲突去重测试通过")


def test_marker_and_clean() -> None:
    """测试 3：无回溯条款号保护与选项文本无损清洗。"""
    blank = np.full((120, 400), 255, dtype=np.uint8)
    box = [[40, 40], [200, 40], [200, 62], [40, 62]]

    for opt in ("A.10mm", "B.1.25mm", "B.1.5 mm", "C.15%", "D.20mm", "E. 以上均正确"):
        mk, _ = long_ocr.detect_leading_marker_info(blank, box, opt)
        assert mk == "ALPHA", f"数字选项被误伤: {opt} -> {mk}"

    for rule_id in ("A.1.1 总则", "B.3.5.1 保护要求", "C.3.9 评分标准", "A.1 管理规定"):
        mk, _ = long_ocr.detect_leading_marker_info(blank, box, rule_id)
        assert mk == "", f"条款号被误判为选项: {rule_id} -> {mk}"

    clean_cases = [
        ("0.9mm", "RADIO", "0.9mm"),
        ("0分", "RADIO", "0分"),
        ("OEM原厂件", "RADIO", "OEM原厂件"),
        ("O2传感器", "RADIO", "O2传感器"),
        ("O15mm", "RADIO", "15mm"),
        ("○允许使用", "RADIO", "允许使用"),
        ("0允许使用", "RADIO", "允许使用"),
    ]
    for raw, mk, exp in clean_cases:
        got = long_ocr.clean_option_text(raw, mk)
        assert got == exp, f"清洗结果不符: ({raw}, {mk}) -> {got}, 期望 {exp}"
    print("[PASS] 3. 条款号保护与选项文本无损清洗测试通过")


def _build_synthetic_long_image(out_png: str) -> list:
    """动态渲染一张包含 18 行中英文与数字的高清合成超长图（860x2600），用于真机 OCR 端到端测试。"""
    expected_tokens = []

    # 优先使用 Pillow + Windows 微软雅黑/黑体渲染接近真实屏幕截图的中英文混排长图
    font_path = None
    for cand in (
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "msyh.ttc"),
        os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts", "simhei.ttf"),
    ):
        if os.path.isfile(cand):
            font_path = cand
            break

    if font_path is not None:
        try:
            from PIL import Image, ImageDraw, ImageFont

            canvas = Image.new("RGB", (860, 2600), (255, 255, 255))
            draw = ImageDraw.Draw(canvas)
            font = ImageFont.truetype(font_path, 30)
            y = 120
            for idx in range(1, 19):
                token = f"第{idx:02d}条"
                val = f"{idx * 10}mm"
                line_text = f"{token}：本地 GPU 离线长图识字测试，参数 {val}"
                draw.text((48, y), line_text, fill=(20, 20, 20), font=font)
                expected_tokens.append((token, val))
                y += 135
            canvas.save(out_png, format="PNG")
            return expected_tokens
        except Exception:
            expected_tokens.clear()

    # 无中文字体时的纯 OpenCV 兜底
    img = np.full((2600, 860, 3), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 140
    for idx in range(1, 19):
        token = f"ITEM-{idx:02d}"
        val = f"{idx * 10}MM"
        line_text = f"{token}: WIN GPU FAST TEXT TEST {val}"
        cv2.putText(img, line_text, (48, y), font, 0.95, (15, 15, 15), 2, cv2.LINE_AA)
        expected_tokens.append((token, val))
        y += 135
    long_ocr.imwrite_png_unicode(out_png, img)
    return expected_tokens


def test_e2e_cli_ocr() -> None:
    """测试 4：端到端命令行实测（自动长图切片 + DirectML GPU / CPU OCR + 去重 + TXT & JSON 输出）。"""
    tmp_dir = os.path.join(ROOT, ".tmp", "test_e2e")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir)
    os.makedirs(tmp_dir, exist_ok=True)

    try:
        src_png = os.path.join(tmp_dir, "synthetic_long.png")
        slices_dir = os.path.join(tmp_dir, "slices")
        txt_out = os.path.join(tmp_dir, "result.txt")
        json_out = os.path.join(tmp_dir, "result.json")

        expected_tokens = _build_synthetic_long_image(src_png)

        env = os.environ.copy()
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = os.path.join(ROOT, ".tmp")

        cp_txt = subprocess.run(
            [
                sys.executable,
                "-B",
                os.path.join(ROOT, "src", "long_ocr.py"),
                src_png,
                "--save-slices",
                slices_dir,
                "--output",
                txt_out,
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert cp_txt.returncode == 0, f"TXT CLI 失败:\n{cp_txt.stdout}\n{cp_txt.stderr}"
        assert os.path.isfile(txt_out) and os.path.isfile(os.path.join(slices_dir, "manifest.txt"))

        with open(txt_out, encoding="utf-8") as f:
            txt_content = f.read()
        assert "\r\n" not in txt_content, "输出文本应为纯 LF 换行"

        # 复测从已切片目录直接读取并输出 JSON
        cp_json = subprocess.run(
            [
                sys.executable,
                "-B",
                os.path.join(ROOT, "src", "long_ocr.py"),
                slices_dir,
                "--format",
                "json",
                "--output",
                json_out,
            ],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert cp_json.returncode == 0, f"JSON CLI 失败:\n{cp_json.stdout}\n{cp_json.stderr}"

        with open(json_out, encoding="utf-8") as f:
            data = json.load(f)

        assert data["slice_count"] >= 3, f"切片数量异常: {data['slice_count']}"
        joined = "\n".join(ln["text"] for ln in data["lines"]).upper()
        for token, val in expected_tokens:
            tk_u = token.upper()
            val_u = val.upper()
            assert tk_u in joined and val_u in joined, f"缺失识别项 {token}/{val}，实际内容:\n{joined}"
            # 验证重叠去重未产生重复行
            assert joined.count(tk_u) == 1, f"检测到重复行 {token}，去重异常:\n{joined}"

        print(
            f"[PASS] 4. 端到端合成长图实测通过（后端: {data['backend']} | 切片: {data['slice_count']} | "
            f"18/18 行完整且零重复 | OCR耗时: {data['ocr_seconds']:.2f}s）"
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> int:
    test_slice_geometry()
    test_dedup_conflict_guard()
    test_marker_and_clean()
    test_e2e_cli_ocr()
    print("\nALL_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
