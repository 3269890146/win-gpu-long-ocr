---
name: win-gpu-long-ocr
description: 在 Windows 上调用本地离线 GPU（DirectML + RapidOCR）极速识别长截图、多图或剪贴板图片为纯文本或 JSON；自动无损重叠切片并执行数值/否定词双向防冲突去重。当用户要求快速把本地图片、超长截图或剪贴板截图转成文字，或需要避免聊天框上传长图被压缩发糊时触发。
---

# Win GPU Long OCR 本地离线 GPU 极速识字技能

本技能驱动当前仓库根目录下的 `src/long_ocr.py` 与 `scripts/ocr_tool.ps1`，在 Windows 本地利用 DirectML 显卡加速（自动兼容 NVIDIA / AMD / Intel 显卡，无 GPU 自动降级 CPU 多进程）快速将单张图片、超长截图或系统剪贴板图片转为准确文字。

## 一、快速定位与环境检查

1. **确定工具根目录 `<REPO_DIR>`**：
   - 若作为插件安装：为本 `SKILL.md` 向上两级目录（即包含 `plugin.json`、`src/long_ocr.py` 与 `scripts/` 的目录）；
   - 若直接克隆源码使用：为仓库根目录。
2. **检查本地 Python 虚拟环境**：
   - 优先使用 `<REPO_DIR>\.venv\Scripts\python.exe -B`；
   - 若 `.venv` 尚未初始化，先引导或运行一次 `<REPO_DIR>\scripts\setup_env.ps1` 完成离线依赖安装（建议 Python 3.10–3.12）。

## 二、标准调用方式

### 1. 直接识别本地单张/多张图片（推荐 Agent 调用）

```powershell
& "<REPO_DIR>\.venv\Scripts\python.exe" -B "<REPO_DIR>\src\long_ocr.py" "<图片路径1>" ["<图片路径2>"] --format text --save-slices "<切片输出目录>" --output "<结果文本路径>"
```

常用可选参数：
- `--format json`：输出结构化 JSON（包含每行坐标、置信度、来源切片、单多选标记与接缝冲突告警）；
- `--detect-markers`：开启 OpenCV 像素几何单多选图标识别（自动区分行首单选圆圈 `○`、多选方框 `□` 与 `A./B.` 选项）；
- `--copy`：识别完成后直接将结果纯文本写入 Windows 系统剪贴板（UTF-16 无乱码）；
- `--max-width 960`：超宽截图等比缩放上限（默认 `960`，设 `0` 则禁用缩放）；
- `--cpu`：强制使用 CPU 多进程，不调用 DirectML GPU；
- `--no-header`：输出纯正文，不带耗时/切片统计头。

### 2. 直接识别 Windows 剪贴板里的截图（无须先保存文件）

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -STA -File "<REPO_DIR>\scripts\ocr_tool.ps1"
```

- 识别完成后，切片与结果文本默认落在 `<REPO_DIR>\output\`（可通过环境变量 `LONG_OCR_OUT_DIR` 指定），并自动把识别出的文字复制到剪贴板。

## 三、AI 复核防错准则（必须遵守）

1. **接缝冲突告警必看原切片**：若输出中出现 `[重叠冲突待核(01.png/02.png: ...)]`，说明两张相邻切片在拼缝处的数值或否定词（如 `10 vs 100`、`允许 vs 不允许`）识别不一致，必须优先查阅对应的高清切片 PNG 核实原图再下结论，绝不猜测。
2. **低置信度行按需核图**：若关键数字、公式或专有名词置信度偏低（`< 0.85`），可仅打开对应单张切片 PNG 复核，无需把整张超长图塞进上下文。
3. **无图或失败不复用旧结果**：工具在每次运行前会严格清理旧结果文件；若返回非零退出码，直接向用户报错原因，禁止读取历史残留文本。
