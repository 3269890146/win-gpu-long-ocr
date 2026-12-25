# -*- coding: utf-8 -*-
<#
.SYNOPSIS
    一键初始化 win-gpu-long-ocr 独立 Python 虚拟环境（DirectML GPU + RapidOCR）。
.DESCRIPTION
    自动探测本机 64 位 Python 3.10–3.12，在仓库根目录创建独立 .venv，
    临时目录定向至项目内 .tmp（减少系统盘垃圾），安装 requirements.txt 并自检 DirectML GPU 提供程序。
#>
param(
    [string]$PythonExe,
    [switch]$UseTsinghuaMirror
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $RepoRoot '.venv'
$TmpDir = Join-Path $RepoRoot '.tmp'
$ReqFile = Join-Path $RepoRoot 'requirements.txt'

if (-not (Test-Path -LiteralPath $TmpDir)) {
    New-Item -ItemType Directory -Path $TmpDir -Force | Out-Null
}
$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:TMPDIR = $TmpDir

function Resolve-CompatiblePython {
    param([string]$UserPy)
    if ($UserPy) {
        if (-not (Test-Path -LiteralPath $UserPy)) {
            throw "指定的 Python 路径不存在：$UserPy"
        }
        return @{ Cmd = $UserPy; Args = @() }
    }

    # 优先通过 py 启动器寻找 Python 3.12 / 3.11 / 3.10（onnxruntime-directml 预编译 wheel 最稳）
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($ver in @('-3.12', '-3.11', '-3.10')) {
            try {
                $out = & py $ver -c "import sys, struct; print(f'{sys.version_info.major}.{sys.version_info.minor}|{struct.calcsize(\"P\")*8}')" 2>$null
                if ($LASTEXITCODE -eq 0 -and $out -match '\|64$') {
                    return @{ Cmd = 'py'; Args = @($ver) }
                }
            } catch {}
        }
    }

    if (Get-Command python -ErrorAction SilentlyContinue) {
        $verInfo = & python -c "import sys, struct; print(f'{sys.version_info.major}.{sys.version_info.minor}|{struct.calcsize(\"P\")*8}')" 2>$null
        if ($LASTEXITCODE -eq 0) {
            if ($verInfo -match '^3\.(10|11|12)\|64$') {
                return @{ Cmd = 'python'; Args = @() }
            }
            Write-Host "[警告] 检测到系统默认 Python 为 $verInfo；onnxruntime-directml 推荐使用 64 位 Python 3.10–3.12，若安装失败请用 -PythonExe 指定 Python 3.12。" -ForegroundColor Yellow
            return @{ Cmd = 'python'; Args = @() }
        }
    }

    throw "未检测到可用的 Python，请先安装 64 位 Python 3.12（https://www.python.org/downloads/windows/）。"
}

Write-Host "[1/3] 正在检测兼容的 64 位 Python..." -ForegroundColor Cyan
$pySpec = Resolve-CompatiblePython -UserPy $PythonExe

if (-not (Test-Path -LiteralPath (Join-Path $VenvDir 'Scripts\python.exe'))) {
    Write-Host "[2/3] 正在创建独立虚拟环境：$VenvDir" -ForegroundColor Cyan
    & $pySpec.Cmd @($pySpec.Args) -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) { throw "创建虚拟环境失败。" }
} else {
    Write-Host "[2/3] 已存在虚拟环境，直接增量更新依赖：$VenvDir" -ForegroundColor Cyan
}

$VenvPy = Join-Path $VenvDir 'Scripts\python.exe'
$pipArgs = @('-B', '-m', 'pip', 'install', '--no-cache-dir', '-r', $ReqFile)
if ($UseTsinghuaMirror) {
    $pipArgs += @('-i', 'https://pypi.tuna.tsinghua.edu.cn/simple')
}

Write-Host "[3/3] 正在安装 DirectML GPU 与 RapidOCR 离线依赖（禁用缓存）..." -ForegroundColor Cyan
& $VenvPy @pipArgs
if ($LASTEXITCODE -ne 0) { throw "依赖安装失败，可尝试加参数 -UseTsinghuaMirror 或改用 Python 3.12 重试。" }

Write-Host ""
Write-Host "[自检] 正在核验 DirectML GPU 推理后端与 RapidOCR..." -ForegroundColor Cyan
& $VenvPy -B -c "import onnxruntime as ort, rapidocr_onnxruntime, cv2; ps = ort.get_available_providers(); print('ONNX Providers:', ps); print('DirectML GPU Ready:', 'DmlExecutionProvider' in ps)"
if ($LASTEXITCODE -ne 0) { throw "环境自检失败。" }

Write-Host ""
Write-Host "初始化成功！下一步可运行 scripts\create_shortcut.ps1 在桌面生成一键快捷方式。" -ForegroundColor Green
