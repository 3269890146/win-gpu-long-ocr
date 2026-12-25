# -*- coding: utf-8 -*-
<#
.SYNOPSIS
    Windows GPU 长图/截图一键转文字总控脚本（支持文件拖拽、双击读取剪贴板、命令行直调）。
.DESCRIPTION
    工作原理：
    1. 支持直接拖拽 1 张或多张长截图文件到脚本/桌面快捷方式上；
    2. 无文件参数时自动读取 Windows 剪贴板中的截图或复制的图片文件；
    3. 严格失效旧结果与旧切片（防止文件锁定混入旧图），调用本地 DirectML GPU RapidOCR 极速转文字；
    4. 输出纯 UTF-8 文本与高清切片至 output\ 目录，并默认自动复制识别文本到剪贴板。
#>
[CmdletBinding(PositionalBinding = $false)]
param(
    [string]$OutputDir,
    [switch]$DetectMarkers,
    [switch]$Json,
    [switch]$NoClipboard,
    [switch]$NoHeader,
    [switch]$Cpu,
    [switch]$NoPause,
    [Parameter(Position = 0, ValueFromRemainingArguments = $true)]
    [string[]]$InputFiles
)

$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName System.Drawing
Add-Type -AssemblyName System.Windows.Forms

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OutDir = if ($OutputDir) {
    $OutputDir
} elseif ($env:LONG_OCR_OUT_DIR) {
    $env:LONG_OCR_OUT_DIR
} else {
    Join-Path $RepoRoot 'output'
}
$SlicesDir = Join-Path $OutDir 'slices'
$TmpDir = Join-Path $RepoRoot '.tmp'

foreach ($d in @($OutDir, $SlicesDir, $TmpDir)) {
    if (-not (Test-Path -LiteralPath $d)) {
        New-Item -ItemType Directory -Path $d -Force | Out-Null
    }
}

# 严格删除辅助函数：禁止吞掉被占用文件的删除错误
function Remove-FileStrict {
    param([string]$TargetPath)
    if (-not (Test-Path -LiteralPath $TargetPath)) { return $true }
    try {
        Remove-Item -LiteralPath $TargetPath -Force -ErrorAction Stop
    } catch {
        return $false
    }
    return (-not (Test-Path -LiteralPath $TargetPath))
}

function Pause-IfInteractive {
    param([int]$Seconds = 2)
    if (-not $NoPause) {
        Start-Sleep -Seconds $Seconds
    }
}

$ResultFile = if ($Json) { Join-Path $OutDir 'result.json' } else { Join-Path $OutDir 'result.txt' }
foreach ($oldOut in @(
    (Join-Path $OutDir 'result.txt'),
    (Join-Path $OutDir 'result.txt.tmp'),
    (Join-Path $OutDir 'result.json'),
    (Join-Path $OutDir 'result.json.tmp')
)) {
    if (-not (Remove-FileStrict -TargetPath $oldOut)) {
        Write-Host "[错误] 无法清理旧结果文件（可能正被占用）：$oldOut" -ForegroundColor Red
        Pause-IfInteractive 3
        exit 1
    }
}

function Save-SlicedImage {
    param(
        [System.Drawing.Image]$Img,
        [string]$SourceLabel,
        [int]$ImgIndex,
        [ref]$ManifestLines,
        [ref]$TotalSlices,
        [ref]$CreatedPngs
    )

    $w = $Img.Width
    $h = $Img.Height
    $ratio = [double]$h / [double][Math]::Max(1, $w)

    if ($w -lt 450) {
        Write-Host "[提示] 图片 #$ImgIndex 宽度仅 $w px（高 $h px），若来源为聊天软件，请确认已复制「原图」。" -ForegroundColor Yellow
    }

    if ($ratio -le 1.6) {
        $TotalSlices.Value++
        $fileName = ('{0:D2}.png' -f $TotalSlices.Value)
        $savePath = Join-Path $SlicesDir $fileName
        $Img.Save($savePath, [System.Drawing.Imaging.ImageFormat]::Png)
        $CreatedPngs.Value += $fileName
        $ManifestLines.Value += "$fileName | 来源: $SourceLabel | 原图 ${w}x${h} | 未切片(原画质直出)"
        Write-Host "  -> $fileName (${w}x${h}, 原图直出)" -ForegroundColor Green
        return
    }

    # 智能长图重叠切片：片高约 1.15 倍宽、上下保留约 14% 重叠防腰斩文字行
    $sliceH = [int][Math]::Round($w * 1.15)
    if ($sliceH -lt 600) { $sliceH = 600 }
    if ($sliceH -gt 1500) { $sliceH = 1500 }

    $overlap = [int][Math]::Round($w * 0.14)
    if ($overlap -lt 90) { $overlap = 90 }
    if ($overlap -gt 200) { $overlap = 200 }

    $step = $sliceH - $overlap
    $y = 0
    $part = 0

    while ($y -lt $h) {
        $part++
        $curH = [Math]::Min($sliceH, $h - $y)
        if ($y -gt 0 -and $curH -lt [int]($sliceH * 0.30)) {
            $y = [Math]::Max(0, $h - [int]($sliceH * 0.65))
            $curH = $h - $y
        }

        $bmp = New-Object System.Drawing.Bitmap($w, $curH, [System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
        try {
            $g = [System.Drawing.Graphics]::FromImage($bmp)
            try {
                $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
                $g.CompositingQuality = [System.Drawing.Drawing2D.CompositingQuality]::HighQuality
                $srcRect = New-Object System.Drawing.Rectangle(0, $y, $w, $curH)
                $dstRect = New-Object System.Drawing.Rectangle(0, 0, $w, $curH)
                $g.DrawImage($Img, $dstRect, $srcRect, [System.Drawing.GraphicsUnit]::Pixel)
            } finally {
                $g.Dispose()
            }

            $TotalSlices.Value++
            $fileName = ('{0:D2}.png' -f $TotalSlices.Value)
            $savePath = Join-Path $SlicesDir $fileName
            $bmp.Save($savePath, [System.Drawing.Imaging.ImageFormat]::Png)
            $CreatedPngs.Value += $fileName
            $yEnd = $y + $curH
            $ManifestLines.Value += "$fileName | 来源: $SourceLabel | 原图 ${w}x${h} | 第${part}片 y=${y}..${yEnd} (${w}x${curH})"
            Write-Host "  -> $fileName (y=${y}..${yEnd}, ${w}x${curH})" -ForegroundColor Green
        } finally {
            $bmp.Dispose()
        }

        if (($y + $curH) -ge $h) { break }
        $y += $step
    }
}

$manifest = @("生成时间: $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')")
$createdPngs = @()
$totalSlices = 0
$imgIdx = 0
$loadedImgs = New-Object System.Collections.Generic.List[object]

try {
    if ($InputFiles -and $InputFiles.Count -gt 0) {
        Write-Host "模式：文件输入（共 $($InputFiles.Count) 个）" -ForegroundColor Cyan
        $invalidFiles = @()
        $fileQueue = New-Object System.Collections.Generic.List[string]
        foreach ($f in $InputFiles) {
            if ($f -and (Test-Path -LiteralPath $f -PathType Leaf)) {
                $fileQueue.Add($f)
            } else {
                $invalidFiles += $f
            }
        }
        if ($invalidFiles.Count -gt 0 -or $fileQueue.Count -eq 0) {
            Write-Host "[错误] 以下文件路径无效或不存在：$($invalidFiles -join ', ')" -ForegroundColor Red
            Pause-IfInteractive 3
            exit 1
        }
        foreach ($filePath in $fileQueue) {
            $rawImg = $null
            try {
                $rawImg = [System.Drawing.Image]::FromFile($filePath)
                $clone = New-Object System.Drawing.Bitmap($rawImg)
                $loadedImgs.Add(@{ Img = $clone; Label = (Split-Path $filePath -Leaf) })
            } catch {
                Write-Host "[错误] 无法解码图片文件：$filePath ($($_.Exception.Message))" -ForegroundColor Red
                Pause-IfInteractive 3
                exit 1
            } finally {
                if ($rawImg) { $rawImg.Dispose() }
            }
        }
    } else {
        if ([System.Windows.Forms.Clipboard]::ContainsImage()) {
            Write-Host "模式：读取剪贴板截图" -ForegroundColor Cyan
            $clipImg = [System.Windows.Forms.Clipboard]::GetImage()
            if ($null -eq $clipImg) {
                Write-Host "[错误] 剪贴板图片读取失败，请重新复制图片后重试。" -ForegroundColor Red
                Pause-IfInteractive 3
                exit 1
            }
            try {
                $clone = New-Object System.Drawing.Bitmap($clipImg)
                $loadedImgs.Add(@{ Img = $clone; Label = 'ClipboardImage' })
            } finally {
                $clipImg.Dispose()
            }
        } elseif ([System.Windows.Forms.Clipboard]::ContainsFileDropList()) {
            $drops = [System.Windows.Forms.Clipboard]::GetFileDropList()
            $validExts = @('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.gif', '.tif', '.tiff')
            $fileQueue = New-Object System.Collections.Generic.List[string]
            foreach ($d in $drops) {
                if ((Test-Path -LiteralPath $d -PathType Leaf) -and ($validExts -contains ([System.IO.Path]::GetExtension($d).ToLower()))) {
                    $fileQueue.Add($d)
                }
            }
            if ($fileQueue.Count -eq 0) {
                Write-Host "[错误] 剪贴板中是文件，但不是受支持的常见图片格式。" -ForegroundColor Red
                Pause-IfInteractive 3
                exit 2
            }
            Write-Host "模式：读取剪贴板复制的图片文件（共 $($fileQueue.Count) 个）" -ForegroundColor Cyan
            foreach ($filePath in $fileQueue) {
                $rawImg = $null
                try {
                    $rawImg = [System.Drawing.Image]::FromFile($filePath)
                    $clone = New-Object System.Drawing.Bitmap($rawImg)
                    $loadedImgs.Add(@{ Img = $clone; Label = (Split-Path $filePath -Leaf) })
                } catch {
                    Write-Host "[错误] 无法解码剪贴板图片：$filePath ($($_.Exception.Message))" -ForegroundColor Red
                    Pause-IfInteractive 3
                    exit 1
                } finally {
                    if ($rawImg) { $rawImg.Dispose() }
                }
            }
        } else {
            Write-Host "[错误] 未拖入图片，且剪贴板里当前没有图片！" -ForegroundColor Red
            Write-Host "用法 1：将图片或超长截图直接拖到桌面快捷方式上" -ForegroundColor Yellow
            Write-Host "用法 2：复制截图或图片文件后，双击桌面快捷方式" -ForegroundColor Yellow
            Pause-IfInteractive 3
            exit 1
        }
    }

    # 全部新图已成功解码后，严格清空旧切片目录，任一文件删不掉即中止
    $staleFiles = @(Get-ChildItem -LiteralPath $SlicesDir -File -ErrorAction Stop)
    foreach ($sf in $staleFiles) {
        if (-not (Remove-FileStrict -TargetPath $sf.FullName)) {
            Write-Host "[错误] 清理旧切片失败（文件正被占用）：$($sf.FullName)" -ForegroundColor Red
            Pause-IfInteractive 3
            exit 1
        }
    }

    foreach ($entry in $loadedImgs) {
        $imgIdx++
        Save-SlicedImage -Img $entry.Img -SourceLabel $entry.Label -ImgIndex $imgIdx -ManifestLines ([ref]$manifest) -TotalSlices ([ref]$totalSlices) -CreatedPngs ([ref]$createdPngs)
    }
} finally {
    foreach ($entry in $loadedImgs) {
        if ($entry.Img) { $entry.Img.Dispose() }
    }
}

$manifest += "总切片数: $totalSlices"
$manifestPath = Join-Path $SlicesDir 'manifest.txt'
[System.IO.File]::WriteAllLines($manifestPath, $manifest, (New-Object System.Text.UTF8Encoding($false)))

Write-Host ""
Write-Host "[1/2] 无损切片完成（共 $totalSlices 张），目录：$SlicesDir" -ForegroundColor Cyan

# 解析 Python 解释器：支持 LONG_OCR_PYTHON 环境变量覆盖，默认读取项目内 .venv
$pyExe = if ($env:LONG_OCR_PYTHON -and (Test-Path -LiteralPath $env:LONG_OCR_PYTHON)) {
    $env:LONG_OCR_PYTHON
} else {
    Join-Path $RepoRoot '.venv\Scripts\python.exe'
}
$ocrScript = Join-Path $RepoRoot 'src\long_ocr.py'

if (-not (Test-Path -LiteralPath $pyExe)) {
    Write-Host "[错误] 未找到虚拟环境 Python：$pyExe" -ForegroundColor Red
    Write-Host "[提示] 请先运行 scripts\setup_env.ps1 完成一键环境初始化。" -ForegroundColor Yellow
    Pause-IfInteractive 3
    exit 1
}

$env:TEMP = $TmpDir
$env:TMP = $TmpDir
$env:TMPDIR = $TmpDir

$pyArgs = @('-B', $ocrScript, $SlicesDir, '--output', $ResultFile)
if ($Json) { $pyArgs += @('--format', 'json') } else { $pyArgs += @('--format', 'text') }
if ($DetectMarkers) { $pyArgs += '--detect-markers' }
if ($NoHeader) { $pyArgs += '--no-header' }
if ($Cpu) { $pyArgs += '--cpu' }
if (-not $NoClipboard) { $pyArgs += '--copy' }

Write-Host "[2/2] 正在执行本地 DirectML GPU 离线文字识别..." -ForegroundColor Cyan
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try {
    & $pyExe @pyArgs
    $ocrExit = $LASTEXITCODE
} finally {
    $ErrorActionPreference = $prevEap
}

if ($ocrExit -eq 0 -and (Test-Path -LiteralPath $ResultFile)) {
    Write-Host ""
    Write-Host "==============================================================" -ForegroundColor Green
    Write-Host "  识别完成！结果已保存至：$ResultFile" -ForegroundColor Green
    if (-not $NoClipboard) {
        Write-Host "  纯文本已写入系统剪贴板，现在可直接 Ctrl+V 粘贴！" -ForegroundColor Green
    }
    Write-Host "==============================================================" -ForegroundColor Green
    Pause-IfInteractive 1
    exit 0
} else {
    Remove-FileStrict -TargetPath $ResultFile | Out-Null
    Write-Host "[失败] OCR 识别失败（退出码 $ocrExit），已保留高清切片供手动核查。" -ForegroundColor Red
    Pause-IfInteractive 3
    exit $(if ($ocrExit -ne 0) { $ocrExit } else { 1 })
}
