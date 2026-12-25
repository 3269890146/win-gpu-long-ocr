# -*- coding: utf-8 -*-
<#
.SYNOPSIS
    在 Windows 桌面创建一键快捷方式（支持拖拽长图文件 + 双击直读剪贴板，零安全警告弹窗）。
.DESCRIPTION
    快捷方式直接指向微软签名的系统 powershell.exe，避免拖入浏览器/微信下载图片时弹出「无法验证发布者」提示。
#>
param(
    [string]$ShortcutName = 'GPU长图极速转文字(拖拽或双击).lnk',
    [switch]$DetectMarkers
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$OcrPs1 = Join-Path $RepoRoot 'scripts\ocr_tool.ps1'
if (-not (Test-Path -LiteralPath $OcrPs1)) {
    throw "未找到脚本：$OcrPs1"
}

$DesktopDir = [Environment]::GetFolderPath('Desktop')
$ShortcutPath = Join-Path $DesktopDir $ShortcutName
$PsExe = Join-Path $env:SystemRoot 'System32\WindowsPowerShell\v1.0\powershell.exe'

$extraFlag = if ($DetectMarkers) { ' -DetectMarkers' } else { '' }
$argsStr = "-NoProfile -ExecutionPolicy Bypass -STA -File `"$OcrPs1`"$extraFlag"

$wsh = New-Object -ComObject WScript.Shell
$lnk = $wsh.CreateShortcut($ShortcutPath)
$lnk.TargetPath = $PsExe
$lnk.Arguments = $argsStr
$lnk.WorkingDirectory = $RepoRoot
$lnk.Description = '拖拽长截图到图标上，或复制截图后双击，调用本机 GPU 极速离线转文字并自动复制结果'
$lnk.Save()

Write-Host "已创建桌面快捷方式：$ShortcutPath" -ForegroundColor Green
Write-Host "用法 1：直接把长图文件拖到图标上" -ForegroundColor Cyan
Write-Host "用法 2：复制截图后，直接双击图标" -ForegroundColor Cyan
