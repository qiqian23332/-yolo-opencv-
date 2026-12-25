<#
跨机自检：拿到分发包后先跑这个，确认在当前这台电脑上能正常用。

它**不需要任何 Python 环境**（用系统自带的 PowerShell），检查项目包括：
  1. 包内容是否完整（启动器、运行时、程序源码、权重）
  2. 路径是否可写（决定数据存哪：包目录 / %LOCALAPPDATA%）
  3. 中文路径是否可用（本项目用过 cv2 中文路径踩坑，所以单独查）
  4. 是否有 NVIDIA 显卡与驱动（决定该装 CPU 还是 GPU 模式）
  5. 磁盘空间（CPU 约 1.3 GB，GPU 约 5 GB）
  6. 端口/长路径等常见限制
  7. 给出下一步该做什么

用法（在解压后的目录里）：
    powershell -ExecutionPolicy Bypass -File 自检.ps1
#>

[CmdletBinding()]
param(
    [switch]$Quiet,
    [switch]$Wait      # 检查完停一下，等用户按回车再关窗口（从新窗口启动时用）
)

$ErrorActionPreference = 'Continue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$problems = New-Object System.Collections.ArrayList
$notes = New-Object System.Collections.ArrayList

function Line($text = '') { if (-not $Quiet) { Write-Host $text } }
function Ok($t)   { Line ("  [OK]   " + $t) }
function Warn($t) { Line ("  [!]    " + $t); [void]$notes.Add($t) }
function Bad($t)  { Line ("  [X]    " + $t); [void]$problems.Add($t) }

Line ""
Line "============================================================"
Line "  多模态数据标注与训练平台 · 环境自检"
Line "============================================================"
Line ("  目录: " + $Root)
Line ""

# ---------------------------------------------------------------- 1) 包内容
Line "1) 包内容完整性"
$mustHave = @(
    '平台启动器.exe', '平台启动器.ps1', '平台启动器.ini', 'run_app.py',
    'runtime\python.exe', 'app\robot_training\app.py', 'app\yolo11n.pt'
)
$missing = @()
foreach ($m in $mustHave) {
    if (-not (Test-Path -LiteralPath (Join-Path $Root $m))) { $missing += $m }
}
if ($missing.Count -eq 0) {
    Ok "必需的 $($mustHave.Count) 项都在"
} else {
    Bad ("缺少: " + ($missing -join ', '))
    Line "       请重新解压完整压缩包（不要只复制 exe）"
    Line "       注意：本脚本要放在解压后的包根目录里运行，和 平台启动器.exe 同层。"
    Line ("       当前所在目录: " + $Root)
}

# 包不该带的东西（防止误把开发资产或权重混进来）
foreach ($extra in @('lib-cpu', 'lib-gpu', 'mod-sam', 'mod-text', 'models', '数据')) {
    if (Test-Path -LiteralPath (Join-Path $Root $extra)) {
        Warn ("包里出现了 $extra（解压后生成或已安装是正常的）")
    }
}
$sizeMb = [math]::Round((Get-ChildItem -LiteralPath $Root -Recurse -File -ErrorAction SilentlyContinue |
    Measure-Object -Property Length -Sum).Sum / 1MB, 1)
Line ("       当前目录占用: {0} MB" -f $sizeMb)

# ---------------------------------------------------------------- 2) 写权限
Line ""
Line "2) 数据目录写权限"
$probe = Join-Path $Root ('.write_probe_' + [guid]::NewGuid().ToString('N').Substring(0, 6))
$writable = $false
try {
    Set-Content -LiteralPath $probe -Value 'x' -Encoding ascii -ErrorAction Stop
    Remove-Item -LiteralPath $probe -Force -ErrorAction SilentlyContinue
    $writable = $true
} catch {
    $writable = $false
}
if ($writable) {
    Ok "包目录可写 —— 数据会存在这里（便携模式）"
} else {
    Warn "包目录不可写（例如放在 C:\Program Files）"
    Line "       程序会自动把数据存到 %LOCALAPPDATA%\robot_training"
    $la = Join-Path $env:LOCALAPPDATA 'robot_training'
    Line ("       该位置: " + $la)
}

# ---------------------------------------------------------------- 3) 中文路径
Line ""
Line "3) 中文路径支持"
$cnDir = Join-Path $Root '中文路径测试'
$cnOk = $false
try {
    New-Item -ItemType Directory -Path $cnDir -Force -ErrorAction SilentlyContinue | Out-Null
    $cnFile = Join-Path $cnDir '测试文件.txt'
    Set-Content -LiteralPath $cnFile -Value '中文内容' -Encoding utf8 -ErrorAction Stop
    $back = Get-Content -LiteralPath $cnFile -Raw -Encoding utf8
    $cnOk = ($back -match '中文内容')
    Remove-Item -LiteralPath $cnDir -Recurse -Force -ErrorAction SilentlyContinue
} catch {
    $cnOk = $false
}
if ($cnOk) { Ok "中文文件名/内容读写正常" } else { Bad "中文路径读写异常（可能导致图片保存失败）" }
if ($Root -match '[^\x00-\x7F]') {
    Warn "当前安装路径含中文 —— 程序已处理过这个情况，但更稳妥是放纯英文路径"
}

# ---------------------------------------------------------------- 4) 显卡
Line ""
Line "4) 显卡与驱动"
$smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($smi) {
    try {
        $info = & $smi.Source --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $info) {
            $first = ($info | Select-Object -First 1).ToString().Trim()
            Ok ("检测到 NVIDIA 显卡: " + $first)
            Line "       可以安装 GPU 模式（训练快很多）；也可以用 CPU 模式"
        } else {
            Warn "nvidia-smi 存在但读不到显卡信息（驱动可能异常）"
        }
    } catch {
        Warn ("nvidia-smi 调用失败: " + $_.Exception.Message)
    }
} else {
    Ok "没有检测到 NVIDIA 显卡 —— 用 CPU 模式（任何电脑都能跑）"
}

# ---------------------------------------------------------------- 5) 磁盘空间
Line ""
Line "5) 磁盘空间"
try {
    $drive = (Get-Item -LiteralPath $Root).PSDrive
    $freeGb = [math]::Round($drive.Free / 1GB, 1)
    Line ("       {0} 盘可用: {1} GB" -f $drive.Name, $freeGb)
    if ($freeGb -lt 6) {
        Warn "可用空间不足 6 GB —— CPU 模式约需 1.3 GB，GPU 模式约需 5 GB"
    } else {
        Ok "空间足够（CPU 模式约 1.3 GB / GPU 模式约 5 GB）"
    }
} catch {
    Warn "读不到磁盘信息"
}

# ---------------------------------------------------------------- 6) 其他限制
Line ""
Line "6) 其他检查"
if ([Environment]::OSVersion.Version.Major -ge 10) {
    Ok ("系统: " + [Environment]::OSVersion.VersionString)
} else {
    Bad "系统过旧，需要 Windows 10 及以上"
}
# 注意：PowerShell 5.1 里对枚举做 -band 会先转成数组比较，容易误判，所以按字符串判断。
# "SystemDefault" 表示交给系统协商，Win10+ 会用 TLS 1.2 以上，属于正常，不算失败。
$tlsText = [Net.ServicePointManager]::SecurityProtocol.ToString()
if ($tlsText -match 'Tls12|Tls13|SystemDefault') { Ok ("TLS 可用（能联网下载依赖）: " + $tlsText) }
else { Warn ("TLS 1.2 未启用（当前: " + $tlsText + "），可能无法联网安装依赖") }
$longPaths = $false
try {
    $reg = Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem' -Name LongPathsEnabled -ErrorAction Stop
    $longPaths = ($reg.LongPathsEnabled -eq 1)
} catch { $longPaths = $false }
if ($longPaths) { Ok "已启用长路径支持" }
else { Warn "未启用长路径支持（路径过深时解压可能失败，建议放在盘根附近）" }

# ---------------------------------------------------------------- 结论
Line ""
Line "============================================================"
if ($problems.Count -eq 0) {
    Line "  结论: 这台电脑可以正常使用这个平台" -ForegroundColor Green
    if ($notes.Count) { Line ("  提醒: {0} 条（见上面的 [!]）" -f $notes.Count) -ForegroundColor Yellow }
    Line ""
    Line "  下一步："
    Line "    1. 双击  平台启动器.exe"
    Line "    2. 点「安装 CPU 版」或「安装 GPU 版」（视上面第 4 项结果）"
    Line "    3. 装完点「启动」即可；首次启动会问是否创建桌面快捷方式"
} else {
    Line ("  结论: 发现 {0} 个需要处理的问题" -f $problems.Count) -ForegroundColor Red
    foreach ($p in $problems) { Line ("    - " + $p) -ForegroundColor Red }
    Line ""
    Line "  常见处理办法："
    Line "    * 缺文件 → 重新解压完整压缩包"
    Line "    * 路径不可写 → 换到 D:\ 之类的目录，别放 C:\Program Files"
    Line "    * 中文路径异常 → 换纯英文路径"
}
Line "============================================================"
Line ""
if ($Wait) {
    # 从新控制台窗口启动时用：停留一下，让用户看完再关，而不是一闪而过。
    # 不用 Read-Host：stdin 被重定向或没有控制台时它会抛异常、把退出码变成 1，
    # 那样"体检没问题"这个结论就传不回去了。这里改成控制台按键检测。
    Write-Host "按任意键关闭这个窗口，回到启动器继续安装…" -ForegroundColor Cyan
    if (-not [Console]::IsInputRedirected) {
        $deadline = (Get-Date).AddMinutes(30)
        while ((Get-Date) -lt $deadline) {
            try {
                if ([Console]::KeyAvailable) { [void][Console]::ReadKey($true); break }
            } catch {
                break
            }
            Start-Sleep -Milliseconds 120
        }
    } else {
        # 非交互（脚本调用 / 输出重定向 / IDE 内运行）：不等待，直接返回
        Write-Host "（当前不是交互式控制台，跳过等待）" -ForegroundColor DarkGray
    }
}
exit $(if ($problems.Count -eq 0) { 0 } else { 1 })
