# =====================================================================
#  Robot Training Platform - Launcher (ASCII-only on purpose: Windows
#  PowerShell 5.1 reads .ps1 with the system ANSI codepage, so non-ASCII
#  characters in this file would corrupt it.)
#
#  Layout it manages (all next to this script):
#    runtime\      embedded Python 3.11 (downloaded on first use)
#    app\          program source + yolo11n.pt
#    lib-cpu\      packages for CPU mode (torch cpu)
#    lib-gpu\      packages for GPU mode (torch cu128)
#    dl\           downloaded wheels (cache)
#    数据\          shared data dir for both modes
# =====================================================================
[CmdletBinding()]
param(
    [ValidateSet('menu','status','start-cpu','start-gpu','install-cpu','install-gpu','remove-cpu','remove-gpu','verify-download','install-module','remove-module','list-modules','create-shortcut','remove-shortcut','repair-shortcut')]
    [string]$Action = 'menu',
    [switch]$Yes,
    [string]$Module = '',
    [switch]$StartMenu      # create-shortcut 时同时建开始菜单项
)

$ErrorActionPreference = 'Continue'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$Root     = Split-Path -Parent $MyInvocation.MyCommand.Path
$IniPath  = Join-Path $Root '平台启动器.ini'
$Runtime  = Join-Path $Root 'runtime'
$Python   = Join-Path $Runtime 'python.exe'
$AppDir   = Join-Path $Root 'app'
$DlDir    = Join-Path $Root 'dl'
$LogFile  = Join-Path $Root '平台启动器日志.txt'

function Write-Log($text) {
    $line = "[{0}] {1}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $text
    Add-Content -LiteralPath $LogFile -Value $line -Encoding utf8
}
function Info($t)  { Write-Host "  $t" }
function Ok($t)    { Write-Host "  [OK] $t" -ForegroundColor Green }
function Warn2($t) { Write-Host "  [!]  $t" -ForegroundColor Yellow }
function Err($t)   { Write-Host "  [X]  $t" -ForegroundColor Red; Write-Log "ERROR: $t" }

# ---------------------------------------------------------------- ini
function Read-Ini {
    $ini = @{}
    if (-not (Test-Path -LiteralPath $IniPath)) { return $ini }
    $section = ''
    foreach ($raw in Get-Content -LiteralPath $IniPath -Encoding UTF8) {
        $line = $raw.Trim()
        if (-not $line -or $line.StartsWith(';') -or $line.StartsWith('#')) { continue }
        if ($line -match '^\[(.+)\]$') { $section = $Matches[1].Trim(); continue }
        if ($line -match '^([^=]+)=(.*)$') {
            $k = $Matches[1].Trim(); $v = $Matches[2].Trim()
            $ini["$section.$k"] = $v
        }
    }
    return $ini
}
$Ini = Read-Ini
function IniVal($key, $default) {
    if ($Ini.ContainsKey($key) -and $Ini[$key] -ne '') { return $Ini[$key] }
    return $default
}
$Mirror = IniVal 'general.mirror' 'pypi'
$Payload = IniVal 'general.payload' ''
$DataDirName = IniVal 'general.data_dir' '数据'

$PyPiBase = if ($Mirror -eq 'tuna') { 'https://pypi.tuna.tsinghua.edu.cn/pypi' } else { 'https://pypi.org/pypi' }

# 公共依赖：包名 + 精确版本（来自 requirements-lock，已在实验中验证可用）
$CommonPkgs = @(
    @{ pkg='PyQt6'; ver='6.11.0' }, @{ pkg='PyQt6-Qt6'; ver='6.11.2' }, @{ pkg='PyQt6-sip'; ver='13.13.0' },
    @{ pkg='opencv-python'; ver='5.0.0.93' }, @{ pkg='numpy'; ver='2.4.6' }, @{ pkg='pillow'; ver='12.3.0' },
    @{ pkg='pyyaml'; ver='6.0.3' }, @{ pkg='mss'; ver='10.2.0' }, @{ pkg='psutil'; ver='7.2.2' },
    @{ pkg='requests'; ver='2.34.2' }, @{ pkg='matplotlib'; ver='3.11.2' }, @{ pkg='scipy'; ver='1.17.1' },
    @{ pkg='sympy'; ver='1.14.0' }, @{ pkg='mpmath'; ver='1.3.0' }, @{ pkg='networkx'; ver='3.6.1' },
    @{ pkg='jinja2'; ver='3.1.6' }, @{ pkg='filelock'; ver='4.0.9' }, @{ pkg='fsspec'; ver='2026.9.0' },
    @{ pkg='typing-extensions'; ver='4.16.0' }, @{ pkg='pydantic'; ver='2.13.5' }, @{ pkg='pydantic-core'; ver='2.46.5' },
    @{ pkg='ultralytics'; ver='8.4.171' }, @{ pkg='polars'; ver='1.44.2' }, @{ pkg='polars-runtime-32'; ver='1.44.2' },
    @{ pkg='packaging'; ver='26.3' }, @{ pkg='urllib3'; ver='2.8.0' }, @{ pkg='certifi'; ver='2026.7.22' },
    @{ pkg='idna'; ver='3.20' }, @{ pkg='charset-normalizer'; ver='3.5.2' }, @{ pkg='cloudpickle'; ver='3.1.2' },
    @{ pkg='shapely'; ver='2.1.2' }, @{ pkg='lapx'; ver='0.10.0' }, @{ pkg='onnxslim'; ver='0.1.97' },
    @{ pkg='pyparsing'; ver='3.3.3' }, @{ pkg='kiwisolver'; ver='1.5.1' }, @{ pkg='contourpy'; ver='1.3.3' },
    @{ pkg='cycler'; ver='0.12.1' }, @{ pkg='fonttools'; ver='4.66.1' }, @{ pkg='python-dateutil'; ver='2.9.0.post0' },
    @{ pkg='six'; ver='1.17.0' }, @{ pkg='markupsafe'; ver='3.0.3' }, @{ pkg='onnx'; ver='1.23.1' },
    @{ pkg='onnxruntime'; ver='1.30.0' }, @{ pkg='protobuf'; ver='7.36.2' }, @{ pkg='ml-dtypes'; ver='0.6.0' },
    @{ pkg='colorama'; ver='0.4.6' }, @{ pkg='anyio'; ver='4.15.1' }, @{ pkg='h11'; ver='0.16.0' },
    @{ pkg='httpcore'; ver='1.0.9' }, @{ pkg='httpx'; ver='0.28.1' }, @{ pkg='flatbuffers'; ver='25.12.19' },
    @{ pkg='nvidia-ml-py'; ver='13.615.71' }, @{ pkg='ultralytics-thop'; ver='2.2.2' }
)

# ------------------------------------------------------------------ 可选功能模块
# 每个模块单独装到 mod-<名字>\ 目录：卸载就是删目录，互不影响；启动时按已装的模块拼 _pth。
# 新增模块只要在这里加一项（packages 用 hashtable），安装/卸载/状态/启动路径都自动适用。
$Modules = [ordered]@{
    'text'  = @{ label = '文本标注（分类 / NER / 关系）'; packages = @(@{ pkg='pygments'; ver='2.19.2' }) }
    'audio' = @{ label = '音频标注（波形 / 区间 / 转写）'; packages = @() }
    # SAM 类分割：ultralytics 已内置实现，所以不需要额外 wheel，
    # 只要下载权重即可（FastSAM-s 约 23 MB，是最小的可用选项）。
    'sam'   = @{
        label = 'SAM 交互式分割（点选/框选出掩码，约 23 MB 权重）'
        packages = @()
        weights = @(
            @{ name = 'FastSAM-s.pt'; url = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/FastSAM-s.pt' }
        )
    }
    'asr'   = @{ label = '语音识别预标注（重依赖，约 300 MB）'; packages = @() }
}

# ---------------------------------------------------------------- helpers
function Get-ModeDir($mode) { Join-Path $Root ("lib-" + $mode) }
function Get-ModeIniKey($mode) {
    if ($mode -eq 'gpu') { return @('torch-gpu','torchvision-gpu') }
    return @('torch-cpu','torchvision-cpu')
}

function Test-Runtime {
    if (Test-Path -LiteralPath $Python) { return $true }
    return $false
}

function Get-GpuInfo {
    $smi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
    if (-not $smi) { return $null }
    try {
        $out = & $smi.Source --query-gpu=name,driver_version --format=csv,noheader 2>$null
        if ($LASTEXITCODE -ne 0 -or -not $out) { return $null }
        $first = ($out | Select-Object -First 1).ToString().Trim()
        $parts = $first -split ','
        return [pscustomobject]@{ Name = $parts[0].Trim(); Driver = ($parts[1..($parts.Count-1)] -join ',').Trim() }
    } catch { return $null }
}

function Get-ModeStatus($mode) {
    $dir = Get-ModeDir $mode
    $marker = Join-Path $dir '.installed'
    if (-not (Test-Path -LiteralPath $dir)) { return 'missing' }
    if (Test-Path -LiteralPath $marker) { return 'ready' }
    return 'broken'
}

function Get-DirSizeMB($path) {
    if (-not (Test-Path -LiteralPath $path)) { return 0 }
    $sum = (Get-ChildItem -LiteralPath $path -Recurse -File -ErrorAction SilentlyContinue |
            Measure-Object -Property Length -Sum).Sum
    if (-not $sum) { return 0 }
    return [math]::Round($sum / 1MB)
}

function Get-CurlExe {
    # curl.exe 从 Windows 10 1803 起随系统自带；有它就用来做并发下载。
    $c = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
    return $null
}

function Resolve-WheelsBatch($items) {
    # 并发把所有包的 JSON 拉下来，再在本地解析。
    # $items: @( @{ pkg='numpy'; ver='2.4.6' } )  —— **必须带版本**！
    # 返回 @{ "包名" = @{ url=...; file=...; size=...; sha256=... } }
    #
    # 两个必须守住的点：
    #   1. 走 **带版本** 的端点 /pypi/<包>/<版本>/json。查"最新版"会拿到与 CommonPkgs
    #      钉住的版本不符的包（实测踩过：numpy 钉 2.4.6 却装了 2.5.4 的 cp312 wheel，
    #      而运行时是 Python 3.11，numpy 直接 import 失败）。
    #   2. PyPI 没有可用的未认证批量接口（POST /pypi 会返回 HTML 登录页），
    #      所以用 curl 并发拉各自的 JSON —— 54 个包也就几秒。
    $map = @{}
    if (-not $items -or $items.Count -eq 0) { return $map }
    $curl = Get-CurlExe
    if (-not $curl) { return $map }

    $dir = Join-Path $env:TEMP ('rt_json_' + [guid]::NewGuid().ToString('N').Substring(0, 8))
    New-Item -ItemType Directory -Path $dir -Force | Out-Null
    $cfg = Join-Path $dir 'batch.cfg'
    # curl 配置文件的两个坑（实测 curl 8.21）：
    #   * **不要用 output-dir**：会报 (23) client returned ERROR，一个文件都拿不到；
    #   * **output 的值不能加引号**：`output = "C:\...\a.json"` 会静默不写文件（退出码还是 0！），
    #     必须写成 `output = C:\...\a.json`。url 的值加引号没问题。
    $lines = @('silent', 'show-error', 'fail', 'location',
               'connect-timeout = 20', 'retry = 3', 'retry-delay = 2',
               'parallel', 'parallel-max = 10')
    $i = 0
    $fileOf = @{}
    foreach ($it in $items) {
        $i++
        $fn = "$i.json"
        $key = $it.pkg
        $fileOf[$key] = Join-Path $dir $fn
        if ($it.ver) {
            $lines += ('url = "' + $PyPiBase + '/' + $it.pkg + '/' + $it.ver + '/json"')
        } else {
            $lines += ('url = "' + $PyPiBase + '/' + $it.pkg + '/json"')
        }
        $lines += ('output = ' + $fileOf[$key])
    }
    Set-Content -LiteralPath $cfg -Value $lines -Encoding ascii
    & $curl --config $cfg | Out-Null

    foreach ($it in $items) {
        $name = $it.pkg
        $path = $fileOf[$name]
        if (-not (Test-Path -LiteralPath $path)) { continue }
        try {
            $json = Get-Content -LiteralPath $path -Raw -Encoding UTF8 | ConvertFrom-Json
        } catch { continue }
        if (-not $json.urls) { continue }
        $best = $null; $bestRank = -1
        foreach ($f in $json.urls) {
            $n = $f.filename
            if (-not $n.EndsWith('.whl')) { continue }
            # 严格匹配运行时的解释器与平台：本程序用的是嵌入式 **Python 3.11 / win_amd64**。
            # 绝不能把别的 Python 版本的编译扩展选进来——实测踩过：
            # 挑到 numpy 的 cp312 wheel，装完 import 直接失败。
            #   4 = 正好 cp311 + win_amd64（最优）
            #   3 = abi3 稳定 ABI（兼容 cp311）+ win_amd64
            #   2 = 纯 Python（py3-none-any，任何架构都能用）
            # 其他（cp312/cp313/win32/arm64/musllinux…）一律跳过。
            $rank = -1
            if ($n -match 'cp311' -and $n -match 'win_amd64') { $rank = 4 }
            elseif ($n -match 'abi3' -and $n -match 'win_amd64') { $rank = 3 }
            elseif ($n -match 'py3-none-any') { $rank = 2 }
            elseif ($n -match 'py3-none-win_amd64') { $rank = 2 }   # 纯 Python 标签但平台限定（如 PyQt6-Qt6）
            if ($rank -gt $bestRank) { $bestRank = $rank; $best = $f }
        }
        if (-not $best) {
            Warn2 ("no compatible wheel (need cp311/abi3 win_amd64 or py3-none-any): {0} {1}" -f $name, $it.ver)
            continue
        }
        $map[$name] = @{
            url    = $best.url
            file   = $best.filename
            size   = [long]$best.size
            sha256 = $(if ($best.digests) { $best.digests.sha256 } else { '' })
        }
    }
    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
    return $map
}

function Download-FilesParallel($jobs, $parallel) {
    # 用 curl --parallel 一次下达多条下载任务。
    # $jobs: @( @{ url=...; dest=...; size=... } )
    # 返回 @( 失败的 dest 列表 )，交给调用方用 Download-File 逐个兜底重试。
    $curl = Get-CurlExe
    if (-not $curl) { return @($jobs | ForEach-Object { $_.dest }) }
    if (-not $jobs -or $jobs.Count -eq 0) { return @() }
    if ($parallel -lt 1) { $parallel = 1 }

    $cfg = Join-Path $env:TEMP ('rt_curl_' + [guid]::NewGuid().ToString('N').Substring(0, 8) + '.cfg')
    $lines = @()
    $lines += 'silent'
    $lines += 'show-error'
    $lines += 'location'                       # 跟随跳转（PyPI 会跳到 files.pythonhosted.org）
    $lines += 'fail'                           # HTTP 错误码也当失败
    $lines += 'retry = 5'
    $lines += 'retry-delay = 3'
    $lines += 'retry-all-errors'
    $lines += 'continue-at -'                  # 断点续传：.part 已存在就接着下
    $lines += 'connect-timeout = 30'
    # 低速保护：30 秒内平均低于 10 KB/s 就放弃这一条、让重试换连接。
    # 这一步把用户看到的"无限停滞"变成"快速失败→自动重试"。
    $lines += 'speed-limit = 10240'
    $lines += 'speed-time = 30'
    $lines += 'parallel'
    $lines += ('parallel-max = ' + $parallel)
    # curl 配置文件的两个坑（实测 curl 8.21），改这里时别踩回去：
    #   * **不要用 output-dir**：每条下载都报 "curl: (23) client returned ERROR on write"，
    #     一个文件都拿不到；
    #   * **output 的值不能加引号**：加了引号会静默不写文件（而且退出码还是 0，很难发现）。
    #     url 的值加引号没问题。
    foreach ($j in $jobs) {
        $part = $j.dest + '.part'
        $lines += ('url = "' + $j.url + '"')
        $lines += ('output = ' + $part)
    }
    Set-Content -LiteralPath $cfg -Value $lines -Encoding ascii

    # 注意：$jobs 是 hashtable 数组，Measure-Object -Property size 会报
    # "The property size cannot be found"（hashtable 不算对象属性），所以手动累加。
    $sumBytes = 0
    foreach ($j in $jobs) { if ($j.size) { $sumBytes += [long]$j.size } }
    $totalMb = [math]::Round($sumBytes / 1MB, 1)
    Info ("downloading {0} files ({1} MB) with {2} parallel connections..." -f $jobs.Count, $totalMb, $parallel)
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & $curl --config $cfg
    $code = $LASTEXITCODE
    $sw.Stop()
    Remove-Item -LiteralPath $cfg -Force -ErrorAction SilentlyContinue
    Info ("curl finished in {0:N0}s (exit {1})" -f $sw.Elapsed.TotalSeconds, $code)

    $failed = @()
    foreach ($j in $jobs) {
        $part = $j.dest + '.part'
        $ok = $false
        if (Test-Path -LiteralPath $part) {
            $len = (Get-Item -LiteralPath $part).Length
            if ($j.size -gt 0) {
                if ($len -ge $j.size) { $ok = $true }
            } elseif ($len -gt 0) {
                $ok = $true
            }
            if ($ok) { Move-Item -LiteralPath $part -Destination $j.dest -Force }
        } elseif (Test-Path -LiteralPath $j.dest) {
            $ok = $true
        }
        if (-not $ok) { $failed += $j.dest }
    }
    if ($failed.Count) {
        Warn2 ("{0}/{1} files incomplete, will retry them one by one" -f $failed.Count, $jobs.Count)
    } else {
        Ok ("downloaded {0} files ({1} MB) in {2:N0}s" -f $jobs.Count, $totalMb, $sw.Elapsed.TotalSeconds)
    }
    return $failed
}

function Download-File($url, $dest) {
    # 下载实现要点（环境限制：本机沙箱里 BITS 会被拒绝，所以不用 BITS）：
    #   * 用 HttpWebRequest + Range 头做断点续传：网络中断后重跑会接着下，不重头来；
    #   * 最多重试 3 轮，每轮都有读超时，避免卡死；
    #   * 进度按百分比打印，失败时给出完整原因与"再跑一次即可续传"的提示。
    $dir = Split-Path -Parent $dest
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $name = Split-Path $dest -Leaf
    if (Test-Path -LiteralPath $dest) {
        $mb = [math]::Round((Get-Item -LiteralPath $dest).Length / 1MB, 1)
        Info ("already downloaded: {0} ({1} MB)" -f $name, $mb)
        return $true
    }
    $part = "$dest.part"
    $sw = [Diagnostics.Stopwatch]::StartNew()

    for ($attempt = 1; $attempt -le 3; $attempt++) {
        $have = 0
        if (Test-Path -LiteralPath $part) { $have = (Get-Item -LiteralPath $part).Length }
        try {
            $req = [System.Net.HttpWebRequest]::Create($url)
            $req.Timeout = 60000
            $req.ReadWriteTimeout = 45000   # 45 秒没有任何数据就放弃这一轮、重试（原来 120 秒，用户会以为卡死）
            $req.UserAgent = 'robot-training-launcher'
            $req.AllowAutoRedirect = $true
            if ($have -gt 0) {
                $req.AddRange([long]$have)
                Info ("resuming {0} from {1} MB (attempt {2}/3)" -f $name, [math]::Round($have / 1MB, 1), $attempt)
            } else {
                Info ("downloading {0} (attempt {1}/3)" -f $name, $attempt)
            }
            $resp = $req.GetResponse()
            $total = 0
            try {
                if ($resp.ContentLength -gt 0) { $total = $have + $resp.ContentLength }
                elseif ($resp.Headers['Content-Range']) {
                    $cr = $resp.Headers['Content-Range']
                    $total = [long]($cr.Split('/')[-1])
                }
                $stream = $resp.GetResponseStream()
                $mode = if ($have -gt 0 -and $resp.StatusCode -eq [System.Net.HttpStatusCode]::PartialContent) { 'ab' } else { 'wb' }
                if ($mode -eq 'wb' -and $have -gt 0) {
                    Warn2 "server does not support resume for $name, restarting from 0"
                    $have = 0
                }
                $fs = [System.IO.File]::Open($part, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write)
                try {
                    $buf = New-Object byte[] 1048576
                    $lastPct = -1
                    $done = $have
                    $lastBeat = [Diagnostics.Stopwatch]::StartNew()
                    $lastBytes = $done
                    while ($true) {
                        $n = $stream.Read($buf, 0, $buf.Length)
                        if ($n -le 0) { break }
                        $fs.Write($buf, 0, $n)
                        $done += $n
                        if ($total -gt 0) {
                            $pct = [int](100 * $done / $total)
                            if ($pct -ne $lastPct -and ($pct % 5) -eq 0) {
                                Write-Host ("    {0}: {1}%  ({2}/{3} MB)" -f $name, $pct,
                                    [math]::Round($done / 1MB, 1), [math]::Round($total / 1MB, 1))
                                $lastPct = $pct
                            }
                            # 大文件（如 torch 118 MB）在这一档速度下要十几分钟，
                            # 光按百分比报进度会让人以为卡死。每 20 秒补一次"实时速度"心跳。
                            if ($lastBeat.Elapsed.TotalSeconds -ge 20) {
                                $secs = $lastBeat.Elapsed.TotalSeconds
                                $kbs = [math]::Round((($done - $lastBytes) / 1KB) / $secs, 0)
                                Write-Host ("    {0}: {1}%  ({2}/{3} MB)  当前速度 {4} KB/s" -f $name, $pct,
                                    [math]::Round($done / 1MB, 1), [math]::Round($total / 1MB, 1), $kbs)
                                $lastBeat.Restart()
                                $lastBytes = $done
                            }
                        }
                    }
                } finally { $fs.Dispose() }
                $stream.Close()
            } finally { $resp.Close() }

            if ($total -gt 0) {
                $size = (Get-Item -LiteralPath $part).Length
                if ($size -lt $total) {
                    Warn2 ("incomplete: {0}/{1} MB, will retry" -f [math]::Round($size / 1MB, 1), [math]::Round($total / 1MB, 1))
                    continue
                }
            }
            Move-Item -LiteralPath $part -Destination $dest -Force
            $sw.Stop()
            $mb = [math]::Round((Get-Item -LiteralPath $dest).Length / 1MB, 1)
            Ok ("downloaded {0} ({1} MB, {2:N0}s)" -f $name, $mb, $sw.Elapsed.TotalSeconds)
            Write-Log "downloaded $url -> $dest ($mb MB)"
            return $true
        } catch {
            Err ("attempt {0} failed for {1}: {2}" -f $attempt, $name, $_.Exception.Message)
            if ($_.Exception.InnerException) { Err ("  inner: {0}" -f $_.Exception.InnerException.Message) }
            Start-Sleep -Seconds 2
        }
    }
    Err ("download failed after 3 attempts: {0}" -f $url)
    $keptMb = 0
    if (Test-Path -LiteralPath $part) { $keptMb = [math]::Round((Get-Item -LiteralPath $part).Length / 1MB, 1) }
    if ($keptMb -gt 0) {
        Warn2 ("partial file kept: {0} ({1} MB) - run the same command again to resume" -f (Split-Path $part -Leaf), $keptMb)
    }
    return $false
}

function Resolve-WheelUrl($pkg, $ver) {
    # 本地 payload 优先
    if ($Payload -and (Test-Path -LiteralPath $Payload)) {
        $hit = Get-ChildItem -LiteralPath $Payload -Filter '*.whl' -ErrorAction SilentlyContinue |
               Where-Object { $_.Name -like ($pkg -replace '-','[-_]') + '*' } | Select-Object -First 1
        if ($hit) { return @{ url = $hit.FullName; file = $hit.Name; local = $true } }
    }
    try {
        $json = Invoke-RestMethod -Uri "$PyPiBase/$pkg/$ver/json" -TimeoutSec 60
    } catch {
        try { $json = Invoke-RestMethod -Uri "$PyPiBase/$pkg/json" -TimeoutSec 60 } catch { return $null }
    }
    $best = $null; $bestRank = -1
    foreach ($f in $json.urls) {
        $n = $f.filename
        if (-not $n.EndsWith('.whl')) { continue }
        $rank = -1
        # 与 Resolve-WheelsBatch 同一套**严格**规则：运行时是 Python 3.11 / win_amd64，
        # 绝不把别的 Python 版本的编译扩展选进来（踩过：装到 cp312 的 numpy，import 直接失败）。
        if ($n -match 'cp311' -and $n -match 'win_amd64') { $rank = 4 }
        elseif ($n -match 'abi3' -and $n -match 'win_amd64') { $rank = 3 }
        elseif ($n -match 'py3-none-any') { $rank = 2 }
        elseif ($n -match 'py3-none-win_amd64') { $rank = 2 }
        if ($rank -gt $bestRank) { $bestRank = $rank; $best = $f }
    }
    if (-not $best) { return $null }
    return @{ url = $best.url; file = $best.filename; local = $false }
}

function Expand-Wheel($wheel, $target) {
    # 注意：Windows PowerShell 5.1 用的是 .NET Framework，
    # ZipFile.ExtractToDirectory 没有 "overwrite" 重载（那是 .NET Core 的），
    # 所以要自己逐条解压。
    Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction SilentlyContinue
    try {
        if (-not (Test-Path -LiteralPath $target)) { New-Item -ItemType Directory -Path $target -Force | Out-Null }
        $zip = [System.IO.Compression.ZipFile]::OpenRead($wheel)
        try {
            foreach ($entry in $zip.Entries) {
                if (-not $entry.Name) { continue }   # 目录项
                $dest = Join-Path $target $entry.FullName
                $dir = Split-Path -Parent $dest
                if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
                [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $dest, $true)
            }
        } finally { $zip.Dispose() }
        return $true
    } catch {
        Err ("extract failed: {0} -- {1}" -f (Split-Path $wheel -Leaf), $_.Exception.Message)
        return $false
    }
}

function Test-AppRunning {
    # 程序是否正在用这个 lib-* 目录跑（跑着的时候文件被占用，清理会删一半）。
    try {
        $rt = Join-Path $Root 'runtime'
        $procs = Get-Process -Name python, pythonw -ErrorAction SilentlyContinue |
                 Where-Object { $_.Path -and $_.Path -like (Join-Path $rt '*') }
        return @($procs).Count -gt 0
    } catch {
        return $false
    }
}

function Clear-ModeDir($target, $mode) {
    # 安装前清空目标目录里的残留。
    #
    # 为什么必须做：安装是"逐个 wheel 解压进同一个目录"，**不做清理**。
    # 如果之前装过一半、或不同版本混装（实测踩过：numpy 的 .py 与 .cp312.pyd 混在一起，
    # import 直接失败），再装一遍只会让新旧文件继续叠着，问题不会自愈。
    #
    # 安全前提：
    #   * 运行时**正在跑**时不动手——文件被占用，删一半再装会做出更坏的混装；
    #   * 删不掉的立刻中止，宁可不装也不能装成半新半旧。
    if (-not (Test-Path -LiteralPath $target)) { return $true }

    $sizeMb = Get-DirSizeMB $target
    $items = @(Get-ChildItem -LiteralPath $target -Force -ErrorAction SilentlyContinue)
    if ($items.Count -eq 0) {
        Info ("{0} 目录本来是空的" -f $mode.ToUpper())
        return $true
    }

    if (Test-AppRunning) {
        Err "程序正在运行，无法安全清理旧的依赖目录"
        Info "请先关闭程序窗口（或在任务管理器里结束 python.exe），然后重新点安装"
        return $false
    }

    Info ("清理旧的 {0} 目录（{1} MB，{2} 个顶层项），避免新旧文件混装" -f $mode.ToUpper(), $sizeMb, $items.Count)
    $locked = @()
    foreach ($it in $items) {
        try {
            Remove-Item -LiteralPath $it.FullName -Recurse -Force -ErrorAction Stop
        } catch {
            $locked += $it.Name
        }
    }
    $left = @(Get-ChildItem -LiteralPath $target -Force -ErrorAction SilentlyContinue)
    if ($left.Count -gt 0) {
        Err ("有 {0} 项删不掉（多半被占用）: {1}" -f $left.Count, (($left | Select-Object -First 5 | ForEach-Object { $_.Name }) -join ', '))
        Info "请关闭程序后重试；本次安装已中止，避免装成半新半旧"
        return $false
    }
    Ok ("旧目录已清理干净（{0} MB）" -f $sizeMb)
    return $true
}

function Install-Common($target) {
    # 第一步：把 56 个包的 wheel 地址一次性解析出来（减少往返），
    # 本地 payload 里已有的直接标记为 local，不下载。
    $total = $CommonPkgs.Count
    $resolved = New-Object System.Collections.ArrayList
    $needNames = @()
    foreach ($item in $CommonPkgs) {
        $pkg = $item.pkg
        $local = $null
        if ($Payload -and (Test-Path -LiteralPath $Payload)) {
            $local = Get-ChildItem -LiteralPath $Payload -Filter '*.whl' -ErrorAction SilentlyContinue |
                     Where-Object { $_.Name -like ($pkg -replace '-','[-_]') + '*' } | Select-Object -First 1
        }
        if ($local) {
            [void]$resolved.Add(@{ pkg = $pkg; local = $true; path = $local.FullName; size = $local.Length })
        } else {
            $needNames += @{ pkg = $pkg; ver = $item.ver }
        }
    }

    $map = Resolve-WheelsBatch $needNames
    $jobs = @()
    foreach ($need in $needNames) {
        $name = $need.pkg
        $entry = $map[$name]
        if (-not $entry) {
            # 批量没拿到就退回逐个解析（老办法，慢但可靠；带上版本号，别装成别的版本）
            $one = Resolve-WheelUrl $name $need.ver
            if ($one -and -not $one.local) { $entry = $one }
        }
        if (-not $entry) { Warn2 "skip (no wheel): $name"; continue }
        $dest = Join-Path $DlDir $entry.file
        [void]$resolved.Add(@{ pkg = $name; local = $false; path = $dest; size = [long]$entry.size })
        if (-not (Test-Path -LiteralPath $dest)) {
            $jobs += @{ url = $entry.url; dest = $dest; size = [long]$entry.size }
        }
    }
    if ($jobs.Count) {
        $parallel = 4
        try {
            $cpu = [int]$env:NUMBER_OF_PROCESSORS
            if ($cpu -gt 0) { $parallel = [math]::Max(3, [math]::Min(6, $cpu - 2)) }
        } catch { }
        $failed = Download-FilesParallel $jobs $parallel
        # 失败的逐个兜底：Download-File 有 Range 续传 + 3 次重试
        foreach ($dest in $failed) {
            $j = $jobs | Where-Object { $_.dest -eq $dest } | Select-Object -First 1
            if ($j) { [void](Download-File $j.url $dest) }
        }
    }

    # 第二步：解压（本地 payload 优先；没下成功的会在这里被跳过后由 Test-ModeFiles 兜住）
    $n = 0
    foreach ($r in $resolved) {
        $n++
        Write-Progress -Activity 'Installing common dependencies' -Status "$($r.pkg) ($n/$($resolved.Count))" -PercentComplete (100*$n/[math]::Max(1,$resolved.Count))
        if (-not (Test-Path -LiteralPath $r.path)) { Warn2 "missing file, skipped: $(Split-Path -Leaf $r.path)"; continue }
        Expand-Wheel $r.path $target | Out-Null
    }
    Write-Progress -Activity 'Installing common dependencies' -Completed
}

function Install-Torch($mode, $target) {
    foreach ($key in (Get-ModeIniKey $mode)) {
        $url = IniVal "$key.url" ''
        $file = IniVal "$key.file" ''
        $size = IniVal "$key.size" '?'
        if (-not $url) { Warn2 "no url configured for $key"; continue }
        Info ("{0}: download about {1} MB" -f $key, $size)
        $dest = Join-Path $DlDir $file
        $local = $null
        if ($Payload -and (Test-Path -LiteralPath $Payload)) {
            $cand = Join-Path $Payload $file
            if (Test-Path -LiteralPath $cand) { $local = $cand }
        }
        $src = if ($local) { $local } else { $dest }
        if (-not $local -and -not (Download-File $url $dest)) { return $false }
        if (-not (Expand-Wheel $src $target)) { return $false }
    }
    return $true
}

function Test-ModeFiles($mode) {
    $dir = Get-ModeDir $mode
    $torch = Join-Path $dir 'torch'
    $torchvision = Join-Path $dir 'torchvision'
    $pyqt = Join-Path $dir 'PyQt6'
    return ((Test-Path -LiteralPath $torch) -and (Test-Path -LiteralPath $torchvision) -and (Test-Path -LiteralPath $pyqt))
}


# ---------------------------------------------------------------- 可选模块
function Get-ModuleDir($name) { Join-Path $Root ("mod-" + $name) }

function Get-InstalledModules {
    $out = @()
    foreach ($name in $Modules.Keys) {
        if (Test-Path -LiteralPath (Join-Path (Get-ModuleDir $name) '.installed')) { $out += $name }
    }
    return $out
}

function Get-ModuleStatus($name) {
    $dir = Get-ModuleDir $name
    if (-not (Test-Path -LiteralPath $dir)) { return 'missing' }
    if (Test-Path -LiteralPath (Join-Path $dir '.installed')) { return 'ready' }
    return 'broken'
}

function Install-ModuleWeights($name, $target) {
    # 有些模块不含 wheel，只需要下载模型权重（例如 SAM 分割只有权重）。
    $def = $Modules[$name]
    if (-not $def.weights) { return 0 }
    $modelsDir = Join-Path $Root 'models'
    New-Item -ItemType Directory -Path $modelsDir -Force | Out-Null
    $got = 0
    foreach ($w in $def.weights) {
        $dest = Join-Path $modelsDir $w.name
        $local = $null
        if ($Payload -and (Test-Path -LiteralPath $Payload)) {
            $cand = Join-Path $Payload $w.name
            if (Test-Path -LiteralPath $cand) { $local = $cand }
        }
        if ($local) {
            Copy-Item -LiteralPath $local -Destination $dest -Force
            Ok ("weight from payload: {0}" -f $w.name)
            $got++
            continue
        }
        if (Test-Path -LiteralPath $dest) {
            Info ("weight already present: {0} ({1} MB)" -f $w.name, [math]::Round((Get-Item $dest).Length / 1MB, 1))
            $got++
            continue
        }
        if (Download-File $w.url $dest) { $got++ } else { Err ("weight download failed: {0}" -f $w.name) }
    }
    return $got
}

function Install-Module($name) {
    if (-not $Modules.Contains($name)) { Err "unknown module: $name"; return $false }
    $def = $Modules[$name]
    Write-Host ""
    Write-Host ("=== Installing module: {0} ===" -f $def.label) -ForegroundColor Cyan
    $target = Get-ModuleDir $name
    if ((Get-ModuleStatus $name) -eq 'ready') {
        Warn2 "already installed: $target"
        if (-not $Yes) {
            $a = Read-Host "  reinstall (overwrite)? [y/N]"
            if ($a -notmatch '^[Yy]') { Info 'cancelled'; return $false }
        }
    }
    $hasPackages = ($def.packages -and $def.packages.Count -gt 0)
    $hasWeights = ($def.weights -and $def.weights.Count -gt 0)
    if (-not $hasPackages -and -not $hasWeights) {
        Warn2 "module '$name' has neither packages nor weights configured yet"
        Warn2 "add them to `$Modules in 平台启动器.ps1 (definition near the top)"
        return $false
    }
    if (-not (Test-Runtime)) { Warn2 "runtime missing - installing embedded Python first"; if (-not (Install-Runtime)) { return $false } }
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    $n = 0; $total = if ($hasPackages) { $def.packages.Count } else { 0 }; $done = 0
    foreach ($item in $def.packages) {
        $pkg = $item.pkg; $ver = $item.ver; $n++
        Write-Progress -Activity ("Installing " + $name) -Status "$pkg $ver ($n/$total)" -PercentComplete (100 * $n / $total)
        $res = Resolve-WheelUrl $pkg $ver
        if (-not $res) { Warn2 "skip (no wheel): $pkg $ver"; continue }
        $dest = if ($res.local) { $res.url } else { Join-Path $DlDir $res.file }
        if (-not $res.local -and -not (Download-File $res.url $dest)) { continue }
        if (Expand-Wheel $dest $target) { $done++ }
    }
    Write-Progress -Activity ("Installing " + $name) -Completed
    $weights = Install-ModuleWeights $name $target
    if ($done -eq 0 -and $weights -eq 0) { Err "nothing was installed for module '$name'"; return $false }
    Set-Content -LiteralPath (Join-Path $target '.installed') -Encoding utf8 `
        -Value ("module={0}`npackages={1}`nwhen={2}" -f $name, $done, (Get-Date -Format s))
    $mb = Get-DirSizeMB $target
    Ok ("module {0} ready: {1} packages, {2} weights, {3} MB" -f $name, $done, $weights, $mb)
    Write-Log "installed module=$name packages=$done weights=$weights size=${mb}MB"
    return $true
}

function Remove-Module2($name) {
    $dir = Get-ModuleDir $name
    if (-not (Test-Path -LiteralPath $dir)) { Info ("module '{0}' not installed" -f $name); return $true }
    Write-Host ""
    Write-Host ("=== Removing module: {0} ===" -f $name) -ForegroundColor Cyan
    Info ("will delete: {0} ({1} MB)" -f $dir, (Get-DirSizeMB $dir))
    if (-not $Yes) {
        $a = Read-Host "  confirm delete? [y/N]"
        if ($a -notmatch '^[Yy]') { Info 'cancelled'; return $false }
    }
    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $dir) { Err "delete failed (file in use?)"; return $false }
    Ok ("module {0} removed" -f $name)
    Write-Log "removed module=$name"
    return $true
}

function Get-PthLines($mode) {
    # 启动时按"已装的模式 + 已装的模块"拼出解释器的搜索路径
    $lines = @('python311.zip', '.', '..\app', ('..\lib-' + $mode))
    foreach ($name in (Get-InstalledModules)) { $lines += ('..\mod-' + $name) }
    $lines += ''
    $lines += '# managed by launcher (mode + modules)'
    return $lines
}

function Show-EnvCheckOnce {
    # 首次点「安装」时先做一次环境体检（只做一次，用标记文件记住）。
    # 目的：在下载 400 MB~2.6 GB 之前就发现问题（磁盘不够 / 路径不可写 /
    # 没有 N 卡却要装 GPU 版 / 系统过旧）。
    $marker = Join-Path $Root '.envcheck_asked'
    if (Test-Path -LiteralPath $marker) { return }
    if ($Yes) { return }                 # 自动化调用（-Yes）不打扰
    try {
        if ([Console]::IsInputRedirected) { return }
    } catch {
        return
    }

    Write-Host ""
    Write-Host "=== 安装前环境体检（只需做这一次）===" -ForegroundColor Cyan

    $ok = $true
    $notes = @()

    # 1) 磁盘空间：CPU 解压后约 1.3 GB，GPU 约 5 GB
    try {
        $drive = (Get-Item -LiteralPath $Root).PSDrive
        $freeGb = [math]::Round($drive.Free / 1GB, 1)
        if ($freeGb -lt 6) {
            $ok = $false
            $notes += ("磁盘只剩 {0} GB；装完 CPU 版约 1.3 GB、GPU 版约 5 GB" -f $freeGb)
        } else {
            Info ("磁盘可用 {0} GB" -f $freeGb)
        }
    } catch {
        $notes += "读不到磁盘剩余空间"
    }

    # 2) 目录可写（不可写时数据会退到 %LOCALAPPDATA%）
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
        Info "安装目录可写（数据会存在这里）"
    } else {
        $notes += "安装目录不可写，数据将改存到 %LOCALAPPDATA%\robot_training"
    }

    # 3) 显卡（决定该推 CPU 还是 GPU 版）
    $gpu = Get-GpuInfo
    if ($gpu) {
        Info ("检测到显卡 {0}（驱动 {1}），可以装 GPU 版" -f $gpu.Name, $gpu.Driver)
    } else {
        Info "没有检测到 NVIDIA 显卡，建议装 CPU 版（任何电脑都能跑）"
    }

    # 4) 系统版本
    if ([Environment]::OSVersion.Version.Major -lt 10) {
        $ok = $false
        $notes += "系统低于 Windows 10，程序无法运行"
    }

    # 5) 中文路径提示（本项目处理过，纯英文更稳）
    if ([bool]($Root -match '[^\x00-\x7F]')) {
        $notes += "安装路径含中文：程序已处理过；想更稳可以换成纯英文路径"
    }

    if ($notes.Count) {
        Write-Host ""
        Warn2 "有以下情况需要注意："
        foreach ($n in $notes) { Write-Host ("    · " + $n) -ForegroundColor Yellow }
    }

    Write-Host ""
    if ($ok) {
        Info "体检通过。安装会自动完成全部配置（下载依赖 -> 解压到 lib-cpu/lib-gpu -> 写好解释器路径），不需要你手工做任何事。"
        $a = Read-Host "  要看完整的详细体检报告吗（会在新窗口打开）？[y/N]"
        if ($a -match '^[Yy]') { Start-SelfCheckWindow }
    } else {
        Warn2 "体检发现问题，建议先看详细报告再继续。"
        $a = Read-Host "  现在打开详细体检报告？[Y/n]"
        if ($a -notmatch '^[Nn]') { Start-SelfCheckWindow }
    }
    Set-Content -LiteralPath $marker -Value 'asked' -Encoding ascii
    Write-Log "env check shown (ok=$ok)"
}

function Start-SelfCheckWindow {
    # 用 WMI 起一个独立的新控制台窗口跑 自检.ps1。
    # 不用 Start-Process：那样会继承本进程的标准句柄，外部用管道读启动器输出时
    # 会一直等这个窗口关闭（这个坑在"启动应用"那里已经踩过一次）。
    $script = Join-Path $Root '自检.ps1'
    if (-not (Test-Path -LiteralPath $script)) {
        Warn2 "找不到 自检.ps1，跳过详细报告"
        return
    }
    $cmd = 'cmd.exe /c ""' + $script + '" -Wait"'
    try {
        Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
            -Arguments @{ CommandLine = $cmd } | Out-Null
        Info "已在新窗口打开体检报告；看完按回车关闭即可"
    } catch {
        Warn2 ("打不开体检窗口: {0}" -f $_.Exception.Message)
    }
}

function Install-Mode($mode) {
    if ($mode -eq 'gpu') {
        # GPU 版要下约 2.6 GB：先确认真的有可用的 N 卡，别让用户白等
        $gpu = Get-GpuInfo
        if (-not $gpu) {
            Warn2 "没有检测到 NVIDIA 显卡（nvidia-smi 不存在或读不到）"
            if (-not $Yes) {
                $a = Read-Host "  GPU 版装了也用不了，改装 CPU 版？[Y/n]"
                if ($a -notmatch '^[Nn]') { return (Install-Mode 'cpu') }
                $b = Read-Host "  仍要继续装 GPU 版？[y/N]"
                if ($b -notmatch '^[Yy]') { Info 'cancelled'; return $false }
            }
        } else {
            Info ("将使用显卡: {0}（驱动 {1}）" -f $gpu.Name, $gpu.Driver)
        }
    }
    Show-EnvCheckOnce
    Write-Host ""
    Write-Host ("=== Installing {0} mode ===" -f $mode.ToUpper()) -ForegroundColor Cyan
    $target = Get-ModeDir $mode
    if ((Get-ModeStatus $mode) -eq 'ready') {
        Warn2 "already installed: $target"
        if (-not $Yes) {
            $a = Read-Host "  reinstall (overwrite)? [y/N]"
            if ($a -notmatch '^[Yy]') { Info 'cancelled'; return $false }
        }
        # 用户确认要覆盖：**立刻**摘掉 .installed 标记。
        # 这样万一这次安装中途失败或被 Ctrl+C，状态是"不完整"而不是"可用"，
        # 下次点启动会提示重装，而不会拿半新半旧的依赖去跑。
        Remove-Item -LiteralPath (Join-Path $target '.installed') -Force -ErrorAction SilentlyContinue
        Write-Log "reinstall requested, marker removed mode=$mode"
    }
    if (-not (Test-Runtime)) {
        Warn2 "runtime missing - installing embedded Python first"
        if (-not (Install-Runtime)) { return $false }
    }
    # 装之前先清干净：安装是"逐个 wheel 解压进同一个目录"，本身不做清理；
    # 失败/中断留下的旧文件会和新文件叠在一起
    # （实测踩过：numpy 的 .py 与 .cp312.pyd 混装，import 直接失败，而且重装也不自愈）。
    if (-not (Clear-ModeDir $target $mode)) { return $false }
    New-Item -ItemType Directory -Path $target -Force | Out-Null
    Install-Common $target
    if (-not (Install-Torch $mode $target)) { Err "torch install failed"; return $false }
    if (-not (Test-ModeFiles $mode)) { Err "key packages missing after install"; return $false }
    Set-Content -LiteralPath (Join-Path $target '.installed') -Value ("mode={0}`nwhen={1}" -f $mode, (Get-Date -Format s)) -Encoding utf8
    $mb = Get-DirSizeMB $target
    Ok ("{0} mode ready ({1} MB)" -f $mode.ToUpper(), $mb)
    Write-Log "installed mode=$mode size=${mb}MB"
    return $true
}

function Remove-Mode($mode) {
    $dir = Get-ModeDir $mode
    if (-not (Test-Path -LiteralPath $dir)) { Info ("{0} mode not installed" -f $mode.ToUpper()); return $true }
    Write-Host ""
    Write-Host ("=== Removing {0} mode ===" -f $mode.ToUpper()) -ForegroundColor Cyan
    Info ("will delete: {0} ({1} MB)" -f $dir, (Get-DirSizeMB $dir))
    Info "data dir (数据) and the other mode will NOT be touched"
    if (-not $Yes) {
        $a = Read-Host "  confirm delete? [y/N]"
        if ($a -notmatch '^[Yy]') { Info 'cancelled'; return $false }
    }
    # 先结束可能正在运行的程序
    $procs = Get-Process -Name python -ErrorAction SilentlyContinue |
             Where-Object { $_.Path -like (Join-Path $Runtime '*') }
    foreach ($p in $procs) { Info ("stopping running app pid={0}" -f $p.Id); $p | Stop-Process -Force -ErrorAction SilentlyContinue }
    Start-Sleep -Milliseconds 800
    Remove-Item -LiteralPath $dir -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $dir) { Err "delete failed (file in use?)"; return $false }
    Ok ("{0} mode removed" -f $mode.ToUpper())
    Write-Log "removed mode=$mode"
    return $true
}

function Ensure-Runtime {
    if (Test-Runtime) { return $true }
    return (Install-Runtime)
}

function Install-Runtime {
    Write-Host "=== Installing embedded Python runtime ===" -ForegroundColor Cyan
    $url = IniVal 'python.url' ''
    $file = IniVal 'python.file' 'python-embed.zip'
    if (-not $url) { Err 'python.url missing in ini'; return $false }
    $dest = Join-Path $DlDir $file
    if (-not (Download-File $url $dest)) { return $false }
    Expand-Wheel $dest (Join-Path $Root 'runtime') | Out-Null
    if (-not (Test-Runtime)) { Err 'runtime extraction failed'; return $false }
    Ok 'runtime ready'
    return $true
}

function Start-Mode($mode) {
    $status = Get-ModeStatus $mode
    if ($status -eq 'missing') {
        Warn2 ("{0} mode is not installed" -f $mode.ToUpper())
        if (-not $Yes) {
            $a = Read-Host "  install it now? [y/N]"
            if ($a -notmatch '^[Yy]') { return }
        }
        if (-not (Install-Mode $mode)) { return }
    } elseif ($status -eq 'broken') {
        Warn2 ("{0} mode looks incomplete (missing .installed marker)" -f $mode.ToUpper())
    }
    if (-not (Ensure-Runtime)) { return }
    if (-not (Test-Path -LiteralPath (Join-Path $AppDir 'robot_training'))) {
        Err "app source missing: $AppDir\robot_training"; return
    }
    $dataDir = Join-Path $Root $DataDirName
    if (-not (Test-Path -LiteralPath $dataDir)) { New-Item -ItemType Directory -Path $dataDir -Force | Out-Null }

    # 让嵌入式解释器只看到这一个模式的包目录
    $pth = Join-Path $Runtime 'python311._pth'
    Set-Content -LiteralPath $pth -Value (Get-PthLines $mode) -Encoding ascii

    $env:ROBOT_TRAINING_HOME = $dataDir
    $env:ROBOT_TRAINING_MODE = $mode
    $env:PYTHONIOENCODING = 'utf-8'
    $runScript = Join-Path $Root 'run_app.py'
    if (-not (Test-Path -LiteralPath $runScript)) { Err "run_app.py missing"; return }
    Info ("starting {0} mode (data: {1})" -f $mode.ToUpper(), $dataDir)
    Write-Log "start mode=$mode data=$dataDir"
    # 启动应用必须让新进程**完全脱离**本进程的标准句柄，否则会踩一个坑：
    # 只要应用不退出，管道写端就被它握着；外部脚本用管道读启动器输出时
    # （例如 `平台启动器.ps1 -Action start-cpu | Out-String`）会一直等管道关闭而永久阻塞。
    # 实测：Start-Process（即便加 -RedirectStandardOutput）与 ProcessStartInfo
    # 都会继承句柄 —— 阻塞实测 582 秒。
    # 可靠做法：用 WMI 的 Win32_Process.Create 起进程，它不继承任何标准句柄，
    # 而且立即返回。环境变量与重定向交给一个临时 .bat 处理。
    $appLog = Join-Path $Root ("应用日志-" + $mode + ".txt")
    $appErr = Join-Path $Root ("应用错误-" + $mode + ".txt")
    Remove-Item -LiteralPath $appLog, $appErr -Force -ErrorAction SilentlyContinue
    $bat = Join-Path $Root '_run_app.bat'
    # .bat 用 UTF-8 写 + 开头 chcp 65001：中文/空格路径必须靠它才能正确传进去。
    # 这些行必须**逐行显式拼接**：多行表达式相加会在命令中间插入换行，
    # cmd 就会把路径当成命令去执行（之前踩过这个坑）。
    $batLines = @()
    $batLines += '@echo off'
    $batLines += 'chcp 65001 > nul'
    $batLines += 'setlocal enableextensions'
    $batLines += ('set "RT_HOME=' + $dataDir + '"')
    $batLines += ('set "RT_MODE=' + $mode + '"')
    $batLines += ('set "RT_LOG=' + $appLog + '"')
    $batLines += ('set "RT_ERR=' + $appErr + '"')
    $batLines += ('set "RT_PY=' + $Python + '"')
    $batLines += ('set "RT_SCRIPT=' + $runScript + '"')
    $batLines += ('set "RT_CWD=' + $Root + '"')
    $batLines += 'cd /d "%RT_CWD%"'
    $batLines += 'set "ROBOT_TRAINING_HOME=%RT_HOME%"'
    $batLines += 'set "ROBOT_TRAINING_MODE=%RT_MODE%"'
    $batLines += 'set "PYTHONIOENCODING=utf-8"'
    $batLines += 'set "PYTHONUTF8=1"'
    $batLines += '"%RT_PY%" "%RT_SCRIPT%" > "%RT_LOG%" 2> "%RT_ERR%"'
    $batLines = @($batLines | ForEach-Object { $_.Trim() })
    [System.IO.File]::WriteAllText($bat, ($batLines -join "`r`n") + "`r`n",
                                   (New-Object System.Text.UTF8Encoding($false)))
    try {
        $cmdLine = 'cmd.exe /c ""' + $bat + '""'
        $res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create `
            -Arguments @{ CommandLine = $cmdLine } -ErrorAction Stop
        if ($res.ReturnValue -ne 0) {
            Warn2 ("WMI launch returned {0}, falling back to Start-Process" -f $res.ReturnValue)
            Start-Process -FilePath 'cmd.exe' -ArgumentList ('/c "' + $bat + '"') -WindowStyle Hidden | Out-Null
        }
    } catch {
        Warn2 ("WMI launch failed ({0}), falling back to Start-Process" -f $_.Exception.Message)
        Start-Process -FilePath 'cmd.exe' -ArgumentList ('/c "' + $bat + '"') -WindowStyle Hidden | Out-Null
    }
    Info ("app output goes to: {0}" -f (Split-Path $appLog -Leaf))
    if (Test-Runtime -and (Get-ModeStatus $mode) -eq 'ready') { Ask-ShortcutOnce }
    # 程序换过位置/名字后，旧快捷方式会失效（桌面双击报"找不到该项目"）。
    # 每次启动都顺手检查一下：只在"确实存在但指向不对"时才修，不会打扰正常用户。
    # 非交互（自动化）不修，避免脚本里突然多出一个桌面图标。
    if (-not $Yes) {
        try {
            if (-not [Console]::IsInputRedirected) { Repair-DesktopShortcutIfStale }
        } catch { }
    }
}



# ---------------------------------------------------------------- 桌面快捷方式
function Get-ShortcutPaths {
    # 返回一个表：桌面 .lnk / 开始菜单 .lnk / 标记文件
    $desktop = [Environment]::GetFolderPath('Desktop')
    $startMenu = Join-Path ([Environment]::GetFolderPath('Programs')) '多模态数据标注与训练平台'
    return @{
        desktop   = Join-Path $desktop '多模态数据标注与训练平台.lnk'
        startMenu = Join-Path $startMenu '多模态数据标注与训练平台.lnk'
        startDir  = $startMenu
        marker    = Join-Path $Root '.shortcut_asked'
    }
}

function New-ShortcutAt($linkPath) {
    # 用 WScript.Shell 写 .lnk（Windows 自带，不需要额外组件）
    $exe = Join-Path $Root '平台启动器.exe'
    if (-not (Test-Path -LiteralPath $exe)) {
        Err ("找不到 {0}，无法创建快捷方式" -f (Split-Path $exe -Leaf))
        return $false
    }
    $dir = Split-Path -Parent $linkPath
    if (-not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    # 图标优先用独立的 .ico（尺寸齐全，任务栏/小图标视图都清楚）；
    # 没有 .ico 时退回 exe 内嵌图标（第三个字段 0 表示用第一个图标资源）。
    $ico = Join-Path $Root '平台图标.ico'
    if (Test-Path -LiteralPath $ico) {
        $iconValue = $ico + ',0'
    } else {
        $iconValue = $exe + ',0'
    }
    try {
        $shell = New-Object -ComObject WScript.Shell
        $lnk = $shell.CreateShortcut($linkPath)
        $lnk.TargetPath = $exe
        $lnk.WorkingDirectory = $Root          # 关键：启动器要靠这个目录找 runtime/app
        $lnk.Description = '多模态数据标注与训练平台（图片/文本/音频标注与模型训练）'
        $lnk.IconLocation = $iconValue
        $lnk.Save()
        # 写完必须回读确认：COM 偶发会静默失败（中文路径 + 中文快捷方式名时更容易），
        # 只看"没抛异常"就报成功是不可靠的。
        if (-not (Test-Path -LiteralPath $linkPath)) {
            Err ("快捷方式写了但文件不存在: {0}" -f $linkPath)
            return $false
        }
        return $true
    } catch {
        Err ("创建快捷方式失败: {0} - {1}" -f $linkPath, $_.Exception.Message)
        return $false
    }
}

function Remove-LnkFile($linkPath) {
    # 稳妥删掉一个 .lnk。
    #
    # 为什么不能只写 Remove-Item 就完事：
    #   资源管理器删"目标已失效"的快捷方式时会弹"找不到该项目"，多数情况删不掉；
    #   而 WScript.Shell 对**中文快捷方式名**还容易返回空对象（取值全是空串），
    #   所以这里不依赖 COM，直接用 .NET 删，并**逐个方法验证**是否真的删掉了。
    if (-not (Test-Path -LiteralPath $linkPath)) { return $true }
    try { Set-ItemProperty -LiteralPath $linkPath -Name IsReadOnly -Value $false -ErrorAction SilentlyContinue } catch { }
    $attempts = @(
        { [System.IO.File]::Delete($linkPath) },
        { Remove-Item -LiteralPath $linkPath -Force -ErrorAction Stop },
        { Remove-Item -LiteralPath $linkPath -Force -Recurse -ErrorAction Stop }
    )
    foreach ($a in $attempts) {
        try { & $a } catch { }
        if (-not (Test-Path -LiteralPath $linkPath)) { return $true }
    }
    return (-not (Test-Path -LiteralPath $linkPath))
}

function Test-ShortcutHealthy($linkPath) {
    # 判断快捷方式是否还指向**当前这份**程序。
    #
    # 用 WScript.Shell 读 TargetPath（系统 API，可靠）。
    # 不要试图在 .lnk 字节里搜路径字符串：.lnk 是二进制结构，路径有可能以
    # "相对路径 / IDList"等形式存放，UTF-16 也未必按 2 字节对齐；
    # 搜不到 ≠ 失效（我第一版就是这么误判，把好好的快捷方式报成坏的）。
    if (-not (Test-Path -LiteralPath $linkPath)) { return $false }
    $exe = Join-Path $Root '平台启动器.exe'
    try {
        $shell = New-Object -ComObject WScript.Shell
        $s = $shell.CreateShortcut($linkPath)
        $target = $s.TargetPath
        if ($target) {
            if ($target -ieq $exe) { return $true }
            Info ("  （该快捷方式当前指向: {0}）" -f $target)
            return $false
        }
        # 极少数情况下 TargetPath 读不出来，才退回字节搜索
        $bytes = [System.IO.File]::ReadAllBytes($linkPath)
        $text = [System.Text.Encoding]::Unicode.GetString($bytes)
        return $text.Contains($exe)
    } catch {
        return $false
    }
}

function New-DesktopShortcut([switch]$AlsoStartMenu) {
    $p = Get-ShortcutPaths
    $okDesktop = New-ShortcutAt $p.desktop
    if ($okDesktop) { Ok ("桌面快捷方式已创建: {0}" -f (Split-Path $p.desktop -Leaf)) }
    if ($AlsoStartMenu) {
        if (New-ShortcutAt $p.startMenu) { Ok "开始菜单快捷方式已创建" }
    }
    if ($okDesktop) { Write-Log "shortcut created desktop=$($p.desktop)" }
    return $okDesktop
}

function Repair-DesktopShortcutIfStale {
    # 静默版修复：只在"桌面上确实有快捷方式、但它已经不指向当前程序"时才动手。
    # 用户没建过快捷方式就什么都不做（免得平白多出一个桌面图标）。
    $p = Get-ShortcutPaths
    if (-not (Test-Path -LiteralPath $p.desktop)) { return }
    if (Test-ShortcutHealthy $p.desktop) { return }
    Info "检测到桌面快捷方式已失效（程序换过位置或名字），正在自动修复…"
    if (Remove-LnkFile $p.desktop) {
        if (New-ShortcutAt $p.desktop) {
            Ok "桌面快捷方式已自动修复"
            Write-Log "shortcut auto-repaired target=$(Join-Path $Root '平台启动器.exe')"
        }
    } else {
        Warn2 "旧快捷方式删不掉，没能自动修复；可在菜单里选 [9] 重试"
    }
}

function Repair-DesktopShortcut {
    # 程序被移动/改名/换目录后，旧快捷方式的目标就失效了（桌面双击报"找不到该项目"）。
    # 这里"先删干净、再按当前位置重建"，并回报结果。
    $p = Get-ShortcutPaths
    $exe = Join-Path $Root '平台启动器.exe'
    $had = Test-Path -LiteralPath $p.desktop
    $healthy = Test-ShortcutHealthy $p.desktop
    if ($healthy) {
        Info "桌面快捷方式指向的就是当前程序，无需修"
        return $true
    }

    Write-Host ""
    if ($had) {
        Info "检测到桌面快捷方式已失效（程序换过位置或名字），正在修复…"
    } else {
        Info "桌面上还没有快捷方式，现在创建…"
    }
    if (-not (Remove-LnkFile $p.desktop)) {
        Err "旧快捷方式删不掉，无法修复。请手动删除桌面上的「多模态数据标注与训练平台」"
        return $false
    }
    if (-not (Remove-LnkFile $p.startMenu)) { Warn2 "开始菜单里的旧快捷方式删不掉（不影响使用）" }

    if (-not (New-ShortcutAt $p.desktop)) { return $false }
    if (New-ShortcutAt $p.startMenu) { Ok "开始菜单快捷方式也已更新" }

    if (Test-ShortcutHealthy $p.desktop) {
        Ok ("快捷方式已修复，指向: {0}" -f $exe)
        # 已处理过就不再反复问；同时把"是否问过"也标上，避免下次启动又弹一次
        Set-Content -LiteralPath $p.marker -Value 'repaired' -Encoding ascii
        Write-Log "shortcut repaired target=$exe"
        return $true
    }
    Err "修复后校验不通过，请手动在桌面新建一个指向 平台启动器.exe 的快捷方式"
    return $false
}

function Remove-DesktopShortcut([switch]$AlsoStartMenu) {
    $p = Get-ShortcutPaths
    $n = 0
    foreach ($item in @($p.desktop)) {
        if (Test-Path -LiteralPath $item) {
            if (Remove-LnkFile $item) { $n++ } else { Err ("删不掉: {0}" -f $item) }
        }
    }
    if ($AlsoStartMenu) {
        if (Test-Path -LiteralPath $p.startMenu) {
            if (Remove-LnkFile $p.startMenu) { $n++ } else { Warn2 "开始菜单快捷方式删不掉（不影响使用）" }
        }
        if (Test-Path -LiteralPath $p.startDir) {
            Remove-Item -LiteralPath $p.startDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
    # 删除必须验证：以前只做 Test-Path 再 Remove-Item 就报"已删除"，
    # 一旦删除失败（失效快捷方式 + 中文名）会误报成功。
    $left = @()
    foreach ($item in @($p.desktop) + $(if ($AlsoStartMenu) { @($p.startMenu) } else { @() })) {
        if (Test-Path -LiteralPath $item) { $left += $item }
    }
    if ($left.Count) {
        Err ("还有 {0} 个快捷方式没删掉：{1}" -f $left.Count, ($left -join '; '))
        Info "可以手动删：在桌面选中它按 Delete；若报「找不到该项目」，用 PowerShell 执行"
        Info ("  Remove-Item -LiteralPath '{0}' -Force" -f $left[0])
        return $false
    }
    if ($n) { Ok ("已删除 {0} 个快捷方式（并已确认文件真的没了）" -f $n) } else { Info "没有找到要删除的快捷方式" }
    Write-Log "shortcut removed count=$n"
    return $true
}

function Test-ShortcutExists {
    $p = Get-ShortcutPaths
    return (Test-Path -LiteralPath $p.desktop)
}

function Ask-ShortcutOnce {
    # 首次启动成功后询问一次；用户答过就写标记，不再打扰。
    # 非交互环境（自动化脚本、-Yes）不询问，直接跳过——否则 Read-Host 会把脚本挂住。
    $p = Get-ShortcutPaths
    if (Test-Path -LiteralPath $p.marker) { return }
    if (Test-ShortcutExists) {
        Set-Content -LiteralPath $p.marker -Value 'exists' -Encoding ascii
        return
    }
    if ($Yes) { return }
    try {
        if ([Console]::IsInputRedirected) {
            Write-Log "shortcut prompt skipped (stdin redirected)"
            return
        }
    } catch {
        return
    }
    Write-Host ""
    $answer = Read-Host "  要在桌面创建快捷方式吗？以后可从桌面直接启动 [Y/n]"
    if ($answer -match '^[Nn]') {
        Warn2 "已跳过。需要时可在菜单里选 [9] 创建"
    } else {
        New-DesktopShortcut -AlsoStartMenu | Out-Null
    }
    Set-Content -LiteralPath $p.marker -Value 'asked' -Encoding ascii
}

function Show-ModuleMenu {
    while ($true) {
        Write-Host ""
        Write-Host "=== Optional modules ===" -ForegroundColor Cyan
        $order = @()
        $i = 0
        foreach ($name in $Modules.Keys) {
            $i++
            $order += $name
            $st = Get-ModuleStatus $name
            $text = switch ($st) {
                'ready'  { "installed   $(Get-DirSizeMB (Get-ModuleDir $name)) MB" }
                'broken' { 'INCOMPLETE (reinstall to fix)' }
                default  { 'not installed' }
            }
            Write-Host ("  [{0}] {1,-46} {2}" -f $i, $Modules[$name].label, $text)
        }
        Write-Host "  [0] back"
        $c = Read-Host "  number = install/reinstall, dN = delete, 0 = back"
        if ($c -eq '0' -or $c -eq '') { return }
        if ($c -match '^[dD](\d+)$') {
            $idx = [int]$Matches[1]
            if ($idx -ge 1 -and $idx -le $order.Count) { Remove-Module2 $order[$idx - 1] | Out-Null }
            else { Warn2 "bad index" }
            continue
        }
        if ($c -match '^\d+$') {
            $idx = [int]$c
            if ($idx -ge 1 -and $idx -le $order.Count) { Install-Module $order[$idx - 1] | Out-Null }
            else { Warn2 "bad index" }
        }
    }
}

function Show-Status {
    $gpu = Get-GpuInfo
    $cuda = if ($gpu) { 'yes' } else { 'no' }
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor DarkGray
    Write-Host "  Robot Training Platform - Launcher" -ForegroundColor White
    Write-Host "============================================================" -ForegroundColor DarkGray
    if ($gpu) { Info ("GPU     : {0} (driver {1})  ->  CUDA usable: {2}" -f $gpu.Name, $gpu.Driver, $cuda) }
    else      { Info "GPU     : not detected  ->  CPU mode recommended" }
    Info ("runtime : {0}" -f $(if (Test-Runtime) { "ready ($(Get-DirSizeMB $Runtime) MB)" } else { 'missing (will download ~11 MB)' }))
    Info ("data    : {0}" -f (Join-Path $Root $DataDirName))
    Info ("source  : {0}  (mirror={1})" -f (Join-Path $Root '平台启动器.ini'), $Mirror)
    foreach ($m in @('cpu','gpu')) {
        $st = Get-ModeStatus $m
        $text = switch ($st) {
            'ready'   { "installed   $(Get-DirSizeMB (Get-ModeDir $m)) MB" }
            'broken'  { "INCOMPLETE  $(Get-DirSizeMB (Get-ModeDir $m)) MB  (reinstall to fix)" }
            default   { "not installed" }
        }
        Info ("{0,-8}: {1}" -f $m.ToUpper(), $text)
    }
    $mods = Get-InstalledModules
    Info ("modules : {0}" -f $(if ($mods.Count) { $mods -join ', ' } else { 'none (menu: [m])' }))
    Write-Host ""
}

# ---------------------------------------------------------------- menu
function Show-Menu {
    while ($true) {
        Show-Status
        Write-Host "  [1] Start CPU mode        (default)" -ForegroundColor Green
        Write-Host "  [2] Start GPU mode"
        Write-Host "  [3] Install / reinstall CPU mode"
        Write-Host "  [4] Install / reinstall GPU mode"
        Write-Host "  [5] Remove CPU mode"
        Write-Host "  [6] Remove GPU mode"
        Write-Host "  [7] Refresh status"
        Info ("modules : {0}" -f $(if ((Get-InstalledModules).Count) { (Get-InstalledModules) -join ', ' } else { 'none' }))
        Write-Host "  [m] Optional modules (text / audio / SAM / ASR)"
        Write-Host "  [8] Open data folder"
        if (Test-ShortcutExists) {
            if (Test-ShortcutHealthy (Get-ShortcutPaths).desktop) {
                Write-Host "  [9] Desktop shortcut: remove / recreate"
            } else {
                Write-Host "  [9] Repair desktop shortcut (it is broken!)" -ForegroundColor Yellow
            }
        } else {
            Write-Host "  [9] Create desktop shortcut"
        }
        Write-Host "  [0] Exit"
        $choice = Read-Host "`n  choose"
        switch ($choice) {
            '1' { Start-Mode 'cpu' }
            '2' { Start-Mode 'gpu' }
            '3' { Install-Mode 'cpu' | Out-Null }
            '4' { Install-Mode 'gpu' | Out-Null }
            '5' { Remove-Mode 'cpu' | Out-Null }
            '6' { Remove-Mode 'gpu' | Out-Null }
            '7' { continue }
            'm' { Show-ModuleMenu }
            '8' { $d = Join-Path $Root $DataDirName; if (-not (Test-Path $d)) { New-Item -ItemType Directory -Path $d -Force | Out-Null }; Start-Process explorer.exe $d }
            '9' {
                $p = Get-ShortcutPaths
                if (-not (Test-ShortcutExists)) {
                    New-DesktopShortcut -AlsoStartMenu | Out-Null
                } elseif (-not (Test-ShortcutHealthy $p.desktop)) {
                    # 失效的快捷方式：直接修，而不是"删掉就完事"
                    Repair-DesktopShortcut | Out-Null
                } else {
                    Remove-DesktopShortcut -AlsoStartMenu | Out-Null
                }
            }
            '0' { return }
            ''  { Start-Mode 'cpu' }
            default { Warn2 "unknown choice: $choice" }
        }
    }
}

function Verify-Download {
    # 自检：用一次真实下载验证"解析地址 -> 下载 -> 解压"这条链路
    $probe = Join-Path $Root '_probe'
    if (Test-Path -LiteralPath $probe) { Remove-Item -LiteralPath $probe -Recurse -Force }
    New-Item -ItemType Directory -Path $probe -Force | Out-Null
    $pkg = 'mss'; $ver = '10.2.0'
    Info ("resolving {0}=={1} from mirror={2}" -f $pkg, $ver, $Mirror)
    $res = Resolve-WheelUrl $pkg $ver
    if (-not $res) { Err 'resolve failed'; return }
    Ok ("resolved: {0}" -f $res.file)
    $dest = Join-Path $DlDir $res.file
    if (-not $res.local) { if (-not (Download-File $res.url $dest)) { return } } else { $dest = $res.url }
    if (-not (Expand-Wheel $dest $probe)) { return }
    if (Test-Path -LiteralPath (Join-Path $probe 'mss')) {
        Ok 'extract ok (mss/ present)'
    } else {
        Err 'extract produced no mss/ directory'
    }
    $n = (Get-ChildItem -LiteralPath $probe -Recurse -File).Count
    Ok ("probe files: {0}" -f $n)
    Remove-Item -LiteralPath $probe -Recurse -Force
    Ok 'download pipeline verified'
}

switch ($Action) {
    'status'      { Show-Status }
    'start-cpu'   { Start-Mode 'cpu' }
    'start-gpu'   { Start-Mode 'gpu' }
    'install-cpu' { Install-Mode 'cpu' | Out-Null }
    'install-gpu' { Install-Mode 'gpu' | Out-Null }
    'remove-cpu'  { Remove-Mode 'cpu' | Out-Null }
    'remove-gpu'  { Remove-Mode 'gpu' | Out-Null }
    'verify-download' { Verify-Download }
    'install-module' { if ($Module) { Install-Module $Module | Out-Null } else { Err 'use -Module <name>' } }
    'remove-module'  { if ($Module) { Remove-Module2 $Module | Out-Null } else { Err 'use -Module <name>' } }
    'create-shortcut' { New-DesktopShortcut -AlsoStartMenu:$StartMenu | Out-Null }
    'remove-shortcut' { Remove-DesktopShortcut -AlsoStartMenu | Out-Null }
    'repair-shortcut' { Repair-DesktopShortcut | Out-Null }
    'list-modules'   { foreach ($n in $Modules.Keys) { Info ("{0,-8} {1,-46} {2}" -f $n, $Modules[$n].label, (Get-ModuleStatus $n)) } }
    default       { Show-Menu }
}
