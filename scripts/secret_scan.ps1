<#
.SYNOPSIS
    全仓敏感信息门禁扫描（只输出文件名与命中类别，绝不打印敏感原文）。

.DESCRIPTION
    兼容 PowerShell 5.1 与 7+。
    扫描 6 类风险：PRIVATE_KEY / API_KEY / PUBLIC_IP / PHONE / PERSONAL_EMAIL / HARDCODED_SECRET。
    私有网段、回环地址、示例域名、占位符（YOUR_* / CHANGE_ME / ${ENV}）均视为安全，不计数。
    有任何命中时退出码为 1，零命中为 0，方便 CI 或提交前 hook 直接拦截。

.PARAMETER Root
    扫描根目录，默认取本脚本所在目录的上一级（即仓库根）。

.PARAMETER LogPath
    可选，把结果同时写入该日志文件。

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\secret_scan.ps1
#>
[CmdletBinding()]
param(
    [string]$Root,
    [string]$LogPath
)

$ErrorActionPreference = 'Stop'

if (-not $Root) {
    $Root = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
}
$Root = (Resolve-Path -LiteralPath $Root).Path
# 扫描器自身的正则字面量会自匹配，跳过本文件
$selfPath = $MyInvocation.MyCommand.Path

# 不扫描的目录与文件类型
$skipDirs  = @('.git', 'node_modules', '__pycache__', '.venv', 'venv', 'dist', 'build', '.pytest_cache')
$skipExt   = @('.docx', '.doc', '.pdf', '.xlsx', '.xls', '.png', '.jpg', '.jpeg', '.gif', '.ico',
               '.zip', '.tar', '.gz', '.bin', '.exe', '.dll', '.so', '.pyc', '.woff', '.woff2', '.ttf')

$patterns = [ordered]@{
    PRIVATE_KEY = '-----BEGIN [A-Z ]*PRIVATE KEY-----'
    API_KEY     = '(?i)\b(?:sk-[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16}|api[_-]?key\s*[:=]\s*["'']?[A-Za-z0-9_\-]{16,})'
    PUBLIC_IP   = '\b(?:(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])\b'
    PHONE       = '(?<![0-9])1[3-9][0-9]{9}(?![0-9])'
    PERSONAL_EMAIL = '(?<![\w.])[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}(?![@.\w])'
    # 允许 db_password / JWT_SECRET 这类带前缀的键名；只认带引号的字面量，避免 token_type:"bearer" 之类的噪声
    HARDCODED_SECRET = '(?i)[A-Za-z0-9_\-]*(?:password|passwd|pwd|secret|token|access_key|secret_key)\b\s*[:=]\s*["''][^"''\r\n]{6,}["'']'
}

# 白名单：这些匹配视为安全
$ipAllow = @(
    '127\.0\.0\.1', '^0\.0\.0\.0$', '^255\.255\.255\.255$',
    '^10\.', '^192\.168\.', '^172\.(1[6-9]|2[0-9]|3[01])\.'
)
# 13800138000 是公认的教科书占位号码（非任何真实用户号码），仅在示例与单测中使用
$phoneAllow = @('^13800138000$')
$emailAllow = '(?i)(example\.(com|org|net)|your[-_.]?email|noreply|no-reply|@localhost|@test\.)'
# 形如 a.com@b.com 的不是邮箱，是 sed 替换串或域名串，判为安全
$emailNotEmail = '(?i)^[A-Za-z0-9._%+\-]*\.[A-Za-z]{2,}@'
$secretAllow = '(?i)(CHANGE_ME|YOUR_|xxx+|\*\*\*|placeholder|<.*>|\$\{|\$env|os\.getenv|getenv\(|process\.env)'

function Get-TextFiles {
    param([string]$Base)
    Get-ChildItem -LiteralPath $Base -Recurse -File -ErrorAction SilentlyContinue | Where-Object {
        if ($_.FullName -eq $selfPath) { return $false }
        $p = $_.FullName
        $skip = $false
        foreach ($d in $skipDirs) {
            if ($p -match ('[\\/]' + [regex]::Escape($d) + '[\\/]')) { $skip = $true; break }
        }
        if (-not $skip -and ($skipExt -notcontains $_.Extension.ToLower())) { $true } else { $false }
    }
}

$lines = New-Object System.Collections.Generic.List[string]
$lines.Add('=== ai-laws--assistant 敏感信息门禁扫描 ===')
$lines.Add('扫描根目录：' + $Root)
$lines.Add('扫描时间：' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
$lines.Add('说明：不输出且不打印任何敏感原文，仅统计文件名与命中类别。')
$lines.Add('')

$totals = @{}
foreach ($k in $patterns.Keys) { $totals[$k] = 0 }
$hitFiles = 0

foreach ($f in (Get-TextFiles -Base $Root)) {
    $rel = $f.FullName.Substring($Root.Length).TrimStart('\', '/')
    try {
        $content = Get-Content -LiteralPath $f.FullName -Raw -ErrorAction Stop
    } catch {
        continue
    }
    if (-not $content) { continue }

    $rowHits = @{}
    foreach ($cat in $patterns.Keys) {
        $m = [regex]::Matches($content, $patterns[$cat])
        if ($m.Count -eq 0) { continue }

        $real = 0
        foreach ($one in $m) {
            $v = $one.Value
            $safe = $false
            switch ($cat) {
                'PUBLIC_IP' {
                    foreach ($a in $ipAllow) { if ($v -match $a) { $safe = $true; break } }
                }
                'PERSONAL_EMAIL' {
                    if ($v -match $emailAllow) { $safe = $true }
                    if ($v -match $emailNotEmail) { $safe = $true }
                }
                'PHONE' { if ($v -match $phoneAllow) { $safe = $true } }
                'HARDCODED_SECRET' { if ($v -match $secretAllow) { $safe = $true } }
                'PRIVATE_KEY' { }
                'API_KEY' { if ($v -match $secretAllow) { $safe = $true } }
            }
            if (-not $safe) { $real++ }
        }
        if ($real -gt 0) {
            $rowHits[$cat] = $real
            $totals[$cat] += $real
            $hitFiles++
        }
    }

    if ($rowHits.Count -gt 0) {
        $desc = ($rowHits.GetEnumerator() | Sort-Object Name | ForEach-Object { $_.Name + '=' + $_.Value }) -join ', '
        $lines.Add(('[命中] ' + $rel + '  ->  ' + $desc))
    }
}

$lines.Add('')
$lines.Add('=== 汇总 ===')
$summaryParts = @()
foreach ($k in $patterns.Keys) { $summaryParts += ($totals[$k].ToString() + ' ' + $k) }
$lines.Add($summaryParts -join ' / ')
$lines.Add('命中文件数：' + $hitFiles)

$allZero = $true
foreach ($k in $totals.Keys) { if ($totals[$k] -gt 0) { $allZero = $false } }
if ($allZero) {
    $lines.Add('结论：PASS（6 类风险全部为 0，可以安全提交）')
} else {
    $lines.Add('结论：FAIL（存在未脱敏内容，禁止提交与推送）')
}

$lines | ForEach-Object { Write-Output $_ }
if ($LogPath) {
    $dir = Split-Path -Parent $LogPath
    if ($dir -and -not (Test-Path -LiteralPath $dir)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $utf8 = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($LogPath, $lines, $utf8)
}

if ($allZero) { exit 0 } else { exit 1 }
