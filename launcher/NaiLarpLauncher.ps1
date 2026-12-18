<#
.SYNOPSIS
    NaiLarp Windows GUI Launcher (WPF / PowerShell 5.1+).
.DESCRIPTION
    Provides a lightweight, dependency-free dark-theme GUI to configure, complete
    official third-party runtime DLLs (Microsoft D3D12 Agility SDK, NVIDIA DLSS /
    Streamline, AMD FidelityFX FSR, optional SDL3), and launch larp.exe with
    verified CLI flags, options.ini keys, and documented LARP_* variables.
#>
param(
    [string]$RootDir,
    [switch]$SelfTest
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

Add-Type -AssemblyName PresentationFramework
Add-Type -AssemblyName PresentationCore
Add-Type -AssemblyName WindowsBase
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

# ---------------------------------------------------------------------------
# Path & Mode Resolution (Packaged Folder vs Source Tree)
# ---------------------------------------------------------------------------
function Resolve-LauncherContext {
    param([string]$ExplicitRoot)

    $scriptDir = $PSScriptRoot
    $scriptLeaf = (Split-Path -Leaf $scriptDir).ToLowerInvariant()
    $candidateRoot = if ($ExplicitRoot) {
        $ExplicitRoot
    } elseif ($scriptLeaf -in @('bin', 'launcher')) {
        Split-Path -Parent $scriptDir
    } else {
        $scriptDir
    }

    $isSourceTree = (Test-Path -LiteralPath (Join-Path $candidateRoot 'Cargo.toml')) -and
                    (Test-Path -LiteralPath (Join-Path $candidateRoot 'apps\larp\Cargo.toml'))

    if ($isSourceTree -and -not $ExplicitRoot) {
        $localRoot = Join-Path $env:LOCALAPPDATA 'larp'
        $configDir = $localRoot
        $cacheDir  = Join-Path $localRoot 'cache'
        $dataDir   = Join-Path $localRoot 'data'
        $logsDir   = Join-Path $localRoot 'logs'
    } else {
        $configDir = $candidateRoot
        $cacheDir  = Join-Path $candidateRoot 'cache'
        $dataDir   = Join-Path $candidateRoot 'data'
        $logsDir   = Join-Path $candidateRoot 'logs'
    }

    return [pscustomobject]@{
        ScriptDir    = $scriptDir
        PackageRoot  = $candidateRoot
        IsSourceTree = $isSourceTree
        ConfigDir    = $configDir
        CacheDir     = $cacheDir
        DataDir      = $dataDir
        LogsDir      = $logsDir
        GameDirFile  = Join-Path $configDir 'game-dir.txt'
        OptionsIni   = Join-Path $configDir 'options.ini'
        LauncherIni  = Join-Path $configDir 'launcher.ini'
    }
}

function Find-DefaultLarpExe {
    param([pscustomobject]$Ctx)

    $candidates = @(
        (Join-Path $Ctx.PackageRoot 'bin\larp.exe'),
        (Join-Path $Ctx.ScriptDir 'larp.exe'),
        (Join-Path $Ctx.PackageRoot 'larp.exe'),
        (Join-Path $Ctx.PackageRoot 'target\release-max\larp.exe'),
        (Join-Path $Ctx.PackageRoot 'target\release\larp.exe'),
        (Join-Path $Ctx.PackageRoot 'target\debug\larp.exe')
    )
    foreach ($c in $candidates) {
        if (Test-Path -LiteralPath $c -PathType Leaf) {
            return $c
        }
    }
    return (Join-Path $Ctx.PackageRoot 'bin\larp.exe')
}

# ---------------------------------------------------------------------------
# Official Third-Party Runtime DLL Manifest & Inspection
# ---------------------------------------------------------------------------
$script:RuntimeSources = [ordered]@{
    AgilityUrl       = 'https://api.nuget.org/v3-flatcontainer/microsoft.direct3d.d3d12/1.620.2/microsoft.direct3d.d3d12.1.620.2.nupkg'
    DlssSrUrl        = 'https://raw.githubusercontent.com/NVIDIA/DLSS/main/lib/Windows_x86_64/rel/nvngx_dlss.dll'
    StreamlineUrl    = 'https://github.com/NVIDIA-RTX/Streamline/releases/download/v2.14.16/streamline-sdk-v2.14.16.zip'
    FsrLoaderUrl     = 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/main/Kits/FidelityFX/signedbin/amd_fidelityfx_loader_dx12.dll'
    FsrUpscalerUrl   = 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/main/Kits/FidelityFX/signedbin/amd_fidelityfx_upscaler_dx12.dll'
    FsrFgUrl         = 'https://raw.githubusercontent.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK/main/Kits/FidelityFX/signedbin/amd_fidelityfx_framegeneration_dx12.dll'
    Sdl3Url          = 'https://github.com/libsdl-org/SDL/releases/download/release-3.4.22/SDL3-3.4.22-win32-x64.zip'
    VcRedistUrl      = 'https://aka.ms/vs/17/release/vc_redist.x64.exe'
}

function Resolve-MirrorUrl {
    param([string]$Url, [string]$GitHubProxy)
    $p = if ($null -eq $GitHubProxy) { '' } else { $GitHubProxy.Trim() }
    if (-not $p) { return $Url }
    if ($Url -match '^https://(github\.com|raw\.githubusercontent\.com)/') {
        if (-not $p.EndsWith('/')) { $p += '/' }
        return ($p + $Url)
    }
    return $Url
}

function Test-NonEmptyPeFile {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
    try {
        $fi = Get-Item -LiteralPath $Path -ErrorAction Stop
        if ($fi.Length -lt 64) { return $false }
        $fs = [System.IO.File]::OpenRead($Path)
        try {
            $b0 = $fs.ReadByte()
            $b1 = $fs.ReadByte()
            return ($b0 -eq 0x4D -and $b1 -eq 0x5A) # 'MZ'
        } finally {
            $fs.Dispose()
        }
    } catch {
        return $false
    }
}

function Get-RuntimeDllStatus {
    param([string]$LarpExePath)

    $binDir = if ($LarpExePath) { Split-Path -Parent $LarpExePath } else { '' }
    $sys32  = Join-Path $env:SystemRoot 'System32'

    $agilityOk = $false
    $dlssOk    = $false
    $slOk      = $false
    $fsrOk     = $false
    $sdl3Ok    = $false

    if ($binDir) {
        $agilityOk = Test-Path -LiteralPath (Join-Path $binDir 'D3D12\D3D12Core.dll') -PathType Leaf
        $dlssOk    = Test-Path -LiteralPath (Join-Path $binDir 'dlss\nvngx_dlss.dll') -PathType Leaf
        $slOk      = (Test-Path -LiteralPath (Join-Path $binDir 'dlss\nvngx_dlssg.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'streamline\sl.interposer.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'streamline\sl.common.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'streamline\sl.dlss_g.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'streamline\sl.reflex.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'streamline\sl.pcl.dll') -PathType Leaf)
        $fsrOk     = (Test-Path -LiteralPath (Join-Path $binDir 'fsr\amd_fidelityfx_loader_dx12.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'fsr\amd_fidelityfx_upscaler_dx12.dll') -PathType Leaf) -and
                     (Test-Path -LiteralPath (Join-Path $binDir 'fsr\amd_fidelityfx_framegeneration_dx12.dll') -PathType Leaf)
        $sdl3Ok    = Test-Path -LiteralPath (Join-Path $binDir 'SDL3.dll') -PathType Leaf
    }

    $vcLocal = $binDir -and
               (Test-Path -LiteralPath (Join-Path $binDir 'msvcp140.dll') -PathType Leaf) -and
               (Test-Path -LiteralPath (Join-Path $binDir 'vcruntime140_1.dll') -PathType Leaf)
    $vcSys   = (Test-Path -LiteralPath (Join-Path $sys32 'msvcp140.dll') -PathType Leaf) -and
               (Test-Path -LiteralPath (Join-Path $sys32 'vcruntime140_1.dll') -PathType Leaf)
    $vcOk    = $vcLocal -or $vcSys

    $missingCore = New-Object System.Collections.Generic.List[string]
    if (-not $agilityOk) { $missingCore.Add('D3D12 Agility SDK 1.620.2') }
    if (-not $dlssOk)    { $missingCore.Add('NVIDIA DLSS') }
    if (-not $slOk)      { $missingCore.Add('NVIDIA Streamline / DLSS-G') }
    if (-not $fsrOk)     { $missingCore.Add('AMD FSR 3.1/4') }

    return [pscustomobject]@{
        BinDir      = $binDir
        Agility     = $agilityOk
        Dlss        = $dlssOk
        Streamline  = $slOk
        Fsr         = $fsrOk
        Sdl3        = $sdl3Ok
        VcRuntime   = $vcOk
        MissingCore = $missingCore.ToArray()
    }
}

function Extract-ZipEntriesToMap {
    param(
        [string]$ZipPath,
        [System.Collections.IDictionary]$EntryToTargets
    )
    $archive = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
    try {
        $extracted = 0
        foreach ($entry in $archive.Entries) {
            $norm = $entry.FullName.Replace('\', '/')
            foreach ($pattern in $EntryToTargets.Keys) {
                if ($norm.Equals($pattern, [System.StringComparison]::OrdinalIgnoreCase)) {
                    $targets = @($EntryToTargets[$pattern])
                    foreach ($dest in $targets) {
                        $parent = Split-Path -Parent $dest
                        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
                            New-Item -ItemType Directory -Force -Path $parent | Out-Null
                        }
                        $tmp = "$dest.tmp"
                        [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmp, $true)
                        if (-not (Test-NonEmptyPeFile -Path $tmp)) {
                            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
                            throw "Extracted file failed PE header check: $dest"
                        }
                        Move-Item -LiteralPath $tmp -Destination $dest -Force
                        $extracted++
                    }
                }
            }
        }
        return $extracted
    } finally {
        $archive.Dispose()
    }
}

# ---------------------------------------------------------------------------
# INI Helpers (Preserves Existing Comments & Unknown Keys in options.ini)
# ---------------------------------------------------------------------------
function Read-SimpleIni {
    param([string]$Path)
    $map = [ordered]@{}
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return $map
    }
    foreach ($line in (Get-Content -LiteralPath $Path -Encoding UTF8)) {
        $clean = ($line -replace '^\s*[;#].*$', '').Trim()
        if (-not $clean) { continue }
        if ($clean -match '^([^=]+?)=(.*)$') {
            $k = $Matches[1].Trim().ToLowerInvariant()
            $v = ($Matches[2] -replace '\s+[;#].*$', '').Trim()
            if ($k) { $map[$k] = $v }
        }
    }
    return $map
}

function Write-IniPreservingComments {
    param(
        [string]$Path,
        [System.Collections.IDictionary]$Updates,
        [string[]]$DefaultHeader = @()
    )
    $parent = Split-Path -Parent $Path
    if ($parent -and -not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }

    $written = @{}
    $outLines = New-Object System.Collections.Generic.List[string]

    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        foreach ($line in (Get-Content -LiteralPath $Path -Encoding UTF8)) {
            if ($line -match '^\s*([A-Za-z0-9_.-]+)\s*=') {
                $key = $Matches[1].ToLowerInvariant()
                if ($Updates.Contains($key)) {
                    $outLines.Add("$key = $($Updates[$key])")
                    $written[$key] = $true
                    continue
                }
            }
            $outLines.Add($line)
        }
    } else {
        foreach ($h in $DefaultHeader) {
            $outLines.Add($h)
        }
    }

    foreach ($k in $Updates.Keys) {
        $kl = $k.ToLowerInvariant()
        if (-not $written.ContainsKey($kl)) {
            $outLines.Add("$kl = $($Updates[$k])")
        }
    }

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllLines($Path, $outLines, $utf8NoBom)
}

# ---------------------------------------------------------------------------
# Config Load / Save & Launch Plan Construction
# ---------------------------------------------------------------------------
function Get-DefaultConfig {
    param([pscustomobject]$Ctx)
    return [ordered]@{
        game_dir         = ''
        larp_exe         = (Find-DefaultLarpExe -Ctx $Ctx)
        github_proxy     = ''
        console          = 'series-x'
        frame_rate       = '60'
        display_mode     = 'borderless'
        resolution       = 'default'
        upscaler         = 'default'
        upscaler_scale   = 'default'
        dlss_preset      = 'default'
        frame_generation = 'default'
        frame_generator  = 'default'
        controls         = 'auto'
        stream_budget    = 'default'
        pipeline_wait_ms = '8'
        language         = 'auto'
        perf_overlay     = 'off'
        skip_intro       = $true
        hdr              = $false
        no_tearing       = $false
        gpu_debug        = $false
        extra_env        = ''
    }
}

function Load-LauncherConfig {
    param([pscustomobject]$Ctx)

    $cfg = Get-DefaultConfig -Ctx $Ctx

    if (Test-Path -LiteralPath $Ctx.GameDirFile -PathType Leaf) {
        $first = (Get-Content -LiteralPath $Ctx.GameDirFile -TotalCount 1 -Encoding UTF8)
        if ($null -ne $first) { $cfg['game_dir'] = $first.Trim() }
    }

    $opt = Read-SimpleIni -Path $Ctx.OptionsIni
    if ($opt.Contains('frame_rate'))       { $cfg['frame_rate']       = $opt['frame_rate'] }
    if ($opt.Contains('stream_budget'))    { $cfg['stream_budget']    = $opt['stream_budget'] }
    if ($opt.Contains('pipeline_wait_ms')) { $cfg['pipeline_wait_ms'] = $opt['pipeline_wait_ms'] }
    if ($opt.Contains('gpu_debug'))        { $cfg['gpu_debug']        = ($opt['gpu_debug'].ToLowerInvariant() -eq 'on') }

    $lch = Read-SimpleIni -Path $Ctx.LauncherIni
    foreach ($key in @(
        'larp_exe', 'github_proxy', 'console', 'display_mode', 'resolution', 'upscaler',
        'upscaler_scale', 'dlss_preset', 'frame_generation', 'frame_generator',
        'controls', 'language', 'perf_overlay', 'extra_env'
    )) {
        if ($lch.Contains($key)) {
            if ($key -eq 'larp_exe' -and -not $lch[$key]) { continue }
            $cfg[$key] = $lch[$key]
        }
    }
    if ($lch.Contains('frame_rate') -and -not $opt.Contains('frame_rate')) {
        $cfg['frame_rate'] = $lch['frame_rate']
    }
    foreach ($bkey in @('skip_intro', 'hdr', 'no_tearing')) {
        if ($lch.Contains($bkey)) {
            $cfg[$bkey] = ($lch[$bkey].ToLowerInvariant() -in @('1', 'true', 'on', 'yes'))
        }
    }

    if (-not (Test-Path -LiteralPath $cfg['larp_exe'] -PathType Leaf)) {
        $autoExe = Find-DefaultLarpExe -Ctx $Ctx
        if (Test-Path -LiteralPath $autoExe -PathType Leaf) {
            $cfg['larp_exe'] = $autoExe
        }
    }

    return $cfg
}

function Validate-LauncherConfig {
    param([System.Collections.IDictionary]$Cfg, [switch]$RequirePaths)

    $errors = New-Object System.Collections.Generic.List[string]

    $fr = ([string]$Cfg['frame_rate']).Trim().ToLowerInvariant()
    if ($fr -ne '' -and $fr -ne 'default') {
        if ($fr -notmatch '^[1-9][0-9]{0,3}$' -or [int]$fr -gt 1000) {
            $errors.Add("帧率上限必须为 default 或 1~1000 的整数（当前: $($Cfg['frame_rate'])）。")
        }
    }

    $sb = ([string]$Cfg['stream_budget']).Trim().ToLowerInvariant()
    if ($sb -ne '' -and $sb -ne 'default') {
        if ($sb -notmatch '^[1-9][0-9]{0,6}$' -or [int64]$sb -gt 1048576) {
            $errors.Add("流式显存预算必须为 default 或 1~1048576 的整数 MB（当前: $($Cfg['stream_budget'])）。")
        }
    }

    $pw = ([string]$Cfg['pipeline_wait_ms']).Trim().ToLowerInvariant()
    if ($pw -ne '' -and $pw -notin @('default', 'off', '0')) {
        if ($pw -notmatch '^[1-9][0-9]{0,3}$' -or [int]$pw -gt 1000) {
            $errors.Add("管线等待上限必须为 default / off / 0~1000 的整数 ms（当前: $($Cfg['pipeline_wait_ms'])）。")
        }
    }

    $proxy = ([string]$Cfg['github_proxy']).Trim()
    if ($proxy -and $proxy -notmatch '^https?://') {
        $errors.Add("GitHub 加速前缀必须以 https:// 或 http:// 开头（或留空直连官方源）。")
    }

    $extra = ([string]$Cfg['extra_env']).Trim()
    if ($extra) {
        foreach ($part in ($extra -split ';')) {
            $item = $part.Trim()
            if (-not $item) { continue }
            if ($item -notmatch '^[A-Za-z_][A-Za-z0-9_]*=.*$') {
                $errors.Add("附加环境变量格式无效: '$item'（应为 KEY=VALUE，多项用分号 ; 分隔）。")
            }
        }
    }

    if ($RequirePaths) {
        $gd = ([string]$Cfg['game_dir']).Trim()
        if (-not $gd) {
            $errors.Add('请先选择游戏目录（需包含 game_scarlett_master.exe）。')
        } elseif (-not (Test-Path -LiteralPath (Join-Path $gd 'game_scarlett_master.exe') -PathType Leaf)) {
            $errors.Add("游戏目录下未找到 game_scarlett_master.exe: $gd")
        }

        $exe = ([string]$Cfg['larp_exe']).Trim()
        if (-not $exe -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
            $errors.Add("未找到 larp.exe: $exe")
        }
    }

    return $errors.ToArray()
}

function Save-LauncherConfig {
    param(
        [pscustomobject]$Ctx,
        [System.Collections.IDictionary]$Cfg
    )

    if (-not (Test-Path -LiteralPath $Ctx.ConfigDir)) {
        New-Item -ItemType Directory -Force -Path $Ctx.ConfigDir | Out-Null
    }

    $utf8NoBom = New-Object System.Text.UTF8Encoding($false)

    $gameDir = ([string]$Cfg['game_dir']).Trim()
    if ($gameDir) {
        [System.IO.File]::WriteAllText($Ctx.GameDirFile, ($gameDir + [Environment]::NewLine), $utf8NoBom)
    }

    $optUpdates = [ordered]@{}
    $fr = ([string]$Cfg['frame_rate']).Trim().ToLowerInvariant()
    if ($fr -match '^[1-9][0-9]{0,3}$' -and [int]$fr -le 1000) {
        $optUpdates['frame_rate'] = $fr
    }
    $sb = ([string]$Cfg['stream_budget']).Trim().ToLowerInvariant()
    $optUpdates['stream_budget'] = if ($sb) { $sb } else { 'default' }
    $pw = ([string]$Cfg['pipeline_wait_ms']).Trim().ToLowerInvariant()
    $optUpdates['pipeline_wait_ms'] = if ($pw) { $pw } else { 'default' }
    $optUpdates['gpu_debug'] = if ($Cfg['gpu_debug']) { 'on' } else { 'off' }

    Write-IniPreservingComments -Path $Ctx.OptionsIni -Updates $optUpdates -DefaultHeader @(
        '; NaiLarp / Larp options.ini (compatible with CLI launchers)',
        ''
    )

    $lchUpdates = [ordered]@{
        larp_exe         = ([string]$Cfg['larp_exe']).Trim()
        github_proxy     = ([string]$Cfg['github_proxy']).Trim()
        console          = ([string]$Cfg['console']).Trim().ToLowerInvariant()
        frame_rate       = if ($fr) { $fr } else { 'default' }
        display_mode     = ([string]$Cfg['display_mode']).Trim().ToLowerInvariant()
        resolution       = ([string]$Cfg['resolution']).Trim().ToLowerInvariant()
        upscaler         = ([string]$Cfg['upscaler']).Trim().ToLowerInvariant()
        upscaler_scale   = ([string]$Cfg['upscaler_scale']).Trim().ToLowerInvariant()
        dlss_preset      = ([string]$Cfg['dlss_preset']).Trim()
        frame_generation = ([string]$Cfg['frame_generation']).Trim().ToLowerInvariant()
        frame_generator  = ([string]$Cfg['frame_generator']).Trim().ToLowerInvariant()
        controls         = ([string]$Cfg['controls']).Trim().ToLowerInvariant()
        language         = ([string]$Cfg['language']).Trim()
        perf_overlay     = ([string]$Cfg['perf_overlay']).Trim().ToLowerInvariant()
        skip_intro       = if ($Cfg['skip_intro']) { 'on' } else { 'off' }
        hdr              = if ($Cfg['hdr'])        { 'on' } else { 'off' }
        no_tearing       = if ($Cfg['no_tearing']) { 'on' } else { 'off' }
        extra_env        = ([string]$Cfg['extra_env']).Trim()
    }

    Write-IniPreservingComments -Path $Ctx.LauncherIni -Updates $lchUpdates -DefaultHeader @(
        '; NaiLarp GUI Launcher settings',
        ''
    )
}

function Build-LaunchPlan {
    param(
        [pscustomobject]$Ctx,
        [System.Collections.IDictionary]$Cfg
    )

    $exePath = ([string]$Cfg['larp_exe']).Trim()
    $exeDir  = Split-Path -Parent $exePath
    $gameExe = Join-Path ([string]$Cfg['game_dir']).Trim() 'game_scarlett_master.exe'

    $envMap = [ordered]@{}
    $envMap['LARP_CACHE_DIR'] = $Ctx.CacheDir
    $envMap['LARP_DATA_DIR']  = $Ctx.DataDir

    # Auto-wire DLSS / Streamline / FSR directories beside larp.exe if present
    $dlssDir = Join-Path $exeDir 'dlss'
    if (Test-Path -LiteralPath $dlssDir -PathType Container) {
        $envMap['LARP_DLSS_PATH'] = $dlssDir
    }
    $slDir = Join-Path $exeDir 'streamline'
    if (Test-Path -LiteralPath (Join-Path $slDir 'sl.interposer.dll') -PathType Leaf) {
        $envMap['LARP_STREAMLINE_DIR'] = $slDir
    }
    $fsrDir = Join-Path $exeDir 'fsr'
    if (Test-Path -LiteralPath $fsrDir -PathType Container) {
        $envMap['LARP_FSR_PATH'] = $fsrDir
    }

    $fr = ([string]$Cfg['frame_rate']).Trim().ToLowerInvariant()
    if ($fr -and $fr -ne 'default') { $envMap['LARP_FRAME_RATE'] = $fr }

    $dm = ([string]$Cfg['display_mode']).Trim().ToLowerInvariant()
    if ($dm -and $dm -ne 'default') { $envMap['LARP_DISPLAY_MODE'] = $dm }

    $res = ([string]$Cfg['resolution']).Trim().ToLowerInvariant()
    if ($res -and $res -ne 'default') { $envMap['LARP_RESOLUTION'] = $res }

    $up = ([string]$Cfg['upscaler']).Trim().ToLowerInvariant()
    if ($up -and $up -ne 'default') { $envMap['LARP_UPSCALER'] = $up }

    $scale = ([string]$Cfg['upscaler_scale']).Trim().ToLowerInvariant()
    if ($scale -and $scale -ne 'default') { $envMap['LARP_UPSCALER_SCALE'] = $scale }

    $preset = ([string]$Cfg['dlss_preset']).Trim()
    if ($preset -and $preset.ToLowerInvariant() -ne 'default') { $envMap['LARP_DLSS_PRESET'] = $preset }

    $fg = ([string]$Cfg['frame_generation']).Trim().ToLowerInvariant()
    if ($fg -and $fg -ne 'default') { $envMap['LARP_FRAME_GENERATION'] = $fg }

    $fgg = ([string]$Cfg['frame_generator']).Trim().ToLowerInvariant()
    if ($fgg -and $fgg -ne 'default') { $envMap['LARP_FRAME_GENERATOR'] = $fgg }

    $ctrl = ([string]$Cfg['controls']).Trim().ToLowerInvariant()
    if ($ctrl -and $ctrl -ne 'auto') { $envMap['LARP_CONTROLS'] = $ctrl }

    $pw = ([string]$Cfg['pipeline_wait_ms']).Trim().ToLowerInvariant()
    if ($pw -and $pw -notin @('default', 'off', '0')) { $envMap['LARP_PIPELINE_WAIT_MS'] = $pw }

    $lang = ([string]$Cfg['language']).Trim()
    if ($lang -and $lang.ToLowerInvariant() -ne 'auto') { $envMap['LARP_LANGUAGE'] = $lang }

    $ov = ([string]$Cfg['perf_overlay']).Trim().ToLowerInvariant()
    if ($ov -and $ov -ne 'off') { $envMap['LARP_PERF_OVERLAY'] = $ov }

    if ($Cfg['skip_intro']) { $envMap['LARP_SKIP_INTRO'] = '1' }
    if ($Cfg['hdr'])        { $envMap['LARP_HDR'] = '1' }
    if ($Cfg['no_tearing']) { $envMap['LARP_NO_TEARING'] = '1' }
    if ($Cfg['gpu_debug'])  { $envMap['LARP_D3D12_DRED'] = '1' }

    # Safe documented runtime defaults (leave system responsive during first shader compile)
    $envMap['LARP_PIPELINE_HOLD_PRIORITY'] = 'below_normal'
    $envMap['LARP_WAIT_SPIN_US']           = '0'
    $envMap['LARP_DSTORAGE_STAGING_MB']    = '128'
    $envMap['LARP_XMA_PRIORITY']           = '0'

    # Apply user custom overrides last so they always take precedence
    $extra = ([string]$Cfg['extra_env']).Trim()
    if ($extra) {
        foreach ($part in ($extra -split ';')) {
            $item = $part.Trim()
            if (-not $item) { continue }
            $idx = $item.IndexOf('=')
            if ($idx -gt 0) {
                $ek = $item.Substring(0, $idx).Trim()
                $ev = $item.Substring($idx + 1).Trim()
                if ($ek) { $envMap[$ek] = $ev }
            }
        }
    }

    $console = ([string]$Cfg['console']).Trim().ToLowerInvariant()
    if ($console -notin @('series-x', 'series-s')) { $console = 'series-x' }

    $cliArgs = New-Object System.Collections.Generic.List[string]
    $cliArgs.Add('run')
    $cliArgs.Add("`"$gameExe`"")
    $cliArgs.Add('--execute')
    $cliArgs.Add('--console')
    $cliArgs.Add($console)

    $sb = ([string]$Cfg['stream_budget']).Trim().ToLowerInvariant()
    if ($sb -and $sb -ne 'default') {
        $cliArgs.Add('--stream-budget')
        $cliArgs.Add($sb)
    }

    if ($Cfg['skip_intro']) {
        $cliArgs.Add('--')
        $cliArgs.Add('-skipToIIS')
    }

    return [pscustomobject]@{
        Executable  = $exePath
        WorkingDir  = $Ctx.ConfigDir
        Arguments   = $cliArgs.ToArray()
        Environment = $envMap
    }
}

function Get-GpuSummary {
    try {
        $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction Stop |
            Where-Object { $_.Name -and $_.Name -notmatch 'Basic|Virtual|Remote|Indirect' })
        if ($gpus.Count -gt 0) {
            return (($gpus | ForEach-Object { "$($_.Name) (驱动 $($_.DriverVersion))" }) -join '  |  ')
        }
    } catch { }
    return '未检测到独立显卡信息'
}

function Write-SystemLog {
    param([pscustomobject]$Ctx, [System.Collections.IDictionary]$Cfg)
    try {
        $gpu = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -and $_.Name -notmatch 'Basic|Virtual|Remote|Indirect' })
        $cpu = (Get-CimInstance Win32_Processor -ErrorAction SilentlyContinue | Select-Object -First 1).Name
        $os  = Get-CimInstance Win32_OperatingSystem -ErrorAction SilentlyContinue
        $lines = @(
            'graphics: ' + (($gpu | ForEach-Object { "$($_.Name) (driver $($_.DriverVersion))" }) -join '; ')
            "cpu:      $cpu"
            ('ram:      {0:N1} GB, commit limit {1:N1} GB' -f ($os.TotalVisibleMemorySize / 1MB), ($os.TotalVirtualMemorySize / 1MB))
            "windows:  $($os.Caption) $($os.Version) (build $($os.BuildNumber))"
            "console:  $($Cfg['console'])"
            "options:  fps=$($Cfg['frame_rate']) res=$($Cfg['resolution']) upscaler=$($Cfg['upscaler'])/$($Cfg['upscaler_scale']) fg=$($Cfg['frame_generation']) stream_budget=$($Cfg['stream_budget']) pipeline_wait_ms=$($Cfg['pipeline_wait_ms'])"
        )
        $utf8NoBom = New-Object System.Text.UTF8Encoding($false)
        [System.IO.File]::WriteAllLines((Join-Path $Ctx.LogsDir 'system.log'), $lines, $utf8NoBom)
    } catch { }
}

# ---------------------------------------------------------------------------
# Background Official DLL Downloader ScriptBlock (Non-Blocking Runspace)
# ---------------------------------------------------------------------------
$script:DownloadWorkerBlock = {
    param(
        [string]$BinDir,
        [hashtable]$Sources,
        [string]$GitHubProxy,
        [string[]]$Targets,
        [hashtable]$Shared
    )

    $ErrorActionPreference = 'Stop'
    Add-Type -AssemblyName System.IO.Compression
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    try {
        [System.Net.ServicePointManager]::SecurityProtocol =
            [System.Net.ServicePointManager]::SecurityProtocol -bor [System.Net.SecurityProtocolType]::Tls12
    } catch { }

    function Apply-Proxy {
        param([string]$Url, [string]$Proxy)
        $p = if ($null -eq $Proxy) { '' } else { $Proxy.Trim() }
        if (-not $p) { return $Url }
        if ($Url -match '^https://(github\.com|raw\.githubusercontent\.com)/') {
            if (-not $p.EndsWith('/')) { $p += '/' }
            return ($p + $Url)
        }
        return $Url
    }

    function Test-Pe {
        param([string]$Path)
        if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) { return $false }
        $fi = Get-Item -LiteralPath $Path
        if ($fi.Length -lt 64) { return $false }
        $fs = [System.IO.File]::OpenRead($Path)
        try { return ($fs.ReadByte() -eq 0x4D -and $fs.ReadByte() -eq 0x5A) } finally { $fs.Dispose() }
    }

    function Download-Stream {
        param([string]$Label, [string]$Url, [string]$DestPath, [double]$StepBase, [double]$StepSpan)

        $finalUrl = Apply-Proxy -Url $Url -Proxy $GitHubProxy
        $parent = Split-Path -Parent $DestPath
        if ($parent -and -not (Test-Path -LiteralPath $parent)) {
            New-Item -ItemType Directory -Force -Path $parent | Out-Null
        }
        $tmp = "$DestPath.download.tmp"
        if (Test-Path -LiteralPath $tmp) { Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue }

        $Shared['Status'] = "正在连接：$Label ..."
        $req = [System.Net.HttpWebRequest]::Create($finalUrl)
        $req.UserAgent = 'NaiLarpLauncher/1.0'
        $req.Timeout = 30000
        $req.ReadWriteTimeout = 60000
        $req.AllowAutoRedirect = $true

        $resp = $req.GetResponse()
        try {
            $total = $resp.ContentLength
            $inStream = $resp.GetResponseStream()
            $outStream = [System.IO.File]::Create($tmp)
            try {
                $buf = New-Object byte[] 65536
                [long]$readTotal = 0
                $sw = [System.Diagnostics.Stopwatch]::StartNew()
                while ($true) {
                    if ($Shared['Cancel']) {
                        throw [System.OperationCanceledException]::new('用户已取消下载')
                    }
                    $n = $inStream.Read($buf, 0, $buf.Length)
                    if ($n -le 0) { break }
                    $outStream.Write($buf, 0, $n)
                    $readTotal += $n
                    if ($sw.ElapsedMilliseconds -ge 120) {
                        $sw.Restart()
                        $mb = $readTotal / 1MB
                        if ($total -gt 0) {
                            $totMb = $total / 1MB
                            $frac = [Math]::Min(1.0, [double]$readTotal / [double]$total)
                            $Shared['Percent'] = [int]($StepBase + $StepSpan * $frac)
                            $Shared['Status']  = ("正在下载 {0}: {1:N1} / {2:N1} MB ({3:N0}%)" -f $Label, $mb, $totMb, ($frac * 100.0))
                        } else {
                            $Shared['Status']  = ("正在下载 {0}: {1:N1} MB ..." -f $Label, $mb)
                        }
                    }
                }
            } finally {
                $outStream.Dispose()
                $inStream.Dispose()
            }
        } finally {
            $resp.Close()
        }

        if ($Shared['Cancel']) {
            Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
            throw [System.OperationCanceledException]::new('用户已取消下载')
        }
        Move-Item -LiteralPath $tmp -Destination $DestPath -Force
    }

    function Extract-FromZip {
        param([string]$ZipPath, [hashtable]$Map)
        $arch = [System.IO.Compression.ZipFile]::OpenRead($ZipPath)
        try {
            $found = 0
            foreach ($entry in $arch.Entries) {
                $norm = $entry.FullName.Replace('\', '/')
                foreach ($key in $Map.Keys) {
                    if ($norm.Equals($key, [System.StringComparison]::OrdinalIgnoreCase)) {
                        foreach ($dest in @($Map[$key])) {
                            $parent = Split-Path -Parent $dest
                            if ($parent -and -not (Test-Path -LiteralPath $parent)) {
                                New-Item -ItemType Directory -Force -Path $parent | Out-Null
                            }
                            $tmp = "$dest.tmp"
                            [System.IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $tmp, $true)
                            if (-not (Test-Pe -Path $tmp)) {
                                Remove-Item -LiteralPath $tmp -Force -ErrorAction SilentlyContinue
                                throw "解压校验失败（非有效 DLL）: $dest"
                            }
                            Move-Item -LiteralPath $tmp -Destination $dest -Force
                            $found++
                        }
                    }
                }
            }
            if ($found -eq 0) { throw "压缩包中未找到预期的 DLL 文件: $ZipPath" }
        } finally {
            $arch.Dispose()
        }
    }

    $tempDir = Join-Path ([System.IO.Path]::GetTempPath()) ("nailarp-dlls-" + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Force -Path $tempDir | Out-Null

    try {
        $count = [Math]::Max(1, $Targets.Count)
        $span  = 100.0 / $count
        $idx   = 0

        foreach ($t in $Targets) {
            if ($Shared['Cancel']) { throw [System.OperationCanceledException]::new('用户已取消下载') }
            $base = $idx * $span

            switch ($t) {
                'agility' {
                    $pkg = Join-Path $tempDir 'agility.nupkg'
                    Download-Stream -Label 'DirectX 12 Agility SDK 1.620.2' -Url $Sources['AgilityUrl'] -DestPath $pkg -StepBase $base -StepSpan ($span * 0.85)
                    $Shared['Status'] = '正在解压 DirectX 12 Agility SDK (x64)...'
                    Extract-FromZip -ZipPath $pkg -Map @{
                        'build/native/bin/x64/D3D12Core.dll'      = (Join-Path $BinDir 'D3D12\D3D12Core.dll')
                        'build/native/bin/x64/d3d12SDKLayers.dll' = (Join-Path $BinDir 'D3D12\d3d12SDKLayers.dll')
                    }
                }
                'dlss' {
                    $dst = Join-Path $BinDir 'dlss\nvngx_dlss.dll'
                    $tmp = Join-Path $tempDir 'nvngx_dlss.dll'
                    Download-Stream -Label 'NVIDIA DLSS (nvngx_dlss.dll)' -Url $Sources['DlssSrUrl'] -DestPath $tmp -StepBase $base -StepSpan $span
                    if (-not (Test-Pe -Path $tmp)) { throw 'nvngx_dlss.dll 校验失败（可能网络被拦截）' }
                    $p = Split-Path -Parent $dst
                    if (-not (Test-Path -LiteralPath $p)) { New-Item -ItemType Directory -Force -Path $p | Out-Null }
                    Move-Item -LiteralPath $tmp -Destination $dst -Force
                }
                'streamline' {
                    $zip = Join-Path $tempDir 'streamline.zip'
                    Download-Stream -Label 'NVIDIA Streamline + DLSS-G (v2.14.16)' -Url $Sources['StreamlineUrl'] -DestPath $zip -StepBase $base -StepSpan ($span * 0.85)
                    $Shared['Status'] = '正在解压 NVIDIA Streamline 与 DLSS 帧生成 DLL...'
                    $map = @{
                        'bin/x64/nvngx_dlssg.dll'   = @(
                            (Join-Path $BinDir 'dlss\nvngx_dlssg.dll'),
                            (Join-Path $BinDir 'streamline\nvngx_dlssg.dll')
                        )
                        'bin/x64/sl.interposer.dll' = (Join-Path $BinDir 'streamline\sl.interposer.dll')
                        'bin/x64/sl.common.dll'     = (Join-Path $BinDir 'streamline\sl.common.dll')
                        'bin/x64/sl.dlss_g.dll'     = (Join-Path $BinDir 'streamline\sl.dlss_g.dll')
                        'bin/x64/sl.reflex.dll'     = (Join-Path $BinDir 'streamline\sl.reflex.dll')
                        'bin/x64/sl.pcl.dll'        = (Join-Path $BinDir 'streamline\sl.pcl.dll')
                    }
                    # Also populate nvngx_dlss.dll from the same archive if not yet present
                    $dlssDst = Join-Path $BinDir 'dlss\nvngx_dlss.dll'
                    if (-not (Test-Path -LiteralPath $dlssDst -PathType Leaf)) {
                        $map['bin/x64/nvngx_dlss.dll'] = $dlssDst
                    }
                    Extract-FromZip -ZipPath $zip -Map $map
                }
                'fsr' {
                    $files = @(
                        @{ Name = 'amd_fidelityfx_loader_dx12.dll';          Url = $Sources['FsrLoaderUrl'];   Share = 0.05 },
                        @{ Name = 'amd_fidelityfx_upscaler_dx12.dll';        Url = $Sources['FsrUpscalerUrl']; Share = 0.60 },
                        @{ Name = 'amd_fidelityfx_framegeneration_dx12.dll'; Url = $Sources['FsrFgUrl'];       Share = 0.35 }
                    )
                    $fsrDir = Join-Path $BinDir 'fsr'
                    if (-not (Test-Path -LiteralPath $fsrDir)) { New-Item -ItemType Directory -Force -Path $fsrDir | Out-Null }
                    $subBase = $base
                    foreach ($f in $files) {
                        $dst = Join-Path $fsrDir $f.Name
                        $subSpan = $span * $f.Share
                        if (-not (Test-Path -LiteralPath $dst -PathType Leaf)) {
                            $tmp = Join-Path $tempDir $f.Name
                            Download-Stream -Label ("AMD FSR (" + $f.Name + ")") -Url $f.Url -DestPath $tmp -StepBase $subBase -StepSpan $subSpan
                            if (-not (Test-Pe -Path $tmp)) { throw "$($f.Name) 校验失败" }
                            Move-Item -LiteralPath $tmp -Destination $dst -Force
                        }
                        $subBase += $subSpan
                    }
                }
                'sdl3' {
                    $zip = Join-Path $tempDir 'sdl3.zip'
                    Download-Stream -Label 'SDL3 手柄运行库 (3.4.22)' -Url $Sources['Sdl3Url'] -DestPath $zip -StepBase $base -StepSpan ($span * 0.85)
                    $Shared['Status'] = '正在解压 SDL3.dll...'
                    Extract-FromZip -ZipPath $zip -Map @{
                        'SDL3.dll' = (Join-Path $BinDir 'SDL3.dll')
                    }
                }
            }

            $idx++
            $Shared['Percent'] = [int][Math]::Min(100, $idx * $span)
        }

        $Shared['Percent'] = 100
        $Shared['Status']  = '第三方运行库补全完成！'
        $Shared['Success'] = $true
    } catch [System.OperationCanceledException] {
        $Shared['Error']  = '已取消下载。'
        $Shared['Status'] = '已取消下载。'
    } catch {
        $Shared['Error']  = $_.Exception.Message
        $Shared['Status'] = "下载失败：$($_.Exception.Message)"
    } finally {
        $Shared['Done'] = $true
        if (Test-Path -LiteralPath $tempDir) {
            Remove-Item -LiteralPath $tempDir -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

# ---------------------------------------------------------------------------
# WPF XAML Layout (Dark Modern Slate Theme, .NET 4.x / PS 5.1 Compatible)
# ---------------------------------------------------------------------------
$xamlText = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="NaiLarp 启动器"
        Width="790" Height="790"
        MinWidth="740" MinHeight="640"
        WindowStartupLocation="CenterScreen"
        Background="#0F141C"
        Foreground="#E5E7EB"
        FontFamily="Microsoft YaHei UI, Segoe UI"
        FontSize="13">
    <Window.Resources>
        <SolidColorBrush x:Key="BgWindow"      Color="#0F141C"/>
        <SolidColorBrush x:Key="BgCard"        Color="#161E2B"/>
        <SolidColorBrush x:Key="BgInput"       Color="#0D121A"/>
        <SolidColorBrush x:Key="BgHover"       Color="#233044"/>
        <SolidColorBrush x:Key="BorderSubtle"  Color="#263347"/>
        <SolidColorBrush x:Key="BorderFocus"   Color="#3B82F6"/>
        <SolidColorBrush x:Key="TextPrimary"   Color="#F1F5F9"/>
        <SolidColorBrush x:Key="TextMuted"     Color="#94A3B8"/>
        <SolidColorBrush x:Key="AccentBlue"    Color="#2563EB"/>
        <SolidColorBrush x:Key="AccentBlueHv"  Color="#1D4ED8"/>
        <SolidColorBrush x:Key="AccentGreen"   Color="#10B981"/>
        <SolidColorBrush x:Key="AccentGreenHv" Color="#059669"/>

        <Style x:Key="CardBorder" TargetType="Border">
            <Setter Property="Background" Value="{StaticResource BgCard}"/>
            <Setter Property="BorderBrush" Value="{StaticResource BorderSubtle}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="CornerRadius" Value="8"/>
            <Setter Property="Padding" Value="14,10"/>
            <Setter Property="Margin" Value="0,0,0,8"/>
        </Style>

        <Style x:Key="SectionTitle" TargetType="TextBlock">
            <Setter Property="FontSize" Value="13.5"/>
            <Setter Property="FontWeight" Value="SemiBold"/>
            <Setter Property="Foreground" Value="#93C5FD"/>
            <Setter Property="Margin" Value="0,0,0,7"/>
        </Style>

        <Style x:Key="FieldLabel" TargetType="TextBlock">
            <Setter Property="Foreground" Value="{StaticResource TextMuted}"/>
            <Setter Property="FontSize" Value="12"/>
            <Setter Property="Margin" Value="0,0,0,4"/>
        </Style>

        <Style x:Key="DllPill" TargetType="Border">
            <Setter Property="Background" Value="#0D121A"/>
            <Setter Property="BorderBrush" Value="#263347"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="CornerRadius" Value="5"/>
            <Setter Property="Padding" Value="7,4"/>
            <Setter Property="Margin" Value="0,0,6,4"/>
        </Style>

        <Style TargetType="TextBox">
            <Setter Property="Background" Value="{StaticResource BgInput}"/>
            <Setter Property="Foreground" Value="{StaticResource TextPrimary}"/>
            <Setter Property="CaretBrush" Value="#60A5FA"/>
            <Setter Property="BorderBrush" Value="{StaticResource BorderSubtle}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Padding" Value="8,6"/>
            <Setter Property="VerticalContentAlignment" Value="Center"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="TextBox">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="5">
                            <ScrollViewer x:Name="PART_ContentHost" Margin="2,0"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsKeyboardFocused" Value="True">
                                <Setter TargetName="Bd" Property="BorderBrush" Value="{StaticResource BorderFocus}"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter Property="Opacity" Value="0.55"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style TargetType="ComboBoxItem">
            <Setter Property="Background" Value="#161E2B"/>
            <Setter Property="Foreground" Value="#F1F5F9"/>
            <Setter Property="Padding" Value="8,6"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="ComboBoxItem">
                        <Border x:Name="Bd" Background="{TemplateBinding Background}" Padding="{TemplateBinding Padding}">
                            <ContentPresenter/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsHighlighted" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#2563EB"/>
                            </Trigger>
                            <Trigger Property="IsSelected" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#1D4ED8"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style TargetType="ComboBox">
            <Setter Property="Background" Value="{StaticResource BgInput}"/>
            <Setter Property="Foreground" Value="{StaticResource TextPrimary}"/>
            <Setter Property="BorderBrush" Value="{StaticResource BorderSubtle}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Height" Value="32"/>
            <Setter Property="SnapsToDevicePixels" Value="True"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="ComboBox">
                        <Grid>
                            <Border x:Name="MainBorder"
                                    Background="{TemplateBinding Background}"
                                    BorderBrush="{TemplateBinding BorderBrush}"
                                    BorderThickness="{TemplateBinding BorderThickness}"
                                    CornerRadius="5">
                                <Grid>
                                    <Grid.ColumnDefinitions>
                                        <ColumnDefinition Width="*"/>
                                        <ColumnDefinition Width="28"/>
                                    </Grid.ColumnDefinitions>
                                    <ToggleButton x:Name="ToggleButton"
                                                  Grid.ColumnSpan="2"
                                                  Focusable="False"
                                                  IsChecked="{Binding IsDropDownOpen, Mode=TwoWay, RelativeSource={RelativeSource TemplatedParent}}"
                                                  Background="Transparent"
                                                  BorderThickness="0"
                                                  ClickMode="Press">
                                        <ToggleButton.Template>
                                            <ControlTemplate TargetType="ToggleButton">
                                                <Border Background="Transparent">
                                                    <Grid>
                                                        <Grid.ColumnDefinitions>
                                                            <ColumnDefinition Width="*"/>
                                                            <ColumnDefinition Width="28"/>
                                                        </Grid.ColumnDefinitions>
                                                        <Path Grid.Column="1"
                                                              HorizontalAlignment="Center"
                                                              VerticalAlignment="Center"
                                                              Data="M 0 0 L 4 4 L 8 0 Z"
                                                              Fill="#94A3B8"/>
                                                    </Grid>
                                                </Border>
                                            </ControlTemplate>
                                        </ToggleButton.Template>
                                    </ToggleButton>
                                    <ContentPresenter x:Name="ContentSite"
                                                      Grid.Column="0"
                                                      IsHitTestVisible="False"
                                                      Content="{TemplateBinding SelectionBoxItem}"
                                                      ContentTemplate="{TemplateBinding SelectionBoxItemTemplate}"
                                                      Margin="8,0,4,0"
                                                      VerticalAlignment="Center"
                                                      HorizontalAlignment="Left"/>
                                    <TextBox x:Name="PART_EditableTextBox"
                                             Grid.Column="0"
                                             Visibility="Hidden"
                                             IsReadOnly="{TemplateBinding IsReadOnly}"
                                             Background="Transparent"
                                             BorderThickness="0"
                                             Foreground="{StaticResource TextPrimary}"
                                             CaretBrush="#60A5FA"
                                             Padding="6,0,2,0"
                                             VerticalContentAlignment="Center"/>
                                </Grid>
                            </Border>
                            <Popup x:Name="Popup"
                                   Placement="Bottom"
                                   IsOpen="{TemplateBinding IsDropDownOpen}"
                                   AllowsTransparency="True"
                                   Focusable="False"
                                   PopupAnimation="Slide">
                                <Border Background="#161E2B"
                                        BorderBrush="#334155"
                                        BorderThickness="1"
                                        CornerRadius="5"
                                        MinWidth="{TemplateBinding ActualWidth}"
                                        MaxHeight="240"
                                        Margin="0,2,0,0">
                                    <ScrollViewer SnapsToDevicePixels="True" VerticalScrollBarVisibility="Auto">
                                        <StackPanel IsItemsHost="True"/>
                                    </ScrollViewer>
                                </Border>
                            </Popup>
                        </Grid>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsEditable" Value="True">
                                <Setter TargetName="PART_EditableTextBox" Property="Visibility" Value="Visible"/>
                                <Setter TargetName="ContentSite" Property="Visibility" Value="Hidden"/>
                            </Trigger>
                            <Trigger Property="IsKeyboardFocusWithin" Value="True">
                                <Setter TargetName="MainBorder" Property="BorderBrush" Value="{StaticResource BorderFocus}"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter Property="Opacity" Value="0.55"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style TargetType="CheckBox">
            <Setter Property="Foreground" Value="{StaticResource TextPrimary}"/>
            <Setter Property="VerticalContentAlignment" Value="Center"/>
            <Setter Property="Margin" Value="0,4,18,4"/>
            <Setter Property="Cursor" Value="Hand"/>
        </Style>

        <Style x:Key="DarkExpander" TargetType="Expander">
            <Setter Property="Foreground" Value="#93C5FD"/>
            <Setter Property="Background" Value="{StaticResource BgCard}"/>
            <Setter Property="BorderBrush" Value="{StaticResource BorderSubtle}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Margin" Value="0,0,0,10"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Expander">
                        <Border Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="8">
                            <StackPanel>
                                <ToggleButton x:Name="HeaderSite"
                                              IsChecked="{Binding IsExpanded, Mode=TwoWay, RelativeSource={RelativeSource TemplatedParent}}"
                                              Background="Transparent"
                                              BorderThickness="0"
                                              Cursor="Hand"
                                              Padding="14,11">
                                    <ToggleButton.Template>
                                        <ControlTemplate TargetType="ToggleButton">
                                            <Border x:Name="HdrBd" Background="{TemplateBinding Background}" CornerRadius="8" Padding="{TemplateBinding Padding}">
                                                <DockPanel LastChildFill="True">
                                                    <Path x:Name="Arrow"
                                                          DockPanel.Dock="Right"
                                                          VerticalAlignment="Center"
                                                          Data="M 0 0 L 5 5 L 10 0 Z"
                                                          Fill="#94A3B8"
                                                          Margin="8,0,0,0"/>
                                                    <ContentPresenter ContentSource="Content" VerticalAlignment="Center"/>
                                                </DockPanel>
                                            </Border>
                                            <ControlTemplate.Triggers>
                                                <Trigger Property="IsMouseOver" Value="True">
                                                    <Setter TargetName="HdrBd" Property="Background" Value="#1D283A"/>
                                                </Trigger>
                                                <Trigger Property="IsChecked" Value="True">
                                                    <Setter TargetName="Arrow" Property="Data" Value="M 0 5 L 5 0 L 10 5 Z"/>
                                                    <Setter TargetName="Arrow" Property="Fill" Value="#60A5FA"/>
                                                </Trigger>
                                            </ControlTemplate.Triggers>
                                        </ControlTemplate>
                                    </ToggleButton.Template>
                                    <ContentPresenter ContentSource="Header"
                                                      TextElement.FontSize="13.5"
                                                      TextElement.FontWeight="SemiBold"
                                                      TextElement.Foreground="#93C5FD"/>
                                </ToggleButton>
                                <Border x:Name="ExpandSite"
                                        Visibility="Collapsed"
                                        BorderBrush="#263347"
                                        BorderThickness="0,1,0,0"
                                        Padding="14,12">
                                    <ContentPresenter/>
                                </Border>
                            </StackPanel>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsExpanded" Value="True">
                                <Setter TargetName="ExpandSite" Property="Visibility" Value="Visible"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style x:Key="SecButton" TargetType="Button">
            <Setter Property="Background" Value="#1F2937"/>
            <Setter Property="Foreground" Value="#E5E7EB"/>
            <Setter Property="BorderBrush" Value="#334155"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="Padding" Value="12,7"/>
            <Setter Property="Cursor" Value="Hand"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="{TemplateBinding BorderThickness}"
                                CornerRadius="6"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#2A374A"/>
                            </Trigger>
                            <Trigger Property="IsPressed" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#1E293B"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter Property="Opacity" Value="0.45"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style x:Key="PrimaryBlueButton" TargetType="Button" BasedOn="{StaticResource SecButton}">
            <Setter Property="Background" Value="{StaticResource AccentBlue}"/>
            <Setter Property="BorderBrush" Value="#60A5FA"/>
            <Setter Property="Foreground" Value="#FFFFFF"/>
            <Setter Property="FontWeight" Value="SemiBold"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="1"
                                CornerRadius="6"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="{StaticResource AccentBlueHv}"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter Property="Opacity" Value="0.5"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>

        <Style x:Key="LaunchButton" TargetType="Button" BasedOn="{StaticResource SecButton}">
            <Setter Property="Background" Value="{StaticResource AccentGreen}"/>
            <Setter Property="BorderBrush" Value="#34D399"/>
            <Setter Property="Foreground" Value="#FFFFFF"/>
            <Setter Property="FontWeight" Value="Bold"/>
            <Setter Property="FontSize" Value="14"/>
            <Setter Property="Padding" Value="24,8"/>
            <Setter Property="Template">
                <Setter.Value>
                    <ControlTemplate TargetType="Button">
                        <Border x:Name="Bd"
                                Background="{TemplateBinding Background}"
                                BorderBrush="{TemplateBinding BorderBrush}"
                                BorderThickness="1"
                                CornerRadius="6"
                                Padding="{TemplateBinding Padding}">
                            <ContentPresenter HorizontalAlignment="Center" VerticalAlignment="Center"/>
                        </Border>
                        <ControlTemplate.Triggers>
                            <Trigger Property="IsMouseOver" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="{StaticResource AccentGreenHv}"/>
                            </Trigger>
                            <Trigger Property="IsPressed" Value="True">
                                <Setter TargetName="Bd" Property="Background" Value="#047857"/>
                            </Trigger>
                            <Trigger Property="IsEnabled" Value="False">
                                <Setter Property="Opacity" Value="0.5"/>
                            </Trigger>
                        </ControlTemplate.Triggers>
                    </ControlTemplate>
                </Setter.Value>
            </Setter>
        </Style>
    </Window.Resources>

    <Grid Margin="16,14,16,14">
        <Grid.RowDefinitions>
            <RowDefinition Height="Auto"/>
            <RowDefinition Height="*"/>
            <RowDefinition Height="Auto"/>
        </Grid.RowDefinitions>

        <!-- Header -->
        <Grid Grid.Row="0" Margin="0,0,0,10">
            <Grid.ColumnDefinitions>
                <ColumnDefinition Width="*"/>
                <ColumnDefinition Width="Auto"/>
            </Grid.ColumnDefinitions>
            <StackPanel Grid.Column="0">
                <TextBlock Text="NaiLarp 启动器" FontSize="20" FontWeight="Bold" Foreground="#F8FAFC"/>
                <TextBlock x:Name="TxtHardware" Text="正在检测硬件信息..." FontSize="12" Foreground="#94A3B8" Margin="0,2,0,0"/>
            </StackPanel>
            <Border Grid.Column="1" VerticalAlignment="Center" HorizontalAlignment="Right"
                    Background="#161E2B" BorderBrush="#263347" BorderThickness="1"
                    CornerRadius="12" Padding="10,4">
                <TextBlock x:Name="TxtModeBadge" Text="就绪" FontSize="11.5" Foreground="#60A5FA"/>
            </Border>
        </Grid>

        <!-- Scrollable Main Body -->
        <ScrollViewer Grid.Row="1" VerticalScrollBarVisibility="Auto" Padding="0,0,4,0">
            <StackPanel>
                <!-- Card 1: Game Directory -->
                <Border Style="{StaticResource CardBorder}">
                    <StackPanel>
                        <TextBlock Text="游戏目录" Style="{StaticResource SectionTitle}"/>
                        <TextBlock Text="选择游戏主程序所在文件夹（包含 game_scarlett_master.exe）" Style="{StaticResource FieldLabel}"/>
                        <Grid>
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="Auto"/>
                            </Grid.ColumnDefinitions>
                            <TextBox x:Name="TxtGameDir" Grid.Column="0" Height="32"/>
                            <Button x:Name="BtnBrowseGame" Grid.Column="1" Content="浏览..." Style="{StaticResource SecButton}" Margin="8,0,0,0" Height="32" Padding="14,0"/>
                        </Grid>
                    </StackPanel>
                </Border>

                <!-- Card 2: Runtime Third-Party DLLs -->
                <Border Style="{StaticResource CardBorder}">
                    <StackPanel>
                        <Grid Margin="0,0,0,7">
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="Auto"/>
                            </Grid.ColumnDefinitions>
                            <TextBlock Grid.Column="0" Text="必备运行库" Style="{StaticResource SectionTitle}" Margin="0"/>
                            <TextBlock x:Name="TxtDllSummary" Grid.Column="1" Text="检测中..." FontSize="12" Foreground="#94A3B8" VerticalAlignment="Center" HorizontalAlignment="Right"/>
                        </Grid>

                        <WrapPanel Margin="0,0,0,6">
                            <Border Style="{StaticResource DllPill}" ToolTip="DirectX 12 Agility SDK 1.620.2">
                                <StackPanel Orientation="Horizontal">
                                    <TextBlock Text="D3D12 核心: " FontSize="12" Foreground="#94A3B8"/>
                                    <TextBlock x:Name="TxtDllAgility" Text="检测中" FontSize="12" FontWeight="SemiBold"/>
                                </StackPanel>
                            </Border>
                            <Border Style="{StaticResource DllPill}" ToolTip="NVIDIA DLSS 超分辨率 (nvngx_dlss.dll)">
                                <StackPanel Orientation="Horizontal">
                                    <TextBlock Text="DLSS: " FontSize="12" Foreground="#94A3B8"/>
                                    <TextBlock x:Name="TxtDllDlss" Text="检测中" FontSize="12" FontWeight="SemiBold"/>
                                </StackPanel>
                            </Border>
                            <Border Style="{StaticResource DllPill}" ToolTip="NVIDIA Streamline / DLSS 帧生成">
                                <StackPanel Orientation="Horizontal">
                                    <TextBlock Text="DLSS 帧生成: " FontSize="12" Foreground="#94A3B8"/>
                                    <TextBlock x:Name="TxtDllStreamline" Text="检测中" FontSize="12" FontWeight="SemiBold"/>
                                </StackPanel>
                            </Border>
                            <Border Style="{StaticResource DllPill}" ToolTip="AMD FSR 3.1 / 4 超分与帧生成">
                                <StackPanel Orientation="Horizontal">
                                    <TextBlock Text="AMD FSR: " FontSize="12" Foreground="#94A3B8"/>
                                    <TextBlock x:Name="TxtDllFsr" Text="检测中" FontSize="12" FontWeight="SemiBold"/>
                                </StackPanel>
                            </Border>
                            <Border Style="{StaticResource DllPill}" ToolTip="可选：用于支持 Switch Pro / 8BitDo 等通用手柄">
                                <StackPanel Orientation="Horizontal">
                                    <TextBlock Text="手柄扩展: " FontSize="12" Foreground="#94A3B8"/>
                                    <TextBlock x:Name="TxtDllSdl3" Text="检测中" FontSize="12" FontWeight="SemiBold"/>
                                </StackPanel>
                            </Border>
                            <Border Style="{StaticResource DllPill}" ToolTip="Microsoft Visual C++ 2015-2022 x64 运行库">
                                <StackPanel Orientation="Horizontal">
                                    <TextBlock Text="VC++ 运行库: " FontSize="12" Foreground="#94A3B8"/>
                                    <TextBlock x:Name="TxtDllVc" Text="检测中" FontSize="12" FontWeight="SemiBold"/>
                                </StackPanel>
                            </Border>
                        </WrapPanel>

                        <Grid Margin="0,2,0,0">
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="Auto"/>
                            </Grid.ColumnDefinitions>
                            <StackPanel Grid.Column="0" Orientation="Horizontal">
                                <Button x:Name="BtnFetchCore"   Content="一键补全缺失组件" Style="{StaticResource PrimaryBlueButton}" Margin="0,0,8,0" Padding="14,6" ToolTip="从微软、NVIDIA 与 AMD 官方源自动下载缺失的 D3D12 / DLSS / FSR 组件"/>
                                <Button x:Name="BtnFetchSdl3"   Content="补全手柄扩展"     Style="{StaticResource SecButton}" Margin="0,0,8,0" Padding="10,6" ToolTip="下载官方 SDL3.dll，支持 Switch Pro / 8BitDo 等第三方手柄"/>
                                <Button x:Name="BtnInstallVc"   Content="安装 VC++"         Style="{StaticResource SecButton}" Margin="0,0,8,0" Padding="10,6" ToolTip="打开微软官方 Visual C++ 2015-2022 x64 运行库下载页面"/>
                                <Button x:Name="BtnRefreshDlls" Content="重新检测"          Style="{StaticResource SecButton}" Padding="10,6"/>
                            </StackPanel>
                            <Button x:Name="BtnCancelFetch" Grid.Column="1" Content="取消下载" Style="{StaticResource SecButton}" Padding="10,6" Visibility="Collapsed"/>
                        </Grid>

                        <StackPanel x:Name="PnlDownloadProgress" Visibility="Collapsed" Margin="0,8,0,0">
                            <ProgressBar x:Name="PrgDownload" Height="8" Minimum="0" Maximum="100" Value="0" Background="#0D121A" Foreground="#3B82F6" BorderThickness="0"/>
                            <TextBlock x:Name="TxtDownloadStatus" Text="" FontSize="11.5" Foreground="#93C5FD" Margin="0,4,0,0" TextTrimming="CharacterEllipsis"/>
                        </StackPanel>
                    </StackPanel>
                </Border>

                <!-- Card 3: Simple Everyday Graphics & Controls -->
                <Border Style="{StaticResource CardBorder}">
                    <StackPanel>
                        <TextBlock Text="基础画面与操控" Style="{StaticResource SectionTitle}"/>
                        <Grid>
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="14"/>
                                <ColumnDefinition Width="*"/>
                            </Grid.ColumnDefinitions>
                            <Grid.RowDefinitions>
                                <RowDefinition Height="Auto"/>
                                <RowDefinition Height="Auto"/>
                                <RowDefinition Height="Auto"/>
                                <RowDefinition Height="Auto"/>
                            </Grid.RowDefinitions>

                            <!-- Row 0 -->
                            <StackPanel Grid.Row="0" Grid.Column="0" Margin="0,0,0,7">
                                <TextBlock Text="显示模式" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_DISPLAY_MODE"/>
                                <ComboBox x:Name="CmbDisplayMode"/>
                            </StackPanel>
                            <StackPanel Grid.Row="0" Grid.Column="2" Margin="0,0,0,7">
                                <TextBlock Text="输出分辨率" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_RESOLUTION"/>
                                <ComboBox x:Name="CmbResolution"/>
                            </StackPanel>

                            <!-- Row 1 -->
                            <StackPanel Grid.Row="1" Grid.Column="0" Margin="0,0,0,7">
                                <TextBlock Text="超分技术" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_UPSCALER（N 卡选 DLSS，A 卡选 FSR，留自动即可）"/>
                                <ComboBox x:Name="CmbUpscaler"/>
                            </StackPanel>
                            <StackPanel Grid.Row="1" Grid.Column="2" Margin="0,0,0,7">
                                <TextBlock Text="渲染画质档位" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_UPSCALER_SCALE（也可在游戏内按 F10 随时切换）"/>
                                <ComboBox x:Name="CmbUpscalerScale"/>
                            </StackPanel>

                            <!-- Row 2 -->
                            <StackPanel Grid.Row="2" Grid.Column="0" Margin="0,0,0,7">
                                <TextBlock Text="帧生成" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_FRAME_GENERATION（也可在游戏内按 F10 切换）"/>
                                <ComboBox x:Name="CmbFrameGen"/>
                            </StackPanel>
                            <StackPanel Grid.Row="2" Grid.Column="2" Margin="0,0,0,7">
                                <TextBlock Text="帧率上限（可手动输入数字）" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_FRAME_RATE，填写 default 表示不覆盖游戏默认"/>
                                <ComboBox x:Name="CmbFrameRate" IsEditable="True"/>
                            </StackPanel>

                            <!-- Row 3 -->
                            <StackPanel Grid.Row="3" Grid.Column="0" Margin="0,0,0,4">
                                <TextBlock Text="操控方式" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_CONTROLS"/>
                                <ComboBox x:Name="CmbControls"/>
                            </StackPanel>
                            <StackPanel Grid.Row="3" Grid.Column="2" Margin="0,0,0,4">
                                <TextBlock Text="帧率与性能浮窗（游戏内按 F9 开关）" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_PERF_OVERLAY"/>
                                <ComboBox x:Name="CmbPerfOverlay"/>
                            </StackPanel>
                        </Grid>

                        <WrapPanel Margin="0,6,0,0">
                            <CheckBox x:Name="ChkSkipIntro" Content="跳过开场动画" ToolTip="传递 -skipToIIS 参数，直达主菜单"/>
                            <CheckBox x:Name="ChkHdr"       Content="开启 HDR 画面" ToolTip="对应 LARP_HDR=1（需要显示器开启 Windows HDR）"/>
                        </WrapPanel>
                    </StackPanel>
                </Border>

                <!-- Card 4: Collapsed Advanced Settings -->
                <Expander x:Name="ExpAdvanced"
                          Style="{StaticResource DarkExpander}"
                          Header="高级设置（仅进阶调优或排查崩溃时展开，一般保持默认即可）"
                          IsExpanded="False">
                    <StackPanel>
                        <Grid>
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="14"/>
                                <ColumnDefinition Width="*"/>
                            </Grid.ColumnDefinitions>
                            <Grid.RowDefinitions>
                                <RowDefinition Height="Auto"/>
                                <RowDefinition Height="Auto"/>
                                <RowDefinition Height="Auto"/>
                            </Grid.RowDefinitions>

                            <!-- Row 0 -->
                            <StackPanel Grid.Row="0" Grid.Column="0" Margin="0,0,0,10">
                                <TextBlock Text="主机画质规格" Style="{StaticResource FieldLabel}" ToolTip="对应 --console（Series X 画质更高，显存吃紧时可选 Series S）"/>
                                <ComboBox x:Name="CmbConsole"/>
                            </StackPanel>
                            <StackPanel Grid.Row="0" Grid.Column="2" Margin="0,0,0,10">
                                <TextBlock Text="帧生成后端方案" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_FRAME_GENERATOR（默认自动根据显卡选择）"/>
                                <ComboBox x:Name="CmbFrameGenBackend"/>
                            </StackPanel>

                            <!-- Row 1 -->
                            <StackPanel Grid.Row="1" Grid.Column="0" Margin="0,0,0,10">
                                <TextBlock Text="DLSS 模型预设（仅 N 卡）" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_DLSS_PRESET（默认原生直出用 K，超分用 M）"/>
                                <ComboBox x:Name="CmbDlssPreset"/>
                            </StackPanel>
                            <StackPanel Grid.Row="1" Grid.Column="2" Margin="0,0,0,10">
                                <TextBlock Text="内置菜单语言" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_LANGUAGE（影响 F10 / F9 界面语言）"/>
                                <ComboBox x:Name="CmbLanguage"/>
                            </StackPanel>

                            <!-- Row 2 -->
                            <StackPanel Grid.Row="2" Grid.Column="0" Margin="0,0,0,10">
                                <TextBlock Text="流式显存预算 MB（默认填 default）" Style="{StaticResource FieldLabel}" ToolTip="对应 --stream-budget，一般保持 default 自动分配即可"/>
                                <ComboBox x:Name="CmbStreamBudget" IsEditable="True"/>
                            </StackPanel>
                            <StackPanel Grid.Row="2" Grid.Column="2" Margin="0,0,0,10">
                                <TextBlock Text="着色器等待上限 ms" Style="{StaticResource FieldLabel}" ToolTip="对应 LARP_PIPELINE_WAIT_MS，推荐 8；设为 off 可关闭限制"/>
                                <ComboBox x:Name="CmbPipelineWait" IsEditable="True"/>
                            </StackPanel>
                        </Grid>

                        <WrapPanel Margin="0,2,0,10">
                            <CheckBox x:Name="ChkNoTearing" Content="关闭低延迟防撕裂（禁用 Tearing）" ToolTip="对应 LARP_NO_TEARING=1，仅在画面撕裂或驱动异常时勾选"/>
                            <CheckBox x:Name="ChkGpuDebug"  Content="开启 GPU 崩溃诊断日志（DRED）" ToolTip="对应 LARP_D3D12_DRED=1，仅在排查 0x887A0005 / 0x887A0006 闪退时勾选"/>
                        </WrapPanel>

                        <TextBlock Text="主程序路径（larp.exe，通常已自动识别）" Style="{StaticResource FieldLabel}"/>
                        <Grid Margin="0,0,0,10">
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="Auto"/>
                            </Grid.ColumnDefinitions>
                            <TextBox x:Name="TxtLarpExe" Grid.Column="0" Height="30"/>
                            <Button x:Name="BtnBrowseExe" Grid.Column="1" Content="选择..." Style="{StaticResource SecButton}" Margin="8,0,0,0" Height="30" Padding="14,0"/>
                        </Grid>

                        <TextBlock Text="GitHub 下载加速镜像前缀（直连超时时可选填，留空则直连官方源）" Style="{StaticResource FieldLabel}"/>
                        <TextBox x:Name="TxtGitHubProxy" Height="30" Margin="0,0,0,10"/>

                        <TextBlock Text="自定义附加环境变量（可选，多项用英文分号 ; 分隔）" Style="{StaticResource FieldLabel}" ToolTip="例如：LARP_REFLEX=boost; LARP_PRELOAD_THREADS=12"/>
                        <TextBox x:Name="TxtExtraEnv" Height="30" Margin="0,0,0,10"/>

                        <StackPanel Orientation="Horizontal">
                            <Button x:Name="BtnNvProfile"  Content="配置 NVIDIA 2GB 显存堆" Style="{StaticResource SecButton}" Margin="0,0,8,0" ToolTip="以管理员权限运行 larp.exe nv-profile --mb 2048，减少 NVIDIA 设备丢失崩溃"/>
                            <Button x:Name="BtnClearCache" Content="清理着色器缓存"         Style="{StaticResource SecButton}" ToolTip="删除 cache 下的 shaders 与 pipelines 目录，升级版本或排查画面异常时可用"/>
                        </StackPanel>
                    </StackPanel>
                </Expander>
            </StackPanel>
        </ScrollViewer>

        <!-- Footer Status & Action Bar -->
        <Grid Grid.Row="2" Margin="0,8,0,0">
            <Grid.RowDefinitions>
                <RowDefinition Height="Auto"/>
                <RowDefinition Height="Auto"/>
            </Grid.RowDefinitions>
            <TextBlock x:Name="TxtStatus" Grid.Row="0" Text="提示：首次使用请先补全缺失组件；进入游戏后随时按 F10 打开实时画质菜单。"
                       FontSize="12" Foreground="#94A3B8" Margin="0,0,0,8" TextTrimming="CharacterEllipsis"/>
            <DockPanel Grid.Row="1" LastChildFill="False">
                <StackPanel Orientation="Horizontal" DockPanel.Dock="Left">
                    <Button x:Name="BtnSave"    Content="保存配置" Style="{StaticResource SecButton}" Margin="0,0,8,0"/>
                    <Button x:Name="BtnZipLogs" Content="打包日志" Style="{StaticResource SecButton}" Margin="0,0,8,0" ToolTip="生成故障排查日志压缩包"/>
                    <Button x:Name="BtnOpenDir" Content="打开目录" Style="{StaticResource SecButton}" ToolTip="打开数据与日志所在文件夹"/>
                </StackPanel>
                <Button x:Name="BtnLaunch" DockPanel.Dock="Right" Content="启动游戏" Style="{StaticResource LaunchButton}"/>
            </DockPanel>
        </Grid>
    </Grid>
</Window>
'@

# ---------------------------------------------------------------------------
# Option Binding Definitions (Real CLR type so WPF DisplayMemberPath & ToString never show @{Value=...})
# ---------------------------------------------------------------------------
if (-not ([System.Management.Automation.PSTypeName]'NaiLarpOptionItem').Type) {
    Add-Type -TypeDefinition @'
public sealed class NaiLarpOptionItem {
    public string Value { get; set; }
    public string Label { get; set; }
    public NaiLarpOptionItem(string value, string label) {
        Value = value ?? "";
        Label = label ?? "";
    }
    public override string ToString() {
        return Label;
    }
}
'@
}

function New-OptionItem {
    param([string]$Value, [string]$Label)
    return New-Object NaiLarpOptionItem ($Value, $Label)
}

$optionLists = @{
    Console = @(
        (New-OptionItem 'series-x' 'Xbox Series X（高画质，推荐）'),
        (New-OptionItem 'series-s' 'Xbox Series S（低显存省资源）')
    )
    DisplayMode = @(
        (New-OptionItem 'borderless' '无边框全屏'),
        (New-OptionItem 'windowed'   '窗口模式'),
        (New-OptionItem 'default'    '跟随游戏默认')
    )
    Resolution = @(
        (New-OptionItem 'default'   '跟随游戏默认'),
        (New-OptionItem '3840x2160' '4K (3840 × 2160)'),
        (New-OptionItem '2560x1440' '2K (2560 × 1440)'),
        (New-OptionItem '1920x1080' '1080p (1920 × 1080)'),
        (New-OptionItem '3440x1440' '2K 带鱼屏 (3440 × 1440)'),
        (New-OptionItem '1664x936'  '936p (1664 × 936)'),
        (New-OptionItem '1280x720'  '720p (1280 × 720)')
    )
    Upscaler = @(
        (New-OptionItem 'default' '自动选择（推荐）'),
        (New-OptionItem 'dlss'    'NVIDIA DLSS'),
        (New-OptionItem 'fsr'     'AMD FSR'),
        (New-OptionItem 'dittosr' 'DittoSR'),
        (New-OptionItem 'off'     '关闭（游戏原生抗锯齿）')
    )
    UpscalerScale = @(
        (New-OptionItem 'default'           '跟随游戏内 F10 设置'),
        (New-OptionItem 'native'            '原生直出 / DLAA（100%，最清晰）'),
        (New-OptionItem 'ultra quality'     '极致质量（77%）'),
        (New-OptionItem 'quality'           '质量（67%，均衡推荐）'),
        (New-OptionItem 'balanced'          '平衡（58%）'),
        (New-OptionItem 'performance'       '性能（50%）'),
        (New-OptionItem 'ultra performance' '超性能（33%）')
    )
    FrameGen = @(
        (New-OptionItem 'default' '跟随游戏内 F10 设置'),
        (New-OptionItem 'off'     '关闭'),
        (New-OptionItem '2x'      '开启 2 倍帧生成'),
        (New-OptionItem '3x'      '开启 3 倍多帧生成'),
        (New-OptionItem '4x'      '开启 4 倍多帧生成')
    )
    FrameGenBackend = @(
        (New-OptionItem 'default' '自动选择（推荐）'),
        (New-OptionItem 'dlss'    'NVIDIA DLSS 帧生成'),
        (New-OptionItem 'fsr'     'AMD FSR 帧生成'),
        (New-OptionItem 'mvfg'    '通用内置帧生成 (MVFG)'),
        (New-OptionItem 'ditto'   'DittoSR 帧生成')
    )
    Controls = @(
        (New-OptionItem 'auto' '自动切换（键鼠 / 手柄通用）'),
        (New-OptionItem 'mnk'  '仅键鼠模式'),
        (New-OptionItem 'pad'  '仅手柄模式')
    )
    DlssPreset = @(
        (New-OptionItem 'default' '自动推荐（原生 K / 超分 M）'),
        (New-OptionItem 'K'       'Preset K（Transformer，清晰稳）'),
        (New-OptionItem 'M'       'Preset M（Transformer）'),
        (New-OptionItem 'L'       'Preset L（Transformer）'),
        (New-OptionItem 'J'       'Preset J'),
        (New-OptionItem 'F'       'Preset F')
    )
    Language = @(
        (New-OptionItem 'auto'  '跟随系统'),
        (New-OptionItem 'zh-CN' '简体中文'),
        (New-OptionItem 'zh-TW' '繁體中文'),
        (New-OptionItem 'en'    'English')
    )
    PerfOverlay = @(
        (New-OptionItem 'off'    '关闭'),
        (New-OptionItem 'mini'   '精简帧率显示'),
        (New-OptionItem 'medium' '详细性能监控')
    )
}

function Bind-ComboOptions {
    param([System.Windows.Controls.ComboBox]$Combo, [object[]]$Items)
    $Combo.DisplayMemberPath = 'Label'
    $Combo.SelectedValuePath = 'Value'
    $Combo.ItemsSource = $Items
}

function Select-ComboValue {
    param([System.Windows.Controls.ComboBox]$Combo, [string]$Value)
    $target = if ($null -eq $Value) { '' } else { $Value.Trim() }
    foreach ($item in $Combo.ItemsSource) {
        if ($item.Value.Equals($target, [System.StringComparison]::OrdinalIgnoreCase)) {
            $Combo.SelectedItem = $item
            return
        }
    }
    if ($Combo.Items.Count -gt 0) {
        $Combo.SelectedIndex = 0
    }
}

function Get-ComboValue {
    param([System.Windows.Controls.ComboBox]$Combo, [string]$Fallback = 'default')
    if ($null -ne $Combo.SelectedItem) {
        if ($Combo.SelectedItem -is [NaiLarpOptionItem] -or $Combo.SelectedItem -is [pscustomobject]) {
            return [string]$Combo.SelectedItem.Value
        }
    }
    return $Fallback
}

function Initialize-LauncherWindow {
    $reader = New-Object System.Xml.XmlNodeReader ([xml]$xamlText)
    $win = [Windows.Markup.XamlReader]::Load($reader)

    $ctrlNames = @(
        'TxtHardware', 'TxtModeBadge', 'TxtGameDir', 'BtnBrowseGame', 'TxtLarpExe', 'BtnBrowseExe',
        'TxtDllSummary', 'TxtDllAgility', 'TxtDllDlss', 'TxtDllStreamline', 'TxtDllFsr', 'TxtDllSdl3', 'TxtDllVc',
        'BtnFetchCore', 'BtnFetchSdl3', 'BtnInstallVc', 'BtnRefreshDlls', 'BtnCancelFetch',
        'PnlDownloadProgress', 'PrgDownload', 'TxtDownloadStatus', 'TxtGitHubProxy',
        'ExpAdvanced', 'CmbConsole', 'CmbFrameRate', 'CmbDisplayMode', 'CmbResolution', 'CmbUpscaler', 'CmbUpscalerScale',
        'CmbFrameGen', 'CmbFrameGenBackend', 'CmbControls', 'CmbDlssPreset', 'CmbStreamBudget', 'CmbPipelineWait',
        'CmbLanguage', 'CmbPerfOverlay', 'ChkSkipIntro', 'ChkHdr', 'ChkNoTearing', 'ChkGpuDebug', 'TxtExtraEnv',
        'TxtStatus', 'BtnSave', 'BtnNvProfile', 'BtnClearCache', 'BtnZipLogs', 'BtnOpenDir', 'BtnLaunch'
    )
    $ui = @{}
    foreach ($name in $ctrlNames) {
        $c = $win.FindName($name)
        if ($null -eq $c) {
            throw "XAML control missing: $name"
        }
        $ui[$name] = $c
    }

    Bind-ComboOptions $ui['CmbConsole']         $optionLists.Console
    Bind-ComboOptions $ui['CmbDisplayMode']     $optionLists.DisplayMode
    Bind-ComboOptions $ui['CmbResolution']      $optionLists.Resolution
    Bind-ComboOptions $ui['CmbUpscaler']        $optionLists.Upscaler
    Bind-ComboOptions $ui['CmbUpscalerScale']   $optionLists.UpscalerScale
    Bind-ComboOptions $ui['CmbFrameGen']        $optionLists.FrameGen
    Bind-ComboOptions $ui['CmbFrameGenBackend'] $optionLists.FrameGenBackend
    Bind-ComboOptions $ui['CmbControls']        $optionLists.Controls
    Bind-ComboOptions $ui['CmbDlssPreset']      $optionLists.DlssPreset
    Bind-ComboOptions $ui['CmbLanguage']        $optionLists.Language
    Bind-ComboOptions $ui['CmbPerfOverlay']     $optionLists.PerfOverlay

    foreach ($v in @('60', '30', '40', '80', '90', '120', '144', 'default')) {
        [void]$ui['CmbFrameRate'].Items.Add($v)
    }
    foreach ($v in @('default', '2000', '2500', '3000', '4000', '6000')) {
        [void]$ui['CmbStreamBudget'].Items.Add($v)
    }
    foreach ($v in @('8', 'default', 'off', '4', '12', '16')) {
        [void]$ui['CmbPipelineWait'].Items.Add($v)
    }

    return [pscustomobject]@{
        Window = $win
        UI     = $ui
    }
}

function Apply-ConfigToUI {
    param([hashtable]$UI, [System.Collections.IDictionary]$Cfg)
    $UI['TxtGameDir'].Text       = [string]$Cfg['game_dir']
    $UI['TxtLarpExe'].Text       = [string]$Cfg['larp_exe']
    $UI['TxtGitHubProxy'].Text   = [string]$Cfg['github_proxy']
    Select-ComboValue $UI['CmbConsole']         ([string]$Cfg['console'])
    $UI['CmbFrameRate'].Text     = [string]$Cfg['frame_rate']
    Select-ComboValue $UI['CmbDisplayMode']     ([string]$Cfg['display_mode'])
    Select-ComboValue $UI['CmbResolution']      ([string]$Cfg['resolution'])
    Select-ComboValue $UI['CmbUpscaler']        ([string]$Cfg['upscaler'])
    Select-ComboValue $UI['CmbUpscalerScale']   ([string]$Cfg['upscaler_scale'])
    Select-ComboValue $UI['CmbFrameGen']        ([string]$Cfg['frame_generation'])
    Select-ComboValue $UI['CmbFrameGenBackend'] ([string]$Cfg['frame_generator'])
    Select-ComboValue $UI['CmbControls']        ([string]$Cfg['controls'])
    Select-ComboValue $UI['CmbDlssPreset']      ([string]$Cfg['dlss_preset'])
    $UI['CmbStreamBudget'].Text  = [string]$Cfg['stream_budget']
    $UI['CmbPipelineWait'].Text  = [string]$Cfg['pipeline_wait_ms']
    Select-ComboValue $UI['CmbLanguage']        ([string]$Cfg['language'])
    Select-ComboValue $UI['CmbPerfOverlay']     ([string]$Cfg['perf_overlay'])
    $UI['ChkSkipIntro'].IsChecked = [bool]$Cfg['skip_intro']
    $UI['ChkHdr'].IsChecked       = [bool]$Cfg['hdr']
    $UI['ChkNoTearing'].IsChecked = [bool]$Cfg['no_tearing']
    $UI['ChkGpuDebug'].IsChecked  = [bool]$Cfg['gpu_debug']
    $UI['TxtExtraEnv'].Text       = [string]$Cfg['extra_env']
}

function Read-ConfigFromUI {
    param([hashtable]$UI)
    return [ordered]@{
        game_dir         = $UI['TxtGameDir'].Text.Trim()
        larp_exe         = $UI['TxtLarpExe'].Text.Trim()
        github_proxy     = $UI['TxtGitHubProxy'].Text.Trim()
        console          = (Get-ComboValue $UI['CmbConsole'] 'series-x')
        frame_rate       = $UI['CmbFrameRate'].Text.Trim()
        display_mode     = (Get-ComboValue $UI['CmbDisplayMode'] 'borderless')
        resolution       = (Get-ComboValue $UI['CmbResolution'] 'default')
        upscaler         = (Get-ComboValue $UI['CmbUpscaler'] 'default')
        upscaler_scale   = (Get-ComboValue $UI['CmbUpscalerScale'] 'default')
        dlss_preset      = (Get-ComboValue $UI['CmbDlssPreset'] 'default')
        frame_generation = (Get-ComboValue $UI['CmbFrameGen'] 'default')
        frame_generator  = (Get-ComboValue $UI['CmbFrameGenBackend'] 'default')
        controls         = (Get-ComboValue $UI['CmbControls'] 'auto')
        stream_budget    = $UI['CmbStreamBudget'].Text.Trim()
        pipeline_wait_ms = $UI['CmbPipelineWait'].Text.Trim()
        language         = (Get-ComboValue $UI['CmbLanguage'] 'auto')
        perf_overlay     = (Get-ComboValue $UI['CmbPerfOverlay'] 'off')
        skip_intro       = ($UI['ChkSkipIntro'].IsChecked -eq $true)
        hdr              = ($UI['ChkHdr'].IsChecked -eq $true)
        no_tearing       = ($UI['ChkNoTearing'].IsChecked -eq $true)
        gpu_debug        = ($UI['ChkGpuDebug'].IsChecked -eq $true)
        extra_env        = $UI['TxtExtraEnv'].Text.Trim()
    }
}

function Update-DllStatusUI {
    param([hashtable]$UI, [string]$LarpExePath)
    $st = Get-RuntimeDllStatus -LarpExePath $LarpExePath
    $bc = New-Object System.Windows.Media.BrushConverter
    $cGreen = $bc.ConvertFromString('#34D399')
    $cAmber = $bc.ConvertFromString('#FBBF24')
    $cRed   = $bc.ConvertFromString('#F87171')
    $cMuted = $bc.ConvertFromString('#94A3B8')

    $setPill = {
        param($tb, [bool]$ok, [string]$missText, $missBrush)
        if ($ok) {
            $tb.Text = '已就绪'
            $tb.Foreground = $cGreen
        } else {
            $tb.Text = $missText
            $tb.Foreground = $missBrush
        }
    }

    & $setPill $UI['TxtDllAgility']    $st.Agility    '缺失'   $cAmber
    & $setPill $UI['TxtDllDlss']       $st.Dlss       '缺失'   $cAmber
    & $setPill $UI['TxtDllStreamline'] $st.Streamline '缺失'   $cAmber
    & $setPill $UI['TxtDllFsr']        $st.Fsr        '缺失'   $cAmber
    & $setPill $UI['TxtDllSdl3']       $st.Sdl3       '未安装' $cMuted
    & $setPill $UI['TxtDllVc']         $st.VcRuntime  '缺失'   $cRed

    if ($st.MissingCore.Count -eq 0) {
        $UI['TxtDllSummary'].Text = '核心组件已齐全'
        $UI['TxtDllSummary'].Foreground = $cGreen
        $UI['BtnFetchCore'].Content = '组件已齐全'
    } else {
        $UI['TxtDllSummary'].Text = "缺失 $($st.MissingCore.Count) 项核心组件"
        $UI['TxtDllSummary'].Foreground = $cAmber
        $UI['BtnFetchCore'].Content = "一键补全缺失组件 ($($st.MissingCore.Count))"
    }
    $UI['BtnFetchSdl3'].Content = if ($st.Sdl3) { '手柄扩展已就绪' } else { '补全手柄扩展 (可选)' }
    return $st
}

# ---------------------------------------------------------------------------
# Automated Self-Test Mode (Non-Interactive Verification)
# ---------------------------------------------------------------------------
function Invoke-SelfTest {
    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("nailarp-launcher-test-" + [guid]::NewGuid().ToString('N'))
    try {
        $fakeGame = Join-Path $tempRoot 'fake_game'
        $fakeBin  = Join-Path $tempRoot 'bin'
        $fakeDlss = Join-Path $fakeBin 'dlss'
        $fakeSl   = Join-Path $fakeBin 'streamline'
        New-Item -ItemType Directory -Force -Path $fakeGame, $fakeBin, $fakeDlss, $fakeSl | Out-Null
        Set-Content -LiteralPath (Join-Path $fakeGame 'game_scarlett_master.exe') -Value '' -Encoding ASCII
        Set-Content -LiteralPath (Join-Path $fakeBin 'larp.exe') -Value '' -Encoding ASCII
        Set-Content -LiteralPath (Join-Path $fakeSl 'sl.interposer.dll') -Value '' -Encoding ASCII

        # Pre-seed options.ini with a comment and an unknown key to verify preservation
        $seedIni = @(
            '; User custom header comment',
            'frame_rate = 40',
            'wave_lanes = 64',
            '; End comment'
        )
        Set-Content -LiteralPath (Join-Path $tempRoot 'options.ini') -Value $seedIni -Encoding UTF8

        $ctx = Resolve-LauncherContext -ExplicitRoot $tempRoot
        $winObj = Initialize-LauncherWindow
        $ui = $winObj.UI

        # 1. Verify Chinese title loaded cleanly and visual tree renders cleanly
        if ($winObj.Window.Title -ne 'NaiLarp 启动器') {
            throw "Unexpected window title (encoding check failed): $($winObj.Window.Title)"
        }
        $winObj.Window.ShowInTaskbar = $false
        $winObj.Window.Left = -10000
        $winObj.Window.Top  = -10000
        $winObj.Window.Show()
        $winObj.Window.UpdateLayout()
        if ($winObj.Window.ActualWidth -lt 680 -or $winObj.Window.ActualHeight -lt 580) {
            throw "Unexpected window layout size: $($winObj.Window.ActualWidth)x$($winObj.Window.ActualHeight)"
        }

        # 2. Verify DLL status detection & ZIP extractor with synthetic PE ('MZ') file
        $stBefore = Update-DllStatusUI -UI $ui -LarpExePath (Join-Path $fakeBin 'larp.exe')
        if ($stBefore.Agility -or $stBefore.MissingCore.Count -ne 4) {
            throw "Expected 4 missing core DLL groups before extraction, got $($stBefore.MissingCore.Count)"
        }

        $zipSrcDir = Join-Path $tempRoot 'zip_src'
        $zipSubDir = Join-Path $zipSrcDir 'build\native\bin\x64'
        New-Item -ItemType Directory -Force -Path $zipSubDir | Out-Null
        $fakePe = New-Object byte[] 128
        $fakePe[0] = 0x4D; $fakePe[1] = 0x5A # 'MZ'
        [System.IO.File]::WriteAllBytes((Join-Path $zipSubDir 'D3D12Core.dll'), $fakePe)
        $fakeZip = Join-Path $tempRoot 'fake_agility.zip'
        [System.IO.Compression.ZipFile]::CreateFromDirectory($zipSrcDir, $fakeZip)

        $extCount = Extract-ZipEntriesToMap -ZipPath $fakeZip -EntryToTargets @{
            'build/native/bin/x64/D3D12Core.dll' = (Join-Path $fakeBin 'D3D12\D3D12Core.dll')
        }
        if ($extCount -ne 1 -or -not (Test-NonEmptyPeFile -Path (Join-Path $fakeBin 'D3D12\D3D12Core.dll'))) {
            throw "Synthetic ZIP PE extraction failed (count=$extCount)"
        }
        $stAfter = Update-DllStatusUI -UI $ui -LarpExePath (Join-Path $fakeBin 'larp.exe')
        if (-not $stAfter.Agility -or $stAfter.MissingCore.Count -ne 3) {
            throw "Expected Agility=true and 3 missing core groups after extraction"
        }

        # Verify mirror URL helper only wraps GitHub URLs, leaving NuGet direct
        $mGh = Resolve-MirrorUrl -Url $script:RuntimeSources['DlssSrUrl'] -GitHubProxy 'https://mirror.example.com'
        $mNu = Resolve-MirrorUrl -Url $script:RuntimeSources['AgilityUrl'] -GitHubProxy 'https://mirror.example.com'
        if ($mGh -ne ('https://mirror.example.com/' + $script:RuntimeSources['DlssSrUrl']) -or
            $mNu -ne $script:RuntimeSources['AgilityUrl']) {
            throw "Mirror URL resolution mismatch: gh=$mGh nu=$mNu"
        }

        # 3. Load initial config & apply to UI
        $cfg = Load-LauncherConfig -Ctx $ctx
        if ($cfg['frame_rate'] -ne '40') {
            throw "Expected pre-seeded frame_rate=40, got $($cfg['frame_rate'])"
        }
        Apply-ConfigToUI -UI $ui -Cfg $cfg
        foreach ($cmbName in @('CmbConsole', 'CmbDisplayMode', 'CmbResolution', 'CmbUpscaler', 'CmbUpscalerScale', 'CmbFrameGen', 'CmbFrameGenBackend', 'CmbControls', 'CmbDlssPreset', 'CmbLanguage', 'CmbPerfOverlay')) {
            $selText = [string]$ui[$cmbName].SelectedItem
            if (-not $selText -or $selText -match '@\{') {
                throw "ComboBox $cmbName rendered raw PowerShell object text: '$selText'"
            }
        }
        if ($ui['ExpAdvanced'].IsExpanded) {
            throw "Advanced Expander must start collapsed by default"
        }

        # 4. Mutate UI controls, read back, validate, save, and reload
        $ui['TxtGameDir'].Text = $fakeGame
        $ui['TxtLarpExe'].Text = (Join-Path $fakeBin 'larp.exe')
        $ui['TxtGitHubProxy'].Text = 'https://mirror.example.com/'
        Select-ComboValue $ui['CmbConsole'] 'series-x'
        $ui['CmbFrameRate'].Text = '80'
        Select-ComboValue $ui['CmbResolution'] '2560x1440'
        Select-ComboValue $ui['CmbUpscaler'] 'dlss'
        Select-ComboValue $ui['CmbUpscalerScale'] 'native'
        Select-ComboValue $ui['CmbDlssPreset'] 'M'
        Select-ComboValue $ui['CmbFrameGen'] 'off'
        $ui['CmbStreamBudget'].Text = '3000'
        $ui['CmbPipelineWait'].Text = '8'
        $ui['ChkSkipIntro'].IsChecked = $true
        $ui['ChkGpuDebug'].IsChecked  = $true
        $ui['TxtExtraEnv'].Text = 'LARP_REFLEX=boost; LARP_EXPOSURE=0.1'

        $edited = Read-ConfigFromUI -UI $ui
        $errs = @(Validate-LauncherConfig -Cfg $edited -RequirePaths)
        if ($errs.Count -gt 0) {
            throw ("Validation unexpectedly failed: " + ($errs -join ' | '))
        }

        Save-LauncherConfig -Ctx $ctx -Cfg $edited

        $rawOpt = Get-Content -LiteralPath $ctx.OptionsIni -Raw -Encoding UTF8
        if ($rawOpt -notmatch '; User custom header comment' -or $rawOpt -notmatch 'wave_lanes = 64') {
            throw "options.ini comment or unrelated key was lost!"
        }
        if ($rawOpt -notmatch 'frame_rate = 80' -or $rawOpt -notmatch 'gpu_debug = on') {
            throw "options.ini updates were not written!"
        }

        $reloaded = Load-LauncherConfig -Ctx $ctx
        if ($reloaded['game_dir'] -ne $fakeGame -or
            $reloaded['github_proxy'] -ne 'https://mirror.example.com/' -or
            $reloaded['frame_rate'] -ne '80' -or
            $reloaded['resolution'] -ne '2560x1440' -or
            $reloaded['upscaler_scale'] -ne 'native' -or
            $reloaded['stream_budget'] -ne '3000' -or
            -not $reloaded['gpu_debug'] -or
            $reloaded['extra_env'] -ne 'LARP_REFLEX=boost; LARP_EXPOSURE=0.1') {
            throw "Config reload round-trip mismatch!"
        }

        # 5. Verify launch plan CLI args & environment map (including LARP_STREAMLINE_DIR)
        $plan = Build-LaunchPlan -Ctx $ctx -Cfg $reloaded
        $argStr = $plan.Arguments -join ' '
        if ($argStr -notmatch '--execute --console series-x --stream-budget 3000 -- -skipToIIS') {
            throw "Unexpected CLI args: $argStr"
        }
        $env = $plan.Environment
        if ($env['LARP_FRAME_RATE'] -ne '80' -or
            $env['LARP_RESOLUTION'] -ne '2560x1440' -or
            $env['LARP_UPSCALER'] -ne 'dlss' -or
            $env['LARP_UPSCALER_SCALE'] -ne 'native' -or
            $env['LARP_DLSS_PRESET'] -ne 'M' -or
            $env['LARP_FRAME_GENERATION'] -ne 'off' -or
            $env['LARP_PIPELINE_WAIT_MS'] -ne '8' -or
            $env['LARP_D3D12_DRED'] -ne '1' -or
            $env['LARP_DLSS_PATH'] -ne $fakeDlss -or
            $env['LARP_STREAMLINE_DIR'] -ne $fakeSl -or
            $env['LARP_REFLEX'] -ne 'boost' -or
            $env['LARP_EXPOSURE'] -ne '0.1') {
            throw "Launch plan environment mismatch!"
        }

        # 6. Verify validation rejects bad inputs cleanly
        $bad = [ordered]@{}
        foreach ($k in $reloaded.Keys) { $bad[$k] = $reloaded[$k] }
        $bad['frame_rate'] = '9999'
        $bad['github_proxy'] = 'not-a-url'
        $bad['extra_env'] = 'INVALID_TOKEN'
        $badErrs = @(Validate-LauncherConfig -Cfg $bad)
        if ($badErrs.Count -lt 3) {
            throw "Expected validation to reject invalid frame_rate, github_proxy, and extra_env"
        }

        # 7. Verify source-tree context redirects cache/data outside repo
        $repoCtx = Resolve-LauncherContext
        if ($repoCtx.IsSourceTree -and $repoCtx.CacheDir.StartsWith($repoCtx.PackageRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "Source-tree mode must not place cache inside the repo!"
        }

        $winObj.Window.Close()
        Write-Output "SELFTEST_OK controls=$($ui.Count) args='$argStr' env_count=$($env.Count)"
    } finally {
        if (Test-Path -LiteralPath $tempRoot) {
            Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

if ($SelfTest) {
    Invoke-SelfTest
    exit 0
}

# ---------------------------------------------------------------------------
# Interactive GUI Main
# ---------------------------------------------------------------------------
$ctx = Resolve-LauncherContext -ExplicitRoot $RootDir
$winObj = Initialize-LauncherWindow
$window = $winObj.Window
$ui     = $winObj.UI

$gpuText = Get-GpuSummary
$ui['TxtHardware'].Text = $gpuText
$ui['TxtModeBadge'].Text = if ($ctx.IsSourceTree) { '源码模式 (数据位于 AppData\Local\larp)' } else { '便携模式 (本地目录)' }

$initialCfg = Load-LauncherConfig -Ctx $ctx
Apply-ConfigToUI -UI $ui -Cfg $initialCfg
[void](Update-DllStatusUI -UI $ui -LarpExePath $initialCfg['larp_exe'])

$state = @{
    RunningProcess = $null
    LogFile        = $null
    ErrFile        = $null
    Timer          = $null
    DlPs           = $null
    DlAsync        = $null
    DlShared       = $null
    DlTimer        = $null
    LaunchAfterDl  = $false
}

function Set-Status {
    param([string]$Message, [string]$ColorHex = '#94A3B8')
    $ui['TxtStatus'].Text = $Message
    $ui['TxtStatus'].Foreground = (New-Object System.Windows.Media.BrushConverter).ConvertFromString($ColorHex)
}

function Set-DownloadButtonsState {
    param([bool]$Busy)
    $ui['BtnFetchCore'].IsEnabled   = -not $Busy
    $ui['BtnFetchSdl3'].IsEnabled   = -not $Busy
    $ui['BtnRefreshDlls'].IsEnabled = -not $Busy
    $ui['BtnLaunch'].IsEnabled      = (-not $Busy) -and ($null -eq $state.RunningProcess -or $state.RunningProcess.HasExited)
    $ui['BtnCancelFetch'].Visibility = if ($Busy) { 'Visible' } else { 'Collapsed' }
    $ui['PnlDownloadProgress'].Visibility = if ($Busy) { 'Visible' } else { 'Collapsed' }
}

function Start-RuntimeDownload {
    param([string[]]$Targets, [switch]$LaunchOnComplete)

    if ($null -ne $state.DlPs) { return }
    $exePath = $ui['TxtLarpExe'].Text.Trim()
    if (-not $exePath) {
        [System.Windows.MessageBox]::Show('请先指定 larp.exe 路径。', '无法下载', 'OK', 'Warning') | Out-Null
        return
    }
    $binDir = Split-Path -Parent $exePath
    if (-not $binDir) {
        [System.Windows.MessageBox]::Show('无效的 larp.exe 所在目录。', '无法下载', 'OK', 'Warning') | Out-Null
        return
    }
    $proxy = $ui['TxtGitHubProxy'].Text.Trim()
    if ($proxy -and $proxy -notmatch '^https?://') {
        [System.Windows.MessageBox]::Show('GitHub 加速前缀必须以 https:// 或 http:// 开头（或留空直连）。', '配置无效', 'OK', 'Warning') | Out-Null
        return
    }

    if (-not (Test-Path -LiteralPath $binDir)) {
        New-Item -ItemType Directory -Force -Path $binDir | Out-Null
    }

    $shared = [hashtable]::Synchronized(@{
        Status  = '正在准备下载任务...'
        Percent = 0
        Cancel  = $false
        Done    = $false
        Success = $false
        Error   = ''
    })

    $srcCopy = @{}
    foreach ($k in $script:RuntimeSources.Keys) { $srcCopy[$k] = $script:RuntimeSources[$k] }
    $ps = [powershell]::Create()
    [void]$ps.AddScript($script:DownloadWorkerBlock)
    [void]$ps.AddArgument($binDir)
    [void]$ps.AddArgument($srcCopy)
    [void]$ps.AddArgument($proxy)
    [void]$ps.AddArgument($Targets)
    [void]$ps.AddArgument($shared)

    $state.DlShared      = $shared
    $state.DlPs          = $ps
    $state.LaunchAfterDl = [bool]$LaunchOnComplete
    $ui['PrgDownload'].Value = 0
    $ui['TxtDownloadStatus'].Text = '正在初始化官方源下载...'
    Set-DownloadButtonsState -Busy $true
    Set-Status '正在从微软 / NVIDIA / AMD 官方源补全第三方运行库，请稍候...' '#60A5FA'

    $state.DlAsync = $ps.BeginInvoke()
    $state.DlTimer.Start()
}

# Download Progress Polling Timer
$dlTimer = New-Object System.Windows.Threading.DispatcherTimer
$dlTimer.Interval = [TimeSpan]::FromMilliseconds(150)
$dlTimer.Add_Tick({
    $shared = $state.DlShared
    if ($null -eq $shared) {
        $dlTimer.Stop()
        return
    }
    $ui['PrgDownload'].Value = [double]$shared['Percent']
    $ui['TxtDownloadStatus'].Text = [string]$shared['Status']

    if ($shared['Done'] -or ($null -ne $state.DlAsync -and $state.DlAsync.IsCompleted)) {
        $dlTimer.Stop()
        try {
            if ($null -ne $state.DlPs -and $null -ne $state.DlAsync) {
                [void]$state.DlPs.EndInvoke($state.DlAsync)
            }
        } catch { }
        try { if ($null -ne $state.DlPs) { $state.DlPs.Dispose() } } catch { }
        $ok  = [bool]$shared['Success']
        $err = [string]$shared['Error']
        $autoLaunch = [bool]$state.LaunchAfterDl

        $state.DlPs          = $null
        $state.DlAsync       = $null
        $state.DlShared      = $null
        $state.LaunchAfterDl = $false

        Set-DownloadButtonsState -Busy $false
        [void](Update-DllStatusUI -UI $ui -LarpExePath $ui['TxtLarpExe'].Text.Trim())

        if ($ok) {
            Set-Status '第三方运行库已全部补全并校验通过！' '#34D399'
            if ($autoLaunch) {
                $ui['BtnLaunch'].RaiseEvent((New-Object System.Windows.RoutedEventArgs([System.Windows.Controls.Button]::ClickEvent)))
            }
        } else {
            Set-Status "补全未完成：$err" '#F87171'
            if ($err -and $err -ne '已取消下载。') {
                [System.Windows.MessageBox]::Show(
                    "下载或解压过程中发生错误：`n$err`n`n提示：如果国内直连 GitHub 较慢或超时，可展开下方「高级设置」填写「GitHub 下载加速镜像前缀」，或开启系统代理后重试。",
                    '补全运行库失败', 'OK', 'Warning'
                ) | Out-Null
            }
        }
    }
})
$state.DlTimer = $dlTimer

# Cancel Download
$ui['BtnCancelFetch'].Add_Click({
    if ($null -ne $state.DlShared) {
        $state.DlShared['Cancel'] = $true
        $ui['TxtDownloadStatus'].Text = '正在取消下载...'
    }
})

# Fetch Missing Core DLLs
$ui['BtnFetchCore'].Add_Click({
    $st = Update-DllStatusUI -UI $ui -LarpExePath $ui['TxtLarpExe'].Text.Trim()
    $targets = New-Object System.Collections.Generic.List[string]
    if (-not $st.Agility)    { $targets.Add('agility') }
    # Note: Streamline archive also contains nvngx_dlss.dll, so only queue standalone dlss when streamline is already present
    if (-not $st.Streamline) {
        $targets.Add('streamline')
    } elseif (-not $st.Dlss) {
        $targets.Add('dlss')
    }
    if (-not $st.Fsr)        { $targets.Add('fsr') }

    if ($targets.Count -eq 0) {
        Set-Status '所有核心第三方 DLL 已就绪，无需重复下载。' '#34D399'
        return
    }
    Start-RuntimeDownload -Targets $targets.ToArray()
})

# Fetch Optional SDL3
$ui['BtnFetchSdl3'].Add_Click({
    $st = Update-DllStatusUI -UI $ui -LarpExePath $ui['TxtLarpExe'].Text.Trim()
    if ($st.Sdl3) {
        Set-Status 'SDL3.dll 已存在于 bin 目录中。' '#34D399'
        return
    }
    Start-RuntimeDownload -Targets @('sdl3')
})

# Open Official Microsoft VC++ Redistributable Download
$ui['BtnInstallVc'].Add_Click({
    Start-Process $script:RuntimeSources['VcRedistUrl']
    Set-Status '已打开微软官方 Visual C++ 2015-2022 x64 运行库下载链接。' '#60A5FA'
})

# Refresh DLL Status
$ui['BtnRefreshDlls'].Add_Click({
    $st = Update-DllStatusUI -UI $ui -LarpExePath $ui['TxtLarpExe'].Text.Trim()
    if ($st.MissingCore.Count -eq 0) {
        Set-Status '检测完成：核心运行库 DLL 已全部就绪。' '#34D399'
    } else {
        Set-Status ("检测完成：缺失 " + ($st.MissingCore -join '、')) '#FBBF24'
    }
})

# Browse Game Directory
$ui['BtnBrowseGame'].Add_Click({
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = '选择包含 game_scarlett_master.exe 的游戏目录'
    if ($ui['TxtGameDir'].Text -and (Test-Path -LiteralPath $ui['TxtGameDir'].Text)) {
        $dlg.SelectedPath = $ui['TxtGameDir'].Text
    }
    if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $ui['TxtGameDir'].Text = $dlg.SelectedPath
        if (Test-Path -LiteralPath (Join-Path $dlg.SelectedPath 'game_scarlett_master.exe') -PathType Leaf) {
            Set-Status "已选择游戏目录：$($dlg.SelectedPath)" '#34D399'
        } else {
            Set-Status '提醒：所选目录中未检测到 game_scarlett_master.exe，请确认路径是否正确。' '#FBBF24'
        }
    }
})

# Browse larp.exe
$ui['BtnBrowseExe'].Add_Click({
    $dlg = New-Object System.Windows.Forms.OpenFileDialog
    $dlg.Title = '选择 larp.exe'
    $dlg.Filter = 'larp 可执行文件 (larp.exe)|larp.exe|所有可执行文件 (*.exe)|*.exe'
    if ($ui['TxtLarpExe'].Text) {
        $dir = Split-Path -Parent $ui['TxtLarpExe'].Text
        if ($dir -and (Test-Path -LiteralPath $dir)) { $dlg.InitialDirectory = $dir }
    }
    if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
        $ui['TxtLarpExe'].Text = $dlg.FileName
        [void](Update-DllStatusUI -UI $ui -LarpExePath $dlg.FileName)
        Set-Status "已选择核心程序：$($dlg.FileName)" '#34D399'
    }
})

# Save Configuration
$ui['BtnSave'].Add_Click({
    $cfg = Read-ConfigFromUI -UI $ui
    $errs = @(Validate-LauncherConfig -Cfg $cfg)
    if ($errs.Count -gt 0) {
        [System.Windows.MessageBox]::Show(($errs -join "`n"), '配置校验失败', 'OK', 'Warning') | Out-Null
        return
    }
    try {
        Save-LauncherConfig -Ctx $ctx -Cfg $cfg
        Set-Status "配置已保存至：$($ctx.ConfigDir)" '#34D399'
    } catch {
        [System.Windows.MessageBox]::Show("保存失败：$($_.Exception.Message)", '错误', 'OK', 'Error') | Out-Null
    }
})

# NVIDIA 2GB Shader Heap Setup (Elevated)
$ui['BtnNvProfile'].Add_Click({
    $exe = $ui['TxtLarpExe'].Text.Trim()
    if (-not $exe -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        [System.Windows.MessageBox]::Show("未找到 larp.exe：$exe", '无法执行', 'OK', 'Warning') | Out-Null
        return
    }
    $confirm = [System.Windows.MessageBox]::Show(
        "将以管理员权限运行：`n`"$exe`" nv-profile --mb 2048`n`n用于为 NVIDIA 驱动配置 2GB 着色器堆，减少设备丢失崩溃。是否继续？",
        '配置 NVIDIA 2GB 显存堆', 'YesNo', 'Question'
    )
    if ($confirm -ne 'Yes') { return }
    try {
        $p = Start-Process -FilePath $exe -ArgumentList @('nv-profile', '--mb', '2048') -Verb RunAs -PassThru -Wait
        if ($p.ExitCode -eq 0) {
            Set-Status 'NVIDIA 2GB 着色器堆配置完成。' '#34D399'
        } else {
            Set-Status "nv-profile 退出码：$($p.ExitCode)" '#FBBF24'
        }
    } catch {
        Set-Status "已取消或执行失败：$($_.Exception.Message)" '#FBBF24'
    }
})

# Clear Shader & Pipeline Cache
$ui['BtnClearCache'].Add_Click({
    if ($null -ne $state.RunningProcess -and -not $state.RunningProcess.HasExited) {
        [System.Windows.MessageBox]::Show('请先退出正在运行的游戏，再清理着色器缓存。', '无法清理', 'OK', 'Warning') | Out-Null
        return
    }
    $confirm = [System.Windows.MessageBox]::Show(
        "将删除以下着色器与管线缓存目录：`n• $(Join-Path $ctx.CacheDir 'shaders')`n• $(Join-Path $ctx.CacheDir 'pipelines')`n`n下次启动会重新预热（不会影响存档）。是否继续？",
        '清理着色器缓存', 'YesNo', 'Question'
    )
    if ($confirm -ne 'Yes') { return }
    try {
        foreach ($sub in @('shaders', 'pipelines')) {
            $p = Join-Path $ctx.CacheDir $sub
            if (Test-Path -LiteralPath $p) {
                Remove-Item -LiteralPath $p -Recurse -Force -ErrorAction Stop
            }
        }
        Set-Status '着色器与管线缓存已清理完成，下次启动将自动重建。' '#34D399'
    } catch {
        [System.Windows.MessageBox]::Show("清理失败：$($_.Exception.Message)", '清理缓存失败', 'OK', 'Warning') | Out-Null
    }
})

# Zip Logs
$ui['BtnZipLogs'].Add_Click({
    $exe = $ui['TxtLarpExe'].Text.Trim()
    if (-not $exe -or -not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        [System.Windows.MessageBox]::Show("未找到 larp.exe：$exe", '无法执行', 'OK', 'Warning') | Out-Null
        return
    }
    try {
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $exe
        $psi.Arguments = 'zip-logs'
        $psi.WorkingDirectory = $ctx.ConfigDir
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $p = [System.Diagnostics.Process]::Start($psi)
        $out = $p.StandardOutput.ReadToEnd()
        $err = $p.StandardError.ReadToEnd()
        $p.WaitForExit()
        $msg = ($out + "`n" + $err).Trim()
        if ($p.ExitCode -eq 0) {
            Set-Status '日志打包完成，可点击「打开数据目录」查看。' '#34D399'
            if ($msg) { [System.Windows.MessageBox]::Show($msg, '打包日志完成', 'OK', 'Information') | Out-Null }
        } else {
            [System.Windows.MessageBox]::Show("打包失败（退出码 $($p.ExitCode)）：`n$msg", '打包日志失败', 'OK', 'Warning') | Out-Null
        }
    } catch {
        [System.Windows.MessageBox]::Show("打包日志异常：$($_.Exception.Message)", '错误', 'OK', 'Error') | Out-Null
    }
})

# Open Data / Logs Directory
$ui['BtnOpenDir'].Add_Click({
    if (-not (Test-Path -LiteralPath $ctx.ConfigDir)) {
        New-Item -ItemType Directory -Force -Path $ctx.ConfigDir | Out-Null
    }
    Start-Process explorer.exe -ArgumentList "`"$($ctx.ConfigDir)`""
})

# Monitor Launched Process Without Blocking WPF UI Thread
$timer = New-Object System.Windows.Threading.DispatcherTimer
$timer.Interval = [TimeSpan]::FromMilliseconds(500)
$timer.Add_Tick({
    $proc = $state.RunningProcess
    if ($null -eq $proc) {
        $timer.Stop()
        return
    }
    if ($proc.HasExited) {
        $timer.Stop()
        $code = $proc.ExitCode
        try {
            if ($state.ErrFile -and (Test-Path -LiteralPath $state.ErrFile)) {
                $errContent = Get-Content -LiteralPath $state.ErrFile -Raw -ErrorAction SilentlyContinue
                if ($errContent) {
                    Add-Content -LiteralPath $state.LogFile -Value $errContent -Encoding UTF8 -ErrorAction SilentlyContinue
                }
                Remove-Item -LiteralPath $state.ErrFile -Force -ErrorAction SilentlyContinue
            }
        } catch { }
        $state.RunningProcess = $null
        $ui['BtnLaunch'].IsEnabled = ($null -eq $state.DlPs)
        $ui['BtnLaunch'].Content = '启动游戏'
        if ($code -eq 0) {
            Set-Status "游戏已正常退出（退出码 0）。日志：$($state.LogFile)" '#34D399'
        } else {
            Set-Status "游戏已退出（退出码 $code），请查看日志：$($state.LogFile)" '#F87171'
        }
    }
})
$state.Timer = $timer

# Launch Game
$ui['BtnLaunch'].Add_Click({
    if ($null -ne $state.RunningProcess -and -not $state.RunningProcess.HasExited) {
        return
    }
    if ($null -ne $state.DlPs) {
        return
    }

    $cfg = Read-ConfigFromUI -UI $ui
    $errs = @(Validate-LauncherConfig -Cfg $cfg -RequirePaths)
    if ($errs.Count -gt 0) {
        [System.Windows.MessageBox]::Show(($errs -join "`n"), '无法启动', 'OK', 'Warning') | Out-Null
        return
    }

    # Check if essential performance/upscaler DLLs are missing and offer one-click official completion
    $st = Update-DllStatusUI -UI $ui -LarpExePath $cfg['larp_exe']
    $needed = New-Object System.Collections.Generic.List[string]
    $neededNames = New-Object System.Collections.Generic.List[string]
    if (-not $st.Agility) {
        $needed.Add('agility')
        $neededNames.Add('D3D12 Agility SDK 1.620.2')
    }
    $isNvidia = $gpuText -match '(?i)NVIDIA|GeForce|RTX|GTX'
    $isAmd    = $gpuText -match '(?i)AMD|Radeon'
    if ($isNvidia -and -not $st.Streamline) {
        $needed.Add('streamline')
        $neededNames.Add('NVIDIA DLSS / Streamline')
    } elseif ($isNvidia -and -not $st.Dlss) {
        $needed.Add('dlss')
        $neededNames.Add('NVIDIA DLSS')
    }
    if (($isAmd -or -not $isNvidia) -and -not $st.Fsr) {
        $needed.Add('fsr')
        $neededNames.Add('AMD FSR 3.1/4')
    }
    if ($needed.Count -gt 0) {
        $ans = [System.Windows.MessageBox]::Show(
            ("检测到缺少以下第三方运行库组件：`n• " + ($neededNames -join "`n• ") + "`n`n缺少这些 DLL 会导致无法开启完整 D3D12 优化或 DLSS/FSR 超分。`n是否现在从微软 / NVIDIA / AMD 官方源一键自动补全并在完成后启动？"),
            '缺少第三方运行库', 'YesNoCancel', 'Question'
        )
        if ($ans -eq 'Cancel') { return }
        if ($ans -eq 'Yes') {
            Save-LauncherConfig -Ctx $ctx -Cfg $cfg
            Start-RuntimeDownload -Targets $needed.ToArray() -LaunchOnComplete
            return
        }
    }

    try {
        Save-LauncherConfig -Ctx $ctx -Cfg $cfg
        New-Item -ItemType Directory -Force -Path $ctx.CacheDir, $ctx.DataDir, $ctx.LogsDir | Out-Null
        Write-SystemLog -Ctx $ctx -Cfg $cfg

        $plan = Build-LaunchPlan -Ctx $ctx -Cfg $cfg
        $logFile = Join-Path $ctx.LogsDir 'play.log'
        $errFile = "$logFile.err"

        $savedEnv = @{}
        foreach ($item in (Get-ChildItem env:LARP_* -ErrorAction SilentlyContinue)) {
            $savedEnv[$item.Name] = $item.Value
            Remove-Item "env:$($item.Name)" -ErrorAction SilentlyContinue
        }
        $addedKeys = New-Object System.Collections.Generic.List[string]
        try {
            foreach ($k in $plan.Environment.Keys) {
                if (-not $savedEnv.ContainsKey($k)) { $addedKeys.Add($k) }
                Set-Item -Path "env:$k" -Value ([string]$plan.Environment[$k])
            }

            $proc = Start-Process -FilePath $plan.Executable `
                                  -ArgumentList $plan.Arguments `
                                  -WorkingDirectory $plan.WorkingDir `
                                  -WindowStyle Hidden `
                                  -PassThru `
                                  -RedirectStandardOutput $logFile `
                                  -RedirectStandardError $errFile
            $null = $proc.Handle
            try { $proc.PriorityClass = 'AboveNormal' } catch { }
        } finally {
            foreach ($k in $addedKeys) {
                Remove-Item "env:$k" -ErrorAction SilentlyContinue
            }
            foreach ($k in $savedEnv.Keys) {
                Set-Item -Path "env:$k" -Value $savedEnv[$k]
            }
        }

        $state.RunningProcess = $proc
        $state.LogFile = $logFile
        $state.ErrFile = $errFile
        $ui['BtnLaunch'].IsEnabled = $false
        $ui['BtnLaunch'].Content = '游戏运行中...'
        Set-Status "已启动 larp.exe (PID $($proc.Id))，日志写入：$logFile" '#60A5FA'
        $state.Timer.Start()
    } catch {
        [System.Windows.MessageBox]::Show("启动失败：$($_.Exception.Message)", '启动失败', 'OK', 'Error') | Out-Null
        Set-Status "启动失败：$($_.Exception.Message)" '#F87171'
    }
})

[void]$window.ShowDialog()
