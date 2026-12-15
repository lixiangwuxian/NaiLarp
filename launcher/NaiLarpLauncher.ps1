<#
.SYNOPSIS
    NaiLarp Windows GUI Launcher (WPF / PowerShell 5.1+).
.DESCRIPTION
    Provides a lightweight, dependency-free dark-theme GUI to configure and launch
    larp.exe with verified CLI flags, options.ini keys, and documented LARP_*
    environment variables.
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
        # Strip inline comment only when preceded by whitespace to avoid breaking values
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
        'larp_exe', 'console', 'display_mode', 'resolution', 'upscaler',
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

    # If saved larp_exe no longer exists, fall back to auto-detected exe if present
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

    # Sync compatible keys into options.ini without breaking existing CLI scripts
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

    # Auto-wire DLSS / FSR directories beside larp.exe if present
    $dlssDir = Join-Path $exeDir 'dlss'
    if (Test-Path -LiteralPath $dlssDir -PathType Container) {
        $envMap['LARP_DLSS_PATH'] = $dlssDir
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
    $envMap['LARP_PIPELINE_HOLD_PRIORITY'] = 'below'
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

    # Build larp.exe CLI arguments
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
# WPF XAML Layout (Dark Modern Slate Theme, .NET 4.x / PS 5.1 Compatible)
# ---------------------------------------------------------------------------
$xamlText = @'
<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation"
        xmlns:x="http://schemas.microsoft.com/winfx/2006/xaml"
        Title="NaiLarp 启动器"
        Width="790" Height="730"
        MinWidth="740" MinHeight="660"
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
        <SolidColorBrush x:Key="AccentGreen"   Color="#10B981"/>
        <SolidColorBrush x:Key="AccentGreenHv" Color="#059669"/>

        <Style x:Key="CardBorder" TargetType="Border">
            <Setter Property="Background" Value="{StaticResource BgCard}"/>
            <Setter Property="BorderBrush" Value="{StaticResource BorderSubtle}"/>
            <Setter Property="BorderThickness" Value="1"/>
            <Setter Property="CornerRadius" Value="8"/>
            <Setter Property="Padding" Value="14,12"/>
            <Setter Property="Margin" Value="0,0,0,10"/>
        </Style>

        <Style x:Key="SectionTitle" TargetType="TextBlock">
            <Setter Property="FontSize" Value="13.5"/>
            <Setter Property="FontWeight" Value="SemiBold"/>
            <Setter Property="Foreground" Value="#93C5FD"/>
            <Setter Property="Margin" Value="0,0,0,10"/>
        </Style>

        <Style x:Key="FieldLabel" TargetType="TextBlock">
            <Setter Property="Foreground" Value="{StaticResource TextMuted}"/>
            <Setter Property="FontSize" Value="12"/>
            <Setter Property="Margin" Value="0,0,0,4"/>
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
        <DockPanel Grid.Row="0" Margin="0,0,0,12">
            <StackPanel>
                <TextBlock Text="NaiLarp 启动器" FontSize="20" FontWeight="Bold" Foreground="#F8FAFC"/>
                <TextBlock x:Name="TxtHardware" Text="正在检测硬件信息..." FontSize="12" Foreground="#94A3B8" Margin="0,2,0,0"/>
            </StackPanel>
            <Border DockPanel.Dock="Right" VerticalAlignment="Center"
                    Background="#161E2B" BorderBrush="#263347" BorderThickness="1"
                    CornerRadius="12" Padding="10,4">
                <TextBlock x:Name="TxtModeBadge" Text="就绪" FontSize="11.5" Foreground="#60A5FA"/>
            </Border>
        </DockPanel>

        <!-- Scrollable Main Body -->
        <ScrollViewer Grid.Row="1" VerticalScrollBarVisibility="Auto" Padding="0,0,4,0">
            <StackPanel>
                <!-- Card 1: Paths -->
                <Border Style="{StaticResource CardBorder}">
                    <StackPanel>
                        <TextBlock Text="路径配置" Style="{StaticResource SectionTitle}"/>
                        <TextBlock Text="游戏目录（包含 game_scarlett_master.exe）" Style="{StaticResource FieldLabel}"/>
                        <Grid Margin="0,0,0,8">
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="Auto"/>
                            </Grid.ColumnDefinitions>
                            <TextBox x:Name="TxtGameDir" Grid.Column="0" Height="32"/>
                            <Button x:Name="BtnBrowseGame" Grid.Column="1" Content="浏览..." Style="{StaticResource SecButton}" Margin="8,0,0,0" Height="32" Padding="14,0"/>
                        </Grid>

                        <TextBlock Text="larp.exe 路径" Style="{StaticResource FieldLabel}"/>
                        <Grid>
                            <Grid.ColumnDefinitions>
                                <ColumnDefinition Width="*"/>
                                <ColumnDefinition Width="Auto"/>
                            </Grid.ColumnDefinitions>
                            <TextBox x:Name="TxtLarpExe" Grid.Column="0" Height="32"/>
                            <Button x:Name="BtnBrowseExe" Grid.Column="1" Content="选择..." Style="{StaticResource SecButton}" Margin="8,0,0,0" Height="32" Padding="14,0"/>
                        </Grid>
                    </StackPanel>
                </Border>

                <!-- Card 2: Core Graphics & Console -->
                <Border Style="{StaticResource CardBorder}">
                    <StackPanel>
                        <TextBlock Text="画质与运行配置" Style="{StaticResource SectionTitle}"/>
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
                            <StackPanel Grid.Row="0" Grid.Column="0" Margin="0,0,0,8">
                                <TextBlock Text="主机模式 (--console)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbConsole"/>
                            </StackPanel>
                            <StackPanel Grid.Row="0" Grid.Column="2" Margin="0,0,0,8">
                                <TextBlock Text="帧率上限 (LARP_FRAME_RATE，可手动输入)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbFrameRate" IsEditable="True"/>
                            </StackPanel>

                            <!-- Row 1 -->
                            <StackPanel Grid.Row="1" Grid.Column="0" Margin="0,0,0,8">
                                <TextBlock Text="显示模式 (LARP_DISPLAY_MODE)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbDisplayMode"/>
                            </StackPanel>
                            <StackPanel Grid.Row="1" Grid.Column="2" Margin="0,0,0,8">
                                <TextBlock Text="输出分辨率 (LARP_RESOLUTION)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbResolution"/>
                            </StackPanel>

                            <!-- Row 2 -->
                            <StackPanel Grid.Row="2" Grid.Column="0" Margin="0,0,0,8">
                                <TextBlock Text="超分技术 (LARP_UPSCALER)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbUpscaler"/>
                            </StackPanel>
                            <StackPanel Grid.Row="2" Grid.Column="2" Margin="0,0,0,8">
                                <TextBlock Text="超分渲染档位 (LARP_UPSCALER_SCALE)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbUpscalerScale"/>
                            </StackPanel>

                            <!-- Row 3 -->
                            <StackPanel Grid.Row="3" Grid.Column="0">
                                <TextBlock Text="帧生成倍率 (LARP_FRAME_GENERATION)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbFrameGen"/>
                            </StackPanel>
                            <StackPanel Grid.Row="3" Grid.Column="2">
                                <TextBlock Text="帧生成后端 (LARP_FRAME_GENERATOR)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbFrameGenBackend"/>
                            </StackPanel>
                        </Grid>
                    </StackPanel>
                </Border>

                <!-- Card 3: Controls, Perf & Advanced -->
                <Border Style="{StaticResource CardBorder}">
                    <StackPanel>
                        <TextBlock Text="输入、性能与高级选项" Style="{StaticResource SectionTitle}"/>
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
                            <StackPanel Grid.Row="0" Grid.Column="0" Margin="0,0,0,8">
                                <TextBlock Text="输入设备模式 (LARP_CONTROLS)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbControls"/>
                            </StackPanel>
                            <StackPanel Grid.Row="0" Grid.Column="2" Margin="0,0,0,8">
                                <TextBlock Text="DLSS 渲染预设 (LARP_DLSS_PRESET)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbDlssPreset"/>
                            </StackPanel>

                            <!-- Row 1 -->
                            <StackPanel Grid.Row="1" Grid.Column="0" Margin="0,0,0,8">
                                <TextBlock Text="流式显存预算 MB (--stream-budget，可填 default)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbStreamBudget" IsEditable="True"/>
                            </StackPanel>
                            <StackPanel Grid.Row="1" Grid.Column="2" Margin="0,0,0,8">
                                <TextBlock Text="管线等待上限 ms (LARP_PIPELINE_WAIT_MS)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbPipelineWait" IsEditable="True"/>
                            </StackPanel>

                            <!-- Row 2 -->
                            <StackPanel Grid.Row="2" Grid.Column="0" Margin="0,0,0,8">
                                <TextBlock Text="覆盖层语言 (LARP_LANGUAGE)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbLanguage"/>
                            </StackPanel>
                            <StackPanel Grid.Row="2" Grid.Column="2" Margin="0,0,0,8">
                                <TextBlock Text="启动性能面板 (LARP_PERF_OVERLAY / F9)" Style="{StaticResource FieldLabel}"/>
                                <ComboBox x:Name="CmbPerfOverlay"/>
                            </StackPanel>
                        </Grid>

                        <WrapPanel Margin="0,4,0,8">
                            <CheckBox x:Name="ChkSkipIntro" Content="跳过开场动画 (-skipToIIS)"/>
                            <CheckBox x:Name="ChkHdr"       Content="开启 HDR10 输出"/>
                            <CheckBox x:Name="ChkNoTearing" Content="禁用 Tearing 防撕裂"/>
                            <CheckBox x:Name="ChkGpuDebug"  Content="GPU 崩溃诊断 (DRED)"/>
                        </WrapPanel>

                        <TextBlock Text="附加环境变量（可选，多项用英文分号 ; 分隔，如 LARP_REFLEX=boost; LARP_EXPOSURE=0.1）" Style="{StaticResource FieldLabel}"/>
                        <TextBox x:Name="TxtExtraEnv" Height="30"/>
                    </StackPanel>
                </Border>
            </StackPanel>
        </ScrollViewer>

        <!-- Footer Status & Action Bar -->
        <Grid Grid.Row="2" Margin="0,8,0,0">
            <Grid.RowDefinitions>
                <RowDefinition Height="Auto"/>
                <RowDefinition Height="Auto"/>
            </Grid.RowDefinitions>
            <TextBlock x:Name="TxtStatus" Grid.Row="0" Text="提示：修改后点击「保存配置」或直接「启动游戏」；游戏内按 F10 打开实时设置菜单。"
                       FontSize="12" Foreground="#94A3B8" Margin="0,0,0,8" TextTrimming="CharacterEllipsis"/>
            <DockPanel Grid.Row="1" LastChildFill="False">
                <StackPanel Orientation="Horizontal" DockPanel.Dock="Left">
                    <Button x:Name="BtnSave"      Content="保存配置"     Style="{StaticResource SecButton}" Margin="0,0,8,0"/>
                    <Button x:Name="BtnNvProfile" Content="NV 2GB 显存堆" Style="{StaticResource SecButton}" Margin="0,0,8,0" ToolTip="以管理员权限运行 larp.exe nv-profile --mb 2048，减少 NVIDIA 设备丢失崩溃"/>
                    <Button x:Name="BtnZipLogs"   Content="打包日志"     Style="{StaticResource SecButton}" Margin="0,0,8,0" ToolTip="运行 larp.exe zip-logs 生成日志压缩包"/>
                    <Button x:Name="BtnOpenDir"   Content="打开数据目录" Style="{StaticResource SecButton}"/>
                </StackPanel>
                <Button x:Name="BtnLaunch" DockPanel.Dock="Right" Content="启动游戏" Style="{StaticResource LaunchButton}"/>
            </DockPanel>
        </Grid>
    </Grid>
</Window>
'@

# ---------------------------------------------------------------------------
# Option Binding Definitions
# ---------------------------------------------------------------------------
function New-OptionItem {
    param([string]$Value, [string]$Label)
    return [pscustomobject]@{ Value = $Value; Label = $Label }
}

$optionLists = @{
    Console = @(
        (New-OptionItem 'series-x' 'Xbox Series X（默认，高画质）'),
        (New-OptionItem 'series-s' 'Xbox Series S（低显存推荐）')
    )
    DisplayMode = @(
        (New-OptionItem 'borderless' '无边框全屏 (borderless)'),
        (New-OptionItem 'windowed'   '窗口模式 (windowed)'),
        (New-OptionItem 'default'    '跟随程序默认')
    )
    Resolution = @(
        (New-OptionItem 'default'   '默认（跟随主机配置）'),
        (New-OptionItem '3840x2160' '3840x2160 (4K)'),
        (New-OptionItem '2560x1440' '2560x1440 (2K)'),
        (New-OptionItem '1920x1080' '1920x1080 (1080p)'),
        (New-OptionItem '1664x936'  '1664x936 (936p)'),
        (New-OptionItem '1280x720'  '1280x720 (720p)'),
        (New-OptionItem '3440x1440' '3440x1440 (21:9 带鱼屏)')
    )
    Upscaler = @(
        (New-OptionItem 'default' '自动选择（默认）'),
        (New-OptionItem 'dlss'    'NVIDIA DLSS'),
        (New-OptionItem 'fsr'     'AMD FSR'),
        (New-OptionItem 'dittosr' 'DittoSR'),
        (New-OptionItem 'off'     '关闭（游戏原生 TAA/超分）')
    )
    UpscalerScale = @(
        (New-OptionItem 'default'           '默认（遵循 F10 设置）'),
        (New-OptionItem 'native'            'Native / DLAA（100% 原生直出）'),
        (New-OptionItem 'ultra quality'     'Ultra Quality（77%）'),
        (New-OptionItem 'quality'           'Quality（67%）'),
        (New-OptionItem 'balanced'          'Balanced（58%）'),
        (New-OptionItem 'performance'       'Performance（50%）'),
        (New-OptionItem 'ultra performance' 'Ultra Performance（33%）')
    )
    FrameGen = @(
        (New-OptionItem 'default' '默认（遵循 F10 设置）'),
        (New-OptionItem 'off'     '关闭 (off)'),
        (New-OptionItem '2x'      '2x 帧生成'),
        (New-OptionItem '3x'      '3x 多帧生成'),
        (New-OptionItem '4x'      '4x 多帧生成')
    )
    FrameGenBackend = @(
        (New-OptionItem 'default' '自动（默认）'),
        (New-OptionItem 'dlss'    'DLSS-G'),
        (New-OptionItem 'fsr'     'AMD FSR FG'),
        (New-OptionItem 'mvfg'    '内置 MVFG（全卡通用）'),
        (New-OptionItem 'ditto'   'DittoSR FG')
    )
    Controls = @(
        (New-OptionItem 'auto' '自动切换（默认）'),
        (New-OptionItem 'mnk'  '强制键鼠 (mnk)'),
        (New-OptionItem 'pad'  '强制手柄 (pad)')
    )
    DlssPreset = @(
        (New-OptionItem 'default' '默认 (M)'),
        (New-OptionItem 'M'       'Preset M (Transformer)'),
        (New-OptionItem 'L'       'Preset L (Transformer)'),
        (New-OptionItem 'K'       'Preset K (Transformer)'),
        (New-OptionItem 'J'       'Preset J'),
        (New-OptionItem 'F'       'Preset F')
    )
    Language = @(
        (New-OptionItem 'auto'  '跟随系统 (auto)'),
        (New-OptionItem 'zh-CN' '简体中文 (zh-CN)'),
        (New-OptionItem 'zh-TW' '繁體中文 (zh-TW)'),
        (New-OptionItem 'en'    'English (en)')
    )
    PerfOverlay = @(
        (New-OptionItem 'off'    '关闭（默认）'),
        (New-OptionItem 'mini'   '精简面板 (mini)'),
        (New-OptionItem 'medium' '标准面板 (medium)')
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
    if ($null -ne $Combo.SelectedItem -and ($Combo.SelectedItem -is [pscustomobject])) {
        return [string]$Combo.SelectedItem.Value
    }
    return $Fallback
}

function Initialize-LauncherWindow {
    $reader = New-Object System.Xml.XmlNodeReader ([xml]$xamlText)
    $win = [Windows.Markup.XamlReader]::Load($reader)

    $ctrlNames = @(
        'TxtHardware', 'TxtModeBadge', 'TxtGameDir', 'BtnBrowseGame', 'TxtLarpExe', 'BtnBrowseExe',
        'CmbConsole', 'CmbFrameRate', 'CmbDisplayMode', 'CmbResolution', 'CmbUpscaler', 'CmbUpscalerScale',
        'CmbFrameGen', 'CmbFrameGenBackend', 'CmbControls', 'CmbDlssPreset', 'CmbStreamBudget', 'CmbPipelineWait',
        'CmbLanguage', 'CmbPerfOverlay', 'ChkSkipIntro', 'ChkHdr', 'ChkNoTearing', 'ChkGpuDebug', 'TxtExtraEnv',
        'TxtStatus', 'BtnSave', 'BtnNvProfile', 'BtnZipLogs', 'BtnOpenDir', 'BtnLaunch'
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

# ---------------------------------------------------------------------------
# Automated Self-Test Mode (Non-Interactive Verification)
# ---------------------------------------------------------------------------
function Invoke-SelfTest {
    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("nailarp-launcher-test-" + [guid]::NewGuid().ToString('N'))
    try {
        $fakeGame = Join-Path $tempRoot 'fake_game'
        $fakeBin  = Join-Path $tempRoot 'bin'
        $fakeDlss = Join-Path $fakeBin 'dlss'
        New-Item -ItemType Directory -Force -Path $fakeGame, $fakeBin, $fakeDlss | Out-Null
        Set-Content -LiteralPath (Join-Path $fakeGame 'game_scarlett_master.exe') -Value '' -Encoding ASCII
        Set-Content -LiteralPath (Join-Path $fakeBin 'larp.exe') -Value '' -Encoding ASCII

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

        # 1. Verify Chinese title loaded cleanly (no encoding corruption) and visual tree renders cleanly
        if ($winObj.Window.Title -ne 'NaiLarp 启动器') {
            throw "Unexpected window title (encoding check failed): $($winObj.Window.Title)"
        }
        $winObj.Window.ShowInTaskbar = $false
        $winObj.Window.Left = -10000
        $winObj.Window.Top  = -10000
        $winObj.Window.Show()
        $winObj.Window.UpdateLayout()
        if ($winObj.Window.ActualWidth -lt 700 -or $winObj.Window.ActualHeight -lt 600) {
            throw "Unexpected window layout size: $($winObj.Window.ActualWidth)x$($winObj.Window.ActualHeight)"
        }

        # 2. Load initial config & apply to UI
        $cfg = Load-LauncherConfig -Ctx $ctx
        if ($cfg['frame_rate'] -ne '40') {
            throw "Expected pre-seeded frame_rate=40, got $($cfg['frame_rate'])"
        }
        Apply-ConfigToUI -UI $ui -Cfg $cfg

        # 3. Mutate UI controls, read back, validate, save, and reload
        $ui['TxtGameDir'].Text = $fakeGame
        $ui['TxtLarpExe'].Text = (Join-Path $fakeBin 'larp.exe')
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

        # Verify options.ini preserved comments & unrelated key wave_lanes=64
        $rawOpt = Get-Content -LiteralPath $ctx.OptionsIni -Raw -Encoding UTF8
        if ($rawOpt -notmatch '; User custom header comment' -or $rawOpt -notmatch 'wave_lanes = 64') {
            throw "options.ini comment or unrelated key was lost!"
        }
        if ($rawOpt -notmatch 'frame_rate = 80' -or $rawOpt -notmatch 'gpu_debug = on') {
            throw "options.ini updates were not written!"
        }

        # Reload from disk and assert exact round-trip
        $reloaded = Load-LauncherConfig -Ctx $ctx
        if ($reloaded['game_dir'] -ne $fakeGame -or
            $reloaded['frame_rate'] -ne '80' -or
            $reloaded['resolution'] -ne '2560x1440' -or
            $reloaded['upscaler_scale'] -ne 'native' -or
            $reloaded['stream_budget'] -ne '3000' -or
            -not $reloaded['gpu_debug'] -or
            $reloaded['extra_env'] -ne 'LARP_REFLEX=boost; LARP_EXPOSURE=0.1') {
            throw "Config reload round-trip mismatch!"
        }

        # 4. Verify launch plan CLI args & environment map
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
            $env['LARP_REFLEX'] -ne 'boost' -or
            $env['LARP_EXPOSURE'] -ne '0.1') {
            throw "Launch plan environment mismatch!"
        }

        # 5. Verify validation rejects bad inputs cleanly
        $bad = [ordered]@{}
        foreach ($k in $reloaded.Keys) { $bad[$k] = $reloaded[$k] }
        $bad['frame_rate'] = '9999'
        $bad['extra_env'] = 'INVALID_TOKEN'
        $badErrs = @(Validate-LauncherConfig -Cfg $bad)
        if ($badErrs.Count -lt 2) {
            throw "Expected validation to reject invalid frame_rate and extra_env"
        }

        # 6. Verify source-tree context redirects cache/data outside repo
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

$ui['TxtHardware'].Text = Get-GpuSummary
$ui['TxtModeBadge'].Text = if ($ctx.IsSourceTree) { '源码模式 (数据位于 AppData\Local\larp)' } else { '便携模式 (本地目录)' }

$initialCfg = Load-LauncherConfig -Ctx $ctx
Apply-ConfigToUI -UI $ui -Cfg $initialCfg

$state = @{
    RunningProcess = $null
    LogFile        = $null
    ErrFile        = $null
    Timer          = $null
}

function Set-Status {
    param([string]$Message, [string]$ColorHex = '#94A3B8')
    $ui['TxtStatus'].Text = $Message
    $ui['TxtStatus'].Foreground = (New-Object System.Windows.Media.BrushConverter).ConvertFromString($ColorHex)
}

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
        $ui['BtnLaunch'].IsEnabled = $true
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

    $cfg = Read-ConfigFromUI -UI $ui
    $errs = @(Validate-LauncherConfig -Cfg $cfg -RequirePaths)
    if ($errs.Count -gt 0) {
        [System.Windows.MessageBox]::Show(($errs -join "`n"), '无法启动', 'OK', 'Warning') | Out-Null
        return
    }

    try {
        Save-LauncherConfig -Ctx $ctx -Cfg $cfg
        New-Item -ItemType Directory -Force -Path $ctx.CacheDir, $ctx.DataDir, $ctx.LogsDir | Out-Null
        Write-SystemLog -Ctx $ctx -Cfg $cfg

        $plan = Build-LaunchPlan -Ctx $ctx -Cfg $cfg
        $logFile = Join-Path $ctx.LogsDir 'play.log'
        $errFile = "$logFile.err"

        # Temporarily apply clean LARP_* environment for the child process, then restore launcher env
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
