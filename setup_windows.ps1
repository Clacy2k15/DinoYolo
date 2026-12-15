[CmdletBinding()]
param([switch]$PrepareOnly,[switch]$Cpu,[switch]$NoBrowser,
      [string]$CacheRoot)
$ErrorActionPreference = 'Stop'
# Windows PowerShell 5.1 may not set PSScriptRoot until after parameter binding.
if ([string]::IsNullOrWhiteSpace($CacheRoot)) {
    $CacheRoot = Join-Path -Path $PSScriptRoot -ChildPath 'DinoYolo-models'
}
Set-Location -LiteralPath $PSScriptRoot
if (-not [Environment]::Is64BitOperatingSystem) {throw 'Windows x64 required'}
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ProgressPreference = 'SilentlyContinue'
$env:PYTHONUTF8='1'
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=''
$env:UV_HTTP_TIMEOUT='300'
$isRedirected=$true
try { $isRedirected=[Console]::IsOutputRedirected } catch {}
if ($isRedirected) { $env:UV_NO_PROGRESS='1' } else { Remove-Item Env:UV_NO_PROGRESS -ErrorAction SilentlyContinue }
$cache=[IO.Path]::GetFullPath($CacheRoot)
$env:UV_CACHE_DIR=Join-Path $cache 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR=Join-Path $cache 'python'
$env:UV_PYTHON_BIN_DIR=Join-Path $cache 'bin'
$env:UV_NO_MODIFY_PATH='1'
$env:TORCH_HOME=Join-Path $cache 'torch'
$env:TORCHINDUCTOR_CACHE_DIR=Join-Path $cache 'inductor'
$env:TRITON_CACHE_DIR=Join-Path $cache 'triton'
$env:HF_HOME=Join-Path $cache 'huggingface'
$env:CUDA_CACHE_PATH=Join-Path $cache 'cuda'
$env:PIP_CACHE_DIR=Join-Path $cache 'pip'
$env:DINOYOLO_MODELS=Join-Path $cache 'models'
$env:YOLO_CONFIG_DIR=Join-Path $cache 'ultralytics'
$env:YOLO_OFFLINE='true'
$env:YOLO_AUTOINSTALL='false'
New-Item -ItemType Directory -Force -Path $cache | Out-Null
function Invoke-DinoCommand([string]$Exe,[string[]]$Params) {
    & $Exe @Params
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE) $Exe" }
}
$lock=[IO.File]::Open((Join-Path $cache 'setup.lock'),'OpenOrCreate','ReadWrite','None')
try {
    $channel='cpu'
    if (-not $Cpu -and (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
        # Drain the process before selecting the first GPU. An early pipeline
        # close can give nvidia-smi exit code -1 in Windows PowerShell 5.1.
        $caps = @(& nvidia-smi.exe --query-gpu=compute_cap --format=csv,noheader 2>$null)
        $gpu = [string]$caps[0]
        if ($LASTEXITCODE -eq 0 -and $gpu -match '^(\d+)\.') {
            if ([int]$Matches[1] -ge 10) { $channel='cu128' }
            elseif ([int]$Matches[1] -ge 8 -or $gpu -match '^7\.5') { $channel='cu126' }
        }
    }
    $req = Join-Path $PSScriptRoot 'requirements-infer.txt'
    # Virtual environments store absolute interpreter paths. Keep moved installs separate.
    $sha=[Security.Cryptography.SHA256]::Create()
    try {
        $id=[Text.Encoding]::UTF8.GetBytes($cache.ToLowerInvariant()+'|'+$env:COMPUTERNAME)
        $suffix=[BitConverter]::ToString($sha.ComputeHash($id)).Replace('-','').Substring(0,8)
    } finally { $sha.Dispose() }
    $envDir=Join-Path $cache ("py312-"+$channel+"-"+(Get-FileHash -LiteralPath $req).Hash.Substring(0,10)+"-"+$suffix)
    $py=Join-Path $envDir 'Scripts\python.exe'
    $stamp=Join-Path $envDir 'ready'
    $uv=Join-Path $cache 'uv-0.10.7\uv.exe'
    $ready=$false
    if ((Test-Path -LiteralPath $py) -and (Test-Path -LiteralPath $stamp) -and (Test-Path -LiteralPath $env:UV_PYTHON_INSTALL_DIR)) {
        $ready=$true
    }
    $assetProc=$null
    $assetLog=Join-Path $cache 'assets.log'
    $assetErr=Join-Path $cache 'assets.err'
    try {
        if (-not $ready) {
            Write-Host "[1/3] Preparing Python 3.12 ($channel) and downloading models in parallel..."
            if (-not (Test-Path -LiteralPath $uv)) {
                $zip=Join-Path $cache 'uv-0.10.7.zip'
                $oldZip=Join-Path $env:LOCALAPPDATA 'DinoYolo\v2\uv-0.10.7.zip'
                if (Test-Path -LiteralPath $oldZip) { Copy-Item -LiteralPath $oldZip -Destination $zip -Force }
                if (-not (Test-Path -LiteralPath $zip) -or (Get-FileHash -LiteralPath $zip).Hash -ne '8881AFB877996A1373A12E816395122A8D39A3AC06CD066272ACDB49510CF0FE') {
                    Invoke-WebRequest -UseBasicParsing -Uri 'https://github.com/astral-sh/uv/releases/download/0.10.7/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip
                }
                if ((Get-FileHash -LiteralPath $zip).Hash -ne '8881AFB877996A1373A12E816395122A8D39A3AC06CD066272ACDB49510CF0FE') { throw 'uv checksum failed' }
                Expand-Archive -LiteralPath $zip -DestinationPath (Split-Path $uv) -Force
            }
            if (-not (Test-Path -LiteralPath $py)) {
                Invoke-DinoCommand $uv @('venv','--python','3.12','--managed-python',$envDir)
            }
            # Download and verify models concurrently with PyTorch installation.
            $assetProc = Start-Process -FilePath $py -ArgumentList @('-I','-B','assets.py') -WorkingDirectory $PSScriptRoot -RedirectStandardOutput $assetLog -RedirectStandardError $assetErr -NoNewWindow -PassThru
            # Reading Handle immediately preserves ExitCode in Windows PowerShell 5.1.
            $null = $assetProc.Handle
            Invoke-DinoCommand $uv @('pip','install','--python',$py,'--index-url',"https://download.pytorch.org/whl/$channel",'torch==2.10.0','torchvision==0.25.0')
            Invoke-DinoCommand $uv @('pip','install','--python',$py,'-r',$req)
            Invoke-DinoCommand $uv @('pip','install','--python',$py,'--no-deps','ultralytics==8.4.210')
            Invoke-DinoCommand $py @('-I','-c','import torch, torchvision, cv2; from ultralytics.nn.tasks import SegmentationModel')
            Set-Content -LiteralPath $stamp -Value $channel
        } else {
            Write-Host "[1/3] Python 3.12 ($channel) ready."
        }
        Write-Host '[2/3] Checking shared models (~658 MB compressed on first launch)...'
        if ($assetProc) {
            if (-not $assetProc.HasExited) {
                Write-Host '  Waiting for background model download to finish...'
                $prevLine=''
                while (-not $assetProc.HasExited) {
                    if (Test-Path -LiteralPath $assetLog) {
                        try {
                            $fs=New-Object IO.FileStream($assetLog,[IO.FileMode]::Open,[IO.FileAccess]::Read,[IO.FileShare]::ReadWrite)
                            try {
                                $sr=New-Object IO.StreamReader($fs,[Text.Encoding]::UTF8)
                                $raw=$sr.ReadToEnd()
                            } finally { $fs.Dispose() }
                            if ($raw) {
                                $last=($raw -split "[\r\n]+" | Where-Object { $_.Trim() }) | Select-Object -Last 1
                                if ($last -and $last -ne $prevLine) {
                                    if (-not $isRedirected) { Write-Host -NoNewline ("`r" + $last.PadRight(72)) }
                                    else { Write-Host $last }
                                    $prevLine=$last
                                }
                            }
                        } catch {}
                    }
                    Start-Sleep -Milliseconds 400
                }
                if ($prevLine -and -not $isRedirected) { Write-Host '' }
            }
            $assetProc.WaitForExit()
            if (Test-Path -LiteralPath $assetLog) {
                $out = Get-Content -LiteralPath $assetLog -Raw -ErrorAction SilentlyContinue
                if ($out) {
                    $finalLine = ($out -split "[\r\n]+" | Where-Object { $_.Trim() }) | Select-Object -Last 1
                    if ($finalLine) { Write-Host $finalLine }
                }
            }
            if ($assetProc.ExitCode -ne 0) {
                if (Test-Path -LiteralPath $assetErr) {
                    $err = Get-Content -LiteralPath $assetErr -Raw -ErrorAction SilentlyContinue
                    if ($err) { Write-Host $err }
                }
                throw "Model download failed ($($assetProc.ExitCode))"
            }
        } else {
            $assetArgs = @('-I','-B','assets.py')
            if ($PrepareOnly) { $assetArgs += '--full-check' }
            Invoke-DinoCommand $py $assetArgs
        }
    } finally {
        if ($assetProc -and -not $assetProc.HasExited) {
            try { $assetProc.Kill() } catch {}
        }
        Remove-Item -LiteralPath $assetLog,$assetErr -Force -ErrorAction SilentlyContinue
    }
} finally { $lock.Dispose() }
if ($PrepareOnly) { return }
Write-Host '[3/3] Opening DinoYolo in your browser (model warms up in the background). Keep this window open.'
$guiArgs=@('-B','gui.py')
if ($NoBrowser) { $guiArgs+='--no-browser' }
Invoke-DinoCommand $py $guiArgs
