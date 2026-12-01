[CmdletBinding()]
param([ValidateSet('auto', 'cuda', 'cpu')][string]$Device = 'auto')

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv-infer/Scripts/python.exe'
$hasUv = [bool](Get-Command uv -ErrorAction SilentlyContinue)

function Invoke-Checked {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$Executable exited with status $LASTEXITCODE."
    }
}

if (-not (Test-Path -LiteralPath $python)) {
    if ($hasUv) {
        Invoke-Checked uv @('venv', '--python', '3.12', '.venv-infer')
    } else {
        Invoke-Checked py @('-3.12', '-m', 'venv', '.venv-infer')
    }
}
Invoke-Checked $python @('-c', 'import sys; assert sys.version_info[:2] == (3, 12), sys.version')
Invoke-Checked $python @('scripts/install_inference_vendor.py')

$useCuda = $Device -eq 'cuda'
if ($Device -eq 'auto' -and (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
    $gpus = & nvidia-smi --query-gpu=name --format=csv,noheader 2>$null
    $useCuda = $LASTEXITCODE -eq 0 -and [bool]$gpus
}
$flavor = if ($useCuda) { 'cu126' } else { 'cpu' }
$index = "https://download.pytorch.org/whl/$flavor"
$torchPackages = @("torch==2.10.0+$flavor", "torchvision==0.25.0+$flavor")
if ($hasUv) {
    Invoke-Checked uv (@('pip', 'install', '--python', $python, '--index-url', $index) + $torchPackages)
    Invoke-Checked uv @('pip', 'install', '--python', $python, '-r', 'requirements-infer.txt')
} else {
    Invoke-Checked $python (@('-m', 'pip', 'install', '--index-url', $index) + $torchPackages)
    Invoke-Checked $python @('-m', 'pip', 'install', '-r', 'requirements-infer.txt')
}
Invoke-Checked $python @('-c', "import torch, torchvision, ultralytics, cv2, numpy, PIL, timm, einops, scipy, streamlit, pandas, altair; print(torch.__version__, 'CUDA available:', torch.cuda.is_available()); assert '$Device' != 'cuda' or torch.cuda.is_available()")
