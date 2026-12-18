param(
    [ValidateSet("all", "lab1", "libtorch")]
    [string]$Component = "all",
    [string]$SdkDir = (Join-Path $PSScriptRoot ".sdk")
)

$ErrorActionPreference = "Stop"
$SdkDir = [System.IO.Path]::GetFullPath($SdkDir)
New-Item -ItemType Directory -Force -Path $SdkDir | Out-Null

function Get-Archive {
    param([string]$Name, [string]$Url)
    $target = Join-Path $SdkDir $Name
    if (-not (Test-Path -LiteralPath $target -PathType Leaf)) {
        $partial = "$target.part"
        & curl.exe --fail --location --retry 2 --output $partial $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed: $Name"
        }
        Move-Item -LiteralPath $partial -Destination $target -Force
    }
    return $target
}

if ($Component -in @("all", "lab1")) {
    $opencvConfig = Join-Path $SdkDir "opencv\build\OpenCVConfig.cmake"
    if (-not (Test-Path -LiteralPath $opencvConfig)) {
        $archive = Get-Archive "opencv-4.12.0-windows.exe" "https://github.com/opencv/opencv/releases/download/4.12.0/opencv-4.12.0-windows.exe"
        $arguments = '-o"{0}" -y' -f $SdkDir
        $process = Start-Process -FilePath $archive -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru
        if ($process.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $opencvConfig)) {
            throw "OpenCV extraction failed"
        }
        Remove-Item -LiteralPath $archive
    }
    Write-Output "OpenCV: $(Split-Path -Parent $opencvConfig)"

    $ortHeader = Join-Path $SdkDir "onnxruntime-win-x64-1.32.0\include\onnxruntime_cxx_api.h"
    if (-not (Test-Path -LiteralPath $ortHeader)) {
        $archive = Get-Archive "onnxruntime-win-x64-1.32.0.zip" "https://github.com/microsoft/onnxruntime/releases/download/v1.32.0/onnxruntime-win-x64-1.32.0.zip"
        Expand-Archive -LiteralPath $archive -DestinationPath $SdkDir -Force
        if (-not (Test-Path -LiteralPath $ortHeader)) {
            throw "ONNX Runtime extraction failed"
        }
        Remove-Item -LiteralPath $archive
    }
    Write-Output "ONNX Runtime: $(Join-Path $SdkDir 'onnxruntime-win-x64-1.32.0')"
}

if ($Component -in @("all", "libtorch")) {
    $torchConfig = Join-Path $SdkDir "libtorch\share\cmake\Torch\TorchConfig.cmake"
    if (-not (Test-Path -LiteralPath $torchConfig)) {
        $archive = Get-Archive "libtorch-win-shared-with-deps-2.12.0+cpu.zip" "https://download.pytorch.org/libtorch/cpu/libtorch-win-shared-with-deps-2.12.0%2Bcpu.zip"
        Expand-Archive -LiteralPath $archive -DestinationPath $SdkDir -Force
        if (-not (Test-Path -LiteralPath $torchConfig)) {
            throw "LibTorch extraction failed"
        }
        Remove-Item -LiteralPath $archive
    }
    Write-Output "LibTorch: $(Join-Path $SdkDir 'libtorch')"
}
