# build.ps1 - Compile uci_bridge.cs using .NET SDK or .NET Framework CSC
# Run this in PowerShell (any version)
# Usage: .\build.ps1
#
# NOTE: For Nibbler, consider using the pre-built Python bridge instead:
#   D:\chess_bridge\tcp_bridge.exe  (compiled via PyInstaller)
#   It avoids console buffering issues that can affect the C# version.
#
# To rebuild the Python bridge exe:
#   pip install pyinstaller
#   pyinstaller --onefile --console --name tcp_bridge tcp_bridge.py

param(
    [string]$Output = "uci_bridge.exe"
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$sourceFile = Join-Path $scriptDir "uci_bridge.cs"

if (-not (Test-Path $sourceFile)) {
    Write-Error "Source file not found: $sourceFile"
    exit 1
}

Write-Host "Building uci_bridge.exe..." -ForegroundColor Cyan

# Method 1: Try .NET SDK (dotnet)
$dotnet CSC = $null
$sdkExe = Get-Command dotnet -ErrorAction SilentlyContinue
if ($sdkExe) {
    Write-Host "Using .NET SDK: $($sdkExe.Source)"
    $tempDir = New-TemporaryFile | ForEach-Object { Remove-Item $_; Join-Path (Split-Path $_ -Parent) "uci_build" }
    New-Item -ItemType Directory -Force -Path $tempDir | Out-Null
    try {
        # Create a minimal console project
        $projFile = Join-Path $tempDir "uci_bridge.csproj"
        @"
<Project Sdk="Microsoft.NET.Sdk">
  <PropertyGroup>
    <OutputType>Exe</OutputType>
    <TargetFramework>net8.0</TargetFramework>
    <ImplicitUsings>disable</ImplicitUsings>
    <Nullable>disable</Nullable>
    <AllowUnsafeBlocks>true</AllowUnsafeBlocks>
    <AssemblyName>uci_bridge</AssemblyName>
  </PropertyGroup>
</Project>
"@ | Set-Content -Path $projFile -Encoding UTF8

        # Copy source
        Copy-Item $sourceFile (Join-Path $tempDir "Program.cs") -Force

        & dotnet build $projFile -c Release -o $scriptDir --nologo -v q
        if ($LASTEXITCODE -eq 0) {
            $outExe = Join-Path $scriptDir "$Output.exe"
            $outDll = Join-Path $scriptDir "uci_bridge.dll"
            if ((Test-Path $outDll) -and -not (Test-Path $outExe)) {
                Move-Item $outDll $outExe -Force
            }
            Write-Host "Build succeeded: $outExe" -ForegroundColor Green
            exit 0
        }
    }
    finally {
        Remove-Item $tempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Method 2: Try .NET Framework CSC
Write-Host "Trying .NET Framework CSC..." -ForegroundColor Yellow
$cscPaths = @(
    "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework64\v3.5\csc.exe"
)
$csc = $null
foreach ($path in $cscPaths) {
    if (Test-Path $path) { $csc = $path; break }
}

if ($csc) {
    Write-Host "Using CSC: $csc"
    & $csc /optimize /out:(Join-Path $scriptDir $Output) $sourceFile
    if ($LASTEXITCODE -eq 0) {
        Write-Host "Build succeeded: $(Join-Path $scriptDir $Output)" -ForegroundColor Green
        exit 0
    } else {
        Write-Host "CSC build failed with exit code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Error @"
Neither .NET SDK nor .NET Framework CSC found.
Please install:
  - .NET SDK: https://dotnet.microsoft.com/download
  - Or .NET Framework 4.0+ with Visual Studio
"@
exit 1
