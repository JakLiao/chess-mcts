@echo off
:: build.bat - Compile uci_bridge.cs using .NET Framework CSC
:: Run this in a Windows Command Prompt (cmd.exe)
:: Usage: build.bat

echo Building uci_bridge.exe using .NET Framework CSC...

:: Try to find csc.exe in .NET Framework installations
set CSC=
for %%F in (
    "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
    "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
    "C:\Windows\Microsoft.NET\Framework64\v3.5\csc.exe"
) do (
    if exist %%F set CSC=%%F
)

if defined CSC (
    echo Using: %CSC%
    %CSC% /optimize /out:uci_bridge.exe uci_bridge.cs
) else (
    echo ERROR: csc.exe not found.
    echo Please install .NET Framework 4.0+ or use Visual Studio Developer Command Prompt.
    echo You can also try: build.ps1
    exit /b 1
)

if %ERRORLEVEL% EQU 0 (
    echo Build succeeded: uci_bridge.exe
) else (
    echo Build failed.
    exit /b %ERRORLEVEL%
)
