<#
.SYNOPSIS
Build a clean, portable Windows green package (dist\高斯桌宠\高斯桌宠.exe & dist\高斯桌宠-Win64.zip).
#>
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Push-Location $Root

try {
    if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
    if (Test-Path "dist")  { Remove-Item -Recurse -Force "dist" }
    Get-ChildItem -Filter "*.spec" | Remove-Item -Force -ErrorAction SilentlyContinue

    # Exclude unused heavy Qt subsystems so the portable zip stays lean & fast
    $excludes = @(
        "PySide6.QtWebEngine",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtMultimedia",
        "PySide6.QtMultimediaWidgets",
        "PySide6.QtNetwork",
        "PySide6.QtSql",
        "PySide6.QtPdf",
        "PySide6.QtPdfWidgets",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtPrintSupport",
        "PySide6.QtSvg",
        "PySide6.QtSvgWidgets",
        "PySide6.QtTest",
        "PySide6.QtXml",
        "PySide6.QtDesigner",
        "PySide6.QtHelp",
        "PySide6.QtPositioning",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtWebChannel",
        "PySide6.QtWebSockets",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtStateMachine",
        "PySide6.QtScxml",
        "PySide6.QtRemoteObjects",
        "PySide6.QtHttpServer",
        "PySide6.QtSpatialAudio",
        "PySide6.QtTextToSpeech",
        "tkinter",
        "unittest"
    )

    $pyiArgs = @(
        "--noconfirm",
        "--clean",
        "--onedir",
        "--windowed",
        "--name", "高斯桌宠",
        "--icon", "assets\gauss_icon.ico",
        "--paths", "src",
        "--add-data", "assets;assets"
    )
    foreach ($ex in $excludes) {
        $pyiArgs += @("--exclude-module", $ex)
    }
    $pyiArgs += "run_pet.py"

    Write-Host "[build] Running PyInstaller..."
    uv run --with pyinstaller pyinstaller @pyiArgs
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed with exit code $LASTEXITCODE" }

    # Prune extra unused Qt DLLs/plugins that PySide6 hooks sometimes drag in
    $internal = Join-Path $Root "dist\高斯桌宠\_internal\PySide6"
    if (Test-Path $internal) {
        $pruneFiles = @(
            "opengl32sw.dll",
            "Qt6Pdf.dll",
            "Qt6Network.dll",
            "Qt6Qml*.dll",
            "Qt6Quick*.dll",
            "Qt6OpenGL*.dll",
            "Qt6VirtualKeyboard*.dll",
            "Qt6Svg.dll",
            "d3dcompiler_47.dll"
        )
        foreach ($pat in $pruneFiles) {
            Get-ChildItem -Path $internal -Filter $pat -ErrorAction SilentlyContinue | Remove-Item -Force -ErrorAction SilentlyContinue
        }
        $pruneDirs = @("translations", "qml", "plugins\tls", "plugins\networkinformation", "plugins\generic", "plugins\iconengines", "plugins\imageformats\qsvg.dll")
        foreach ($rel in $pruneDirs) {
            $p = Join-Path $internal $rel
            if (Test-Path $p) { Remove-Item -Recurse -Force $p -ErrorAction SilentlyContinue }
        }
    }

    # Include a tiny plain-text quick start note inside the portable folder
    $note = @"
高斯桌宠 (GaussDesktopPet) 绿色免安装版
========================================
1. 请先将整个压缩包完整解压到任意文件夹，再双击「高斯桌宠.exe」运行。
2. 右键小猫或右下角系统托盘小猫图标，可投喂猫粮、切换动作、调整体型或开启「开机自动启动」。
3. 若首次启动遇到 Windows SmartScreen 蓝屏提示，点击「更多信息」->「仍要运行」即可。
"@
    Set-Content -Path "dist\高斯桌宠\使用说明.txt" -Value $note -Encoding UTF8

    $zipPath = Join-Path $Root "dist\高斯桌宠-Win64.zip"
    if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
    Compress-Archive -Path "dist\高斯桌宠" -DestinationPath $zipPath -CompressionLevel Optimal
    $mb = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
    Write-Host "[done] Built $zipPath ($mb MB)"
}
finally {
    Pop-Location
}
