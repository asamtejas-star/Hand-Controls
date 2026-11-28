# Builds Hand Controls and installs it for the current user:
#   %LOCALAPPDATA%\Programs\Hand Controls\Hand Controls.exe
#   plus Start menu and Desktop shortcuts (and repoints a taskbar pin, if there is one).
# Run it again after changing the code to update the installed app.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$name = "Hand Controls"
$py = ".venv\Scripts\python.exe"
# build outside OneDrive: syncing locks files mid-build
$out = Join-Path $env:LOCALAPPDATA "HandVolume-build"
# PyInstaller's cache doesn't notice a changed icon file: start the exe step fresh each time
Remove-Item (Join-Path $out "build\$name") -Recurse -Force -ErrorAction SilentlyContinue
& $py -m PyInstaller --noconfirm --onedir --windowed --name $name `
    --icon "$PSScriptRoot\assets\icon.ico" `
    --collect-all mediapipe `
    --add-data "$PSScriptRoot\models;models" `
    --add-data "$PSScriptRoot\assets;assets" `
    --hidden-import comtypes.stream --hidden-import pystray._win32 `
    --workpath "$out\build" --distpath "$out\dist" --specpath "$out\build" `
    hand_volume.py
if ($LASTEXITCODE -ne 0) { throw "Build failed" }

$programs = Join-Path $env:LOCALAPPDATA "Programs"
$dest = Join-Path $programs $name
$old = Join-Path $programs "Hand Volume"           # where it was installed before the rename
$running = Get-Process -Name $name, "HandVolume" -ErrorAction SilentlyContinue
$running | Stop-Process -Force
$running | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue
foreach ($dir in @($dest, $old)) {
    for ($i = 0; (Test-Path $dir) -and $i -lt 10; $i++) {  # files can stay locked briefly
        try { Remove-Item $dir -Recurse -Force -ErrorAction Stop } catch { Start-Sleep 1 }
    }
    if (Test-Path $dir) { throw "Couldn't replace $dir. Is the app still open?" }
}
Copy-Item "$out\dist\$name" $dest -Recurse

$exe = Join-Path $dest "$name.exe"
# Shortcuts use a freshly named copy of the icon: Windows caches icons by file path, so a
# new name makes the taskbar / desktop show a changed icon instead of the cached old one.
$icon = Join-Path $dest ("icon-" + (Get-Date -Format "yyyyMMddHHmmss") + ".ico")
Copy-Item "$PSScriptRoot\assets\icon.ico" $icon
$shell = New-Object -ComObject WScript.Shell
$startMenu = [Environment]::GetFolderPath("Programs")
$desktop = [Environment]::GetFolderPath("Desktop")
foreach ($stale in @((Join-Path $startMenu "Hand Volume.lnk"), (Join-Path $desktop "Hand Volume.lnk"))) {
    Remove-Item $stale -ErrorAction SilentlyContinue   # shortcuts from before the rename
}
function Set-Link($path) {
    $lnk = $shell.CreateShortcut($path)
    $lnk.TargetPath = $exe
    $lnk.WorkingDirectory = $dest
    $lnk.IconLocation = "$icon,0"
    $lnk.Description = "Control volume and music with hand gestures"
    $lnk.Save()
}
Set-Link (Join-Path $startMenu "$name.lnk")
Set-Link (Join-Path $desktop "$name.lnk")

# a pinned taskbar icon from an earlier install: point it at the new exe so it keeps working
$pins = Join-Path $env:APPDATA "Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar"
Get-ChildItem $pins -Filter *.lnk -ErrorAction SilentlyContinue | ForEach-Object {
    $t = $shell.CreateShortcut($_.FullName).TargetPath
    if ($t -like "*\Programs\Hand Volume\*" -or $t -like "*\Programs\$name\*") { Set-Link $_.FullName }
}
Write-Host "Installed to $dest"
