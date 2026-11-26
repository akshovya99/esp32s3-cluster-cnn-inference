# collect.ps1 - copies YOUR project files from C:\projects\cluster into this repository folder.
# Run it once from inside the repository folder:  powershell -ExecutionPolicy Bypass -File .\collect.ps1
# It never deletes anything and prints what it copied and what it could not find.

$ErrorActionPreference = "Continue"
$repo = $PSScriptRoot
$root = "C:\projects\cluster"
$xd = @("build","managed_components",".git",".vscode",".cache")
$xf = @("sdkconfig","sdkconfig.old","dependencies.lock","*.bak","*.zip")

function CopyTree($src, $dst) {
    if (Test-Path $src) {
        New-Item -ItemType Directory -Force -Path $dst | Out-Null
        robocopy $src $dst /E /XD $xd /XF $xf /NFL /NDL /NJH /NJS /NP | Out-Null
        Write-Host "copied  $src  ->  $dst"
    } else { Write-Host "MISSING $src" -ForegroundColor Yellow }
}

CopyTree "$root\spi_cluster\coordinator" "$repo\firmware\spi\coordinator"
CopyTree "$root\spi_cluster\worker"      "$repo\firmware\spi\worker"
CopyTree "$root\espnow_v2\coordinator"   "$repo\firmware\espnow\coordinator"
CopyTree "$root\espnow_v2\worker"        "$repo\firmware\espnow\worker"

# single files: the newest copy found under C:\projects or Downloads
function FindOne($name, $dstDir) {
    $hit = Get-ChildItem -Path $root, "$HOME\Downloads" -Recurse -Filter $name -ErrorAction SilentlyContinue |
           Where-Object { $_.FullName -notmatch "\\build\\|\\managed_components\\" } |
           Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($hit) { Copy-Item $hit.FullName "$dstDir\$name" -Force; Write-Host "copied  $($hit.FullName)  ->  $dstDir" }
    else { Write-Host "MISSING $name" -ForegroundColor Yellow }
}
FindOne "plant_cnn.py"     "$repo\host"
FindOne "eval_accuracy.py" "$repo\host"
FindOne "model_A.h"        "$repo\models"
FindOne "model_B.h"        "$repo\models"

Write-Host ""
Write-Host "Check the MISSING lines above, then:  git status"
