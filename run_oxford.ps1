$exe     = ".\build\bin\Release\kaze_match.exe"
$root    = ".\datasets\oxford"
$out     = ".\results_oxford.csv"
$diffs   = @(1, 3, 4, 6, 7)
$pairs   = 2..6

$rows = @()

foreach ($seqDir in Get-ChildItem $root -Directory) {
    $seq = $seqDir.Name
    $img1 = Get-ChildItem $seqDir.FullName -Filter "img1.*" | Select-Object -First 1
    if (-not $img1) { Write-Warning "$seq sin img1"; continue }
    $ext = $img1.Extension

    foreach ($p in $pairs) {
        $imgA = Join-Path $seqDir.FullName "img1$ext"
        $imgB = Join-Path $seqDir.FullName "img$p$ext"
        $H    = Join-Path $seqDir.FullName "H1to${p}p"

        if (-not (Test-Path $imgB) -or -not (Test-Path $H)) {
            Write-Warning "$seq 1->$p : faltan archivos"; continue
        }

        foreach ($d in $diffs) {
            $txt = & $exe $imgA $imgB $H --diffusivity $d --no_display 2>&1 | Out-String

            $get = {
                param($pattern)
                if ($txt -match $pattern) { [double]$Matches[1] } else { $null }
            }

            $rows += [pscustomobject]@{
                Sequence    = $seq
                Pair        = "1to$p"
                Diffusivity = $d
                Kpts1       = & $get 'Number of Keypoints Image 1:\s*([\d\.]+)'
                Kpts2       = & $get 'Number of Keypoints Image 2:\s*([\d\.]+)'
                Matches     = & $get 'Number of Matches:\s*([\d\.]+)'
                Inliers     = & $get 'Number of Inliers:\s*([\d\.]+)'
                Outliers    = & $get 'Number of Outliers:\s*([\d\.]+)'
                Ratio       = & $get 'Inliers Ratio:\s*([\d\.]+)'
                TimeMs      = & $get 'Extraction Time \(ms\):\s*([\d\.]+)'
            }
            Write-Host "$seq 1->$p diff=$d  inliers=$($rows[-1].Inliers) ratio=$($rows[-1].Ratio)"
        }
    }
}

$rows | Export-Csv $out -NoTypeInformation -Encoding UTF8
Write-Host "Guardado en $out ($($rows.Count) filas)"