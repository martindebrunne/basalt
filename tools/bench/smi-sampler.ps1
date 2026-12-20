param([Parameter(Mandatory = $true)][string]$Out, [int]$Minutes = 120)

# smi-sampler v2 — nvidia-smi 1 Hz avec colonne timestamp par ligne.
# Source de verite : Mac tools/bench/smi-sampler.ps1 (exporte vers D:\bench\smi-sampler.ps1).
# v1 : champ util.gpu invalide sur ce nvidia-smi (toutes les lignes = message d'erreur) et pas
# de timestamp -> fenêtres de phase impossibles. v2 : utilization.gpu + colonne ts.

"index,memory_used_mib,clocks_sm,power_w,util_gpu,ts" | Set-Content -Path $Out -Encoding ascii
$end = (Get-Date).AddMinutes($Minutes)
while ((Get-Date) -lt $end) {
    $ts = (Get-Date).ToString("HH:mm:ss")
    $rows = nvidia-smi --query-gpu=index,memory.used,clocks.sm,power.draw,utilization.gpu --format=csv,noheader,nounits 2>$null
    $lines = @()
    foreach ($r in @($rows)) {
        if ($r -and $r.Trim()) { $lines += ($r.Trim() + "," + $ts) }
    }
    if ($lines.Count -gt 0) { Add-Content -Path $Out -Value $lines -Encoding ascii }
    Start-Sleep -Seconds 1
}