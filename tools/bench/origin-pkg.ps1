$ErrorActionPreference = 'Stop'
# origin-pkg.ps1 — package le build origin-wt en paquet versionne Windows.
# Source de verite : Mac tools/bench/origin-pkg.ps1 (one-shot, rejouable).
# Pre-requis : origin-wt builde (bin\basalt.exe, basalt-bench.exe, basalt-vision.exe).
$ErrorActionPreference = 'Stop'
$here = 'C:\Users\Asha-\Desktop\basalt'
Set-Location (Join-Path $here 'origin-wt')
python tools\package_release.py --tag v0.7.3 --platform windows-x64 --out D:\bench-tmp\pkg
Expand-Archive -LiteralPath 'D:\bench-tmp\pkg\basalt-v0.7.3-windows-x64.zip' -DestinationPath 'D:\bench-tmp\pkg\x' -Force
$dst = Join-Path $here 'basalt-v0.7.3-windows-x64-origin-v1'
if (Test-Path $dst) { Remove-Item -LiteralPath $dst -Recurse -Force }
Move-Item 'D:\bench-tmp\pkg\x\basalt-v0.7.3-windows-x64' $dst
$v2bin = Join-Path $here 'basalt-v0.7.3-windows-x64-peer3090-v2\bin'
$obin = Join-Path $dst 'bin'
Copy-Item -Path (Join-Path $v2bin 'av*.dll'), (Join-Path $v2bin 'sw*.dll') -Destination $obin -Force
& (Join-Path $obin 'basalt.exe') --help | Select-Object -First 2
'ORIGIN-PKG-DONE'