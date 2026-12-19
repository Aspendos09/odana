# Measures E:\odana_tmp\neg\<name>.exe (built by build_negative_patches.sh):
# the "Paris" answer and odana's standard bench (pp512, tg128, @ d1024),
# with the base build first and last to show drift (docs/NEGATIVE_RESULTS.md).
# usage: powershell -File scratch\bench_negative_patches.ps1 [-Names a,b]
param([string[]]$Names)
$dir = "E:\odana_tmp\neg"
$model = "E:\odana_tmp\qwen35-4b.gguf"
$Names = $Names | ForEach-Object { $_ -split "," } | Where-Object { $_ }  # -File passes "a,b" as one string
if (-not $Names) {
  $Names = @("base") + (Get-ChildItem "$dir\*.exe" | Where-Object { $_.BaseName -ne "base" } |
    ForEach-Object { $_.BaseName }) + @("base")
}
foreach ($n in $Names) {
  $exe = "$dir\$n.exe"
  $answer = (& $exe $model "The capital of France is" 8 --vulkan --fast 2>$null | Out-String) -replace "\s+", " "
  $paris = if ($answer -match "Paris") { "Paris" } else { "NO-PARIS" }
  $rows = & $exe $model "x" --vulkan --fast --bench 2>$null | Select-String -Pattern "^\| (pp|tg)"
  $nums = $rows | ForEach-Object { ($_.Line -split "\|")[2].Trim() -replace "\s+", " " }
  "{0,-26} {1,-8} pp512 {2,-18} tg128 {3,-18} pp512@d1024 {4,-18} tg128@d1024 {5}" -f $n, $paris, $nums[0], $nums[1], $nums[2], $nums[3]
}
