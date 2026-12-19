# A/B with drift control: runs base, X, base, X, ... (Reps rounds) for each
# experiment X in -Names and prints every run's bench numbers, so a small
# difference can be told from run-to-run noise (docs/NEGATIVE_RESULTS.md).
# usage: powershell -File scratch\bench_interleaved.ps1 -Names a,b -Reps 3
param([string[]]$Names, [int]$Reps = 3)
$dir = "E:\odana_tmp\neg"
$model = "E:\odana_tmp\qwen35-4b.gguf"
function Measure-Exe([string]$n) {
  $rows = & "$dir\$n.exe" $model "x" --vulkan --fast --bench 2>$null | Select-String -Pattern "^\| (pp|tg)"
  $nums = $rows | ForEach-Object { (($_.Line -split "\|")[2].Trim() -split "\s+")[0] }
  "{0,-26} pp512 {1,8} tg128 {2,7} pp512@d1024 {3,8} tg128@d1024 {4,7}" -f $n, $nums[0], $nums[1], $nums[2], $nums[3]
}
# powershell -File passes "a,b" as one string: split it here.
$Names = $Names | ForEach-Object { $_ -split "," } | Where-Object { $_ }
foreach ($x in $Names) {
  for ($r = 1; $r -le $Reps; ++$r) {
    Measure-Exe "base"
    Measure-Exe $x
  }
}
