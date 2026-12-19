# Prints each line of an odana_vk run with seconds since start, to place RGP
# auto-capture delays inside a chosen bench phase (RESEARCH 19).
# usage: bench_timeline.ps1 EXE MODEL [extra args...]
param([string]$Exe, [string]$Model, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
$t0 = Get-Date
& $Exe $Model "x" @Rest 2>&1 | ForEach-Object {
  "{0,7:N1}s  {1}" -f ((Get-Date) - $t0).TotalSeconds, $_
}
