# What would parking a conversation on disk cost? Measures sequential write
# (write-through) and cold read of one parked chat's size on the model drive,
# and prints free memory. Usage: disk_swap_probe.ps1 [-SizeMB 1500]
# The read uses a model file region not read since boot, so it is not cached.
param([int]$SizeMB = 1500,
      [string]$ColdFile = 'E:\local-llm\models\inkling-2-mini-mainline\Inkling-2-Mini-UD-IQ3_XXS.gguf',
      [long]$ColdOffset = 6000000000)
$ErrorActionPreference = 'Stop'
$os = Get-CimInstance Win32_OperatingSystem
"RAM total {0:N1} GB, free {1:N1} GB" -f ($os.TotalVisibleMemorySize / 1MB), ($os.FreePhysicalMemory / 1MB)
Get-Process vmmem*, odana_server -ErrorAction SilentlyContinue | ForEach-Object { "{0}: {1:N1} GB" -f $_.Name, ($_.WorkingSet64 / 1GB) }
Get-PhysicalDisk | ForEach-Object { "{0} {1} {2}" -f $_.FriendlyName, $_.MediaType, $_.BusType }
"E: free {0:N0} GB" -f ((Get-PSDrive E).Free / 1GB)
$buf = New-Object byte[] (8MB)
(New-Object Random 1).NextBytes($buf)
$n = [int]($SizeMB / 8)
$dir = 'E:\odana_tmp'
New-Item -ItemType Directory -Force $dir | Out-Null
$path = "$dir\swap_probe.bin"
$sw = [Diagnostics.Stopwatch]::StartNew()
$f = New-Object IO.FileStream($path, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None, 4096, [IO.FileOptions]::WriteThrough)
for ($i = 0; $i -lt $n; $i++) { $f.Write($buf, 0, $buf.Length) }
$f.Dispose()
$s = $sw.Elapsed.TotalSeconds
"write {0} MB: {1:N2} s = {2:N0} MB/s" -f ($n * 8), $s, ($n * 8 / $s)
Remove-Item $path
$f = New-Object IO.FileStream($ColdFile, [IO.FileMode]::Open, [IO.FileAccess]::Read, [IO.FileShare]::Read, 4096, [IO.FileOptions]::SequentialScan)
$f.Position = $ColdOffset
$sw.Restart()
for ($i = 0; $i -lt $n; $i++) { [void]$f.Read($buf, 0, $buf.Length) }
$s = $sw.Elapsed.TotalSeconds
$f.Dispose()
"cold read {0} MB: {1:N2} s = {2:N0} MB/s" -f ($n * 8), $s, ($n * 8 / $s)
