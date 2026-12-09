# Pipeline statistics (VGPRs, LDS) of base.exe and new.exe for the converted
# kernels: one short Qwen3.5-4B run each with ODANA_VK_PIPELINE_STATS=1.
# usage: powershell -File vgpr_ab.ps1
$dir = "E:\odana_tmp\spec"
$model = "E:\odana_tmp\qwen35-4b.gguf"
$names = "mul_mmq_q4k|mul_mmq_q6k|mul_mmq_q5k|linear_q4k_dp4a|linear_q6k_dp4a|gate_up_q4k_dp4a|qkv_q4k_dp4a|mul_mm_q4k_f16|mul_mm_bf16_f16|attention_fa_f16|attention_dec_f16"
$env:ODANA_VK_PIPELINE_STATS = "1"
foreach ($exe in "base", "new") {
  "== $exe"
  & "$dir\$exe.exe" $model "Hi" 4 --raw --vulkan --fast 2>&1 |
    Select-String -Pattern "($names)" | Select-Object -First 30 | ForEach-Object { $_.Line }
}
