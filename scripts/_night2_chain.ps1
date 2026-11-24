# Night-2 measurement chain, final round: baseline vs the shipped upgraded profile (and zoom, with the fixed median).
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
$env:PYTHONWARNINGS = "ignore"
$log = "data/eval_results/night2_chain.log"
function Step($name, $cmd) {
  $t = Get-Date
  "=== $name START $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
  Invoke-Expression $cmd 2>&1 | Where-Object { $_ -notmatch "FutureWarning|deprecated|frame \d+/" } | Out-File -Append -Encoding utf8 $log
  "=== $name END $(Get-Date -Format HH:mm:ss) ($([int]((Get-Date) - $t).TotalSeconds) s)" | Out-File -Append -Encoding utf8 $log
}
$cfgs = "baseline,upgraded,rescan,rescan+zoom_crops"
Step "final synthetic" "uv run python scripts/eval_switches.py --clip data/synthetic/sideways/sideways.mp4 --enroll data/synthetic/sideways/enroll --name final_synthetic --configs $cfgs"
Step "final C2" "uv run python scripts/eval_switches.py --session data/chokepoint/P1E_S1 --only _C2. --name final_chokepoint_C2 --configs $cfgs"
Step "final C3" "uv run python scripts/eval_switches.py --session data/chokepoint/P1E_S1 --only _C3. --name final_chokepoint_C3 --configs $cfgs"
Step "final far C2" "uv run python scripts/eval_switches.py --session data/chokepoint/P1E_S1_far --only _C2. --name final_chokepoint_far_C2 --configs $cfgs"
Step "final far C3" "uv run python scripts/eval_switches.py --session data/chokepoint/P1E_S1_far --only _C3. --name final_chokepoint_far_C3 --configs $cfgs"
"=== CHAIN DONE $(Get-Date -Format HH:mm:ss)" | Out-File -Append -Encoding utf8 $log
