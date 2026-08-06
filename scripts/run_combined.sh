#!/usr/bin/env bash
# Final step: measure the ADOPTED configuration as a whole.
#
# B3a gave +1.6% and B4a gave +3.9%, but they were measured independently and
# gains do not add. B3a removes memory traffic that was already hidden behind
# compute; B4a removes kernel-launch overhead that was exposed on the critical
# path. Whether the combination lands at +5.5%, less, or more is an empirical
# question — so measure it instead of doing arithmetic.
#
# This also serves as the pre-flight check for the D/N=20 run: the recommended
# config should be measured exactly as it will be launched.
set -u
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

echo "### combined: B3a + B4a (the two adopted stage-B changes)"
uv run python scripts/measure_throughput.py --label combined_b3a_b4a \
  --extra "--loss-impl fused --optim-impl fused" 2>&1 | tail -6

# C3 root-scope compile turned out to be a free win (+6.2% AND 0.29 GB less memory
# than block scope), so the recommended config should include it. Measured separately
# from the pair above so the marginal contribution of each is visible.
echo "### combined + C3 root compile (the full recommended config)"
uv run python scripts/measure_throughput.py --label combined_all \
  --extra "--loss-impl fused --optim-impl fused --compile-scope root" 2>&1 | tail -6

# Same, plus whatever C1 granularity wins — filled in by the caller if C1 found one.
if [ "${AC_EVERY_N:-0}" != "0" ]; then
  echo "### combined + --ac-every-n $AC_EVERY_N"
  uv run python scripts/measure_throughput.py --label "combined_ac$AC_EVERY_N" \
    --extra "--loss-impl fused --optim-impl fused --ac-every-n $AC_EVERY_N" 2>&1 | tail -6
fi

echo "=== COMBINED DONE ==="
