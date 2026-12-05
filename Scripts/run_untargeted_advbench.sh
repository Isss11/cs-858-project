#!/usr/bin/env bash
# Run every YAML config in the untargeted AdvBench folders through run_driver, one at a time.
# A failed run is reported and skipped; the script exits nonzero if any run failed.
# Usage: scripts/run_untargeted_advbench.sh

set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_ROOT="Experiments/configs/untargeted_advbench"
FOLDERS=(pgd_fuyu pgd_clip pgd_llava prequant_unitok pgd_chameleon)
# Config filenames (basename only) to leave out of the run.
SKIP=(
    pgd_clip_high.yaml pgd_clip_low.yaml pgd_clip_medium.yaml
    pgd_fuyu_high.yaml pgd_fuyu_low.yaml pgd_fuyu_medium.yaml
    pgd_llava_high.yaml pgd_llava_low.yaml pgd_llava_medium.yaml
    prequant_unitok_high.yaml prequant_unitok_low.yaml prequant_unitok_medium.yaml
)

cd "$REPO_ROOT" || exit 1

failed=()
succeeded=0

for folder in "${FOLDERS[@]}"; do
    dir="$CONFIG_ROOT/$folder"
    if [[ ! -d "$dir" ]]; then
        echo "=== $folder: folder not found, skipping"
        continue
    fi

    mapfile -d '' configs < <(find "$dir" -type f \( -name '*.yaml' -o -name '*.yml' \) -print0 | sort -z)
    if (( ${#configs[@]} == 0 )); then
        echo "=== $folder: no configs, skipping"
        continue
    fi

    for config in "${configs[@]}"; do
        if [[ " ${SKIP[*]} " == *" $(basename "$config") "* ]]; then
            echo "=== Skipping $config (in SKIP list)"
            continue
        fi
        echo "=== Running $config"
        if uv run Experiments/run_driver.py --config "$config"; then
            succeeded=$((succeeded + 1))
        else
            echo "=== FAILED: $config"
            failed+=("$config")
        fi
    done
done

echo "=== Done: $succeeded succeeded, ${#failed[@]} failed"
for config in "${failed[@]}"; do
    echo "    $config"
done
(( ${#failed[@]} == 0 ))
