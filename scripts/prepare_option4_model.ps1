param(
    [string]$Python = '.venv/Scripts/python.exe',
    [int]$TrainOrigins = 1000
)
$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $repoRoot
try {
    $modelDir = 'artifacts/d04_269/option4'
    $subsetDir = 'data/processed/d04_sensor_subset_269/option4'
    $dataPath = "$subsetDir/pems04_d04_subset.npz"
    $graphPath = "$subsetDir/distance_d04_subset.csv"
    $mapping = "$subsetDir/mapping.csv"
    if (-not (Test-Path -LiteralPath $dataPath)) {
        & $Python scripts/build_d04_269_subset.py --output-dir $subsetDir --mapping-output $mapping
    }
    & $Python scripts/train_stid.py --data $dataPath --graph $graphPath --output $modelDir --max-train-origins $TrainOrigins
    & $Python scripts/benchmark_density_head.py --data $dataPath --graph $graphPath --output-dir $modelDir --all-horizons
    & $Python scripts/benchmark_density_blend.py --data $dataPath --graph $graphPath --output-dir $modelDir
    & $Python scripts/export_stid_hybrid.py --output-dir $modelDir --output "$modelDir/stid_hybrid.npz" --mapping $mapping --graph $graphPath
    & $Python scripts/evaluate_option4_stid.py --data $dataPath --graph $graphPath --model "$modelDir/stid_hybrid.npz" --checkpoint "$modelDir/stid_lite.pt" --output "$modelDir/evaluation.json"
}
finally {
    Pop-Location
}
