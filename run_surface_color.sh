#!/bin/bash
# Reproduce the experiments of
#   Cheng Ye and Pan Zhang, Chin. Phys. B 35, 070301 (2026), doi:10.1088/1674-1056/ae663a
#
# By default, the script runs the main-text experiments with the reference
# pruning thresholds eps, together with the temporal-depth scaling of Appendix D:
#   Surface correlation analysis:
#     - d=5, r=5,  shots=[50k,500k,5M],   max_order=4, eps=(1.6e-4, 3e-5), mode=given+inference
#     - d=5, r=15, shots=[7M],            max_order=4, eps=(1.6e-4, 3e-5), mode=inference
#     - d=5, r=25, shots=[9M],            max_order=4, eps=(1.6e-4, 3e-5), mode=inference
#
#   Surface decoding:
#     - d=5, r=5, shots=[50k,500k,5M]
#
#   Color correlation analysis and decoding:
#     - d=5, r=4, shots=[150k,1.5M,15M], max_order=8, eps=(6e-5, 3e-5)
#
# With --threshold-sensitivity, the script runs the Appendix E experiments instead:
# the same circuits with eps scaled to 1/2 and 3/2 of the reference values
# (p_min/4 and 3p_min/4). The reference column (p_min/2) of Tables E1 and E2 is
# produced by the default run. No decoding is performed in this mode.
#
# With --clique-timing, the script runs the Appendix F experiment instead: the CPU
# core time of the clique-search stage for the d=5,7,9,11, r=5 surface code at
# shots=[50k,500k,5M], averaged over 5 runs. Only the clique search is timed; the
# pair correlations run on the CPU as in the published run.
#
# Usage:
#   ./run_surface_color.sh [options]
# Options:
#   --surface                 Run surface code experiment only
#   --color                   Run color code experiment only
#   --threshold-sensitivity   Run the Appendix E experiments (correlation analysis only)
#   --clique-timing           Run the Appendix F clique-search timing (surface code, r=5)
#   --ca-only                 Run correlation analysis (CA) only, skip decoding
#   --decode-only             Run decoding only (requires CA output to exist)
#   --device DEVICE           Compute device, default cuda:0
#   --base-dir DIR            Output root directory, default data

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR:$PYTHONPATH"

# Default parameters
RUN_SURFACE=0
RUN_COLOR=0
RUN_SENSITIVITY=0
RUN_TIMING=0
RUN_CA=1
RUN_DECODE=1
DEVICE="${DEVICE:-cuda:0}"
BASE_DIR="${BASE_DIR:-data}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --surface)
            RUN_SURFACE=1
            shift
            ;;
        --color)
            RUN_COLOR=1
            shift
            ;;
        --threshold-sensitivity)
            RUN_SENSITIVITY=1
            RUN_DECODE=0
            shift
            ;;
        --clique-timing)
            RUN_TIMING=1
            RUN_DECODE=0
            shift
            ;;
        --ca-only)
            RUN_CA=1
            RUN_DECODE=0
            shift
            ;;
        --decode-only)
            RUN_CA=0
            RUN_DECODE=1
            shift
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        --base-dir)
            BASE_DIR="$2"
            shift 2
            ;;
        -h|--help)
            echo "Usage: $0 [--surface] [--color] [--threshold-sensitivity] [--clique-timing] [--ca-only] [--decode-only] [--device DEVICE] [--base-dir DIR]"
            echo ""
            echo "  --surface      Run surface code experiment only"
            echo "  --color        Run color code experiment only"
            echo "                 If neither specified, run both surface and color"
            echo ""
            echo "  --threshold-sensitivity"
            echo "                 Run the Appendix E experiments: correlation analysis with eps"
            echo "                 scaled to 1/2 and 3/2 of the reference values. Implies --ca-only"
            echo ""
            echo "  --clique-timing"
            echo "                 Run the Appendix F experiment: CPU time of the clique-search stage"
            echo "                 for the surface code at r=5. Implies --ca-only"
            echo ""
            echo "  --ca-only      Run correlation analysis only"
            echo "  --decode-only  Run decoding only (requires existing CA output)"
            echo "                 If neither specified, run CA then decode"
            echo ""
            echo "  --device       Compute device, default cuda:0"
            echo "  --base-dir     Output root directory, default data"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Sensitivity runs produce no input for decoding, which uses the reference eps
if [[ $RUN_SENSITIVITY -eq 1 && $RUN_CA -eq 0 ]]; then
    echo "Error: --threshold-sensitivity cannot be combined with --decode-only"
    exit 1
fi

# The clique-search timing is a separate experiment
if [[ $RUN_TIMING -eq 1 && ( $RUN_CA -eq 0 || $RUN_SENSITIVITY -eq 1 ) ]]; then
    echo "Error: --clique-timing cannot be combined with --decode-only or --threshold-sensitivity"
    exit 1
fi

# If neither --surface nor --color specified, run both
if [[ $RUN_SURFACE -eq 0 && $RUN_COLOR -eq 0 ]]; then
    RUN_SURFACE=1
    RUN_COLOR=1
fi

run_surface_ca() {
    echo "========== Surface Code: Correlation Analysis =========="
    python -c "
from experiments import run_correlation_analysis

run_correlation_analysis(
    distance=5,
    rounds=5,
    p_circuit=0.001,
    shots_analysis_list=[50000, 500000, 5000000],
    max_order=4,
    inference_eps=(1.6e-4, 3e-5),
    code_task='surface_code:rotated_memory_x',
    device='$DEVICE',
    CA_mode=['given', 'inference'],
    batch_shots=25000,
    base_dir='$BASE_DIR',
)

run_correlation_analysis(
    distance=5,
    rounds=15,
    p_circuit=0.001,
    shots_analysis_list=[7000000],
    max_order=4,
    inference_eps=(1.6e-4, 3e-5),
    code_task='surface_code:rotated_memory_x',
    device='$DEVICE',
    CA_mode=['inference'],
    batch_shots=100000,
    base_dir='$BASE_DIR',
)

run_correlation_analysis(
    distance=5,
    rounds=25,
    p_circuit=0.001,
    shots_analysis_list=[9000000],
    max_order=4,
    inference_eps=(1.6e-4, 3e-5),
    code_task='surface_code:rotated_memory_x',
    device='$DEVICE',
    CA_mode=['inference'],
    batch_shots=50000,
    base_dir='$BASE_DIR',
)
"
}

run_surface_ca_sensitivity() {
    echo "========== Surface Code: Threshold Sensitivity (Appendix E) =========="
    python -c "
from experiments import run_correlation_analysis

# d=5, r=5 surface code, Table E1: eps scaled to 1/2 and 3/2 of the reference values.
# Use smaller batch_shots here because the expanded inferred hyperedge set
# increases intermediate tensor size and can otherwise trigger CUDA OOM.
run_correlation_analysis(
    distance=5,
    rounds=5,
    p_circuit=0.001,
    shots_analysis_list=[50000, 500000, 5000000],
    max_order=4,
    inference_eps=(8e-5, 1.5e-5),
    code_task='surface_code:rotated_memory_x',
    device='$DEVICE',
    CA_mode=['given', 'inference'],
    batch_shots=5000,
    base_dir='$BASE_DIR',
)

run_correlation_analysis(
    distance=5,
    rounds=5,
    p_circuit=0.001,
    shots_analysis_list=[50000, 500000, 5000000],
    max_order=4,
    inference_eps=(2.4e-4, 4.5e-5),
    code_task='surface_code:rotated_memory_x',
    device='$DEVICE',
    CA_mode=['given', 'inference'],
    batch_shots=5000,
    base_dir='$BASE_DIR',
)
"
}

run_surface_clique_timing() {
    echo "========== Surface Code: Clique-Search Timing (Appendix F) =========="
    python -c "
from experiments import run_clique_timing

# CPU core time of the clique-search stage at r=5, averaged over 5 runs (Table F1).
# The pair correlations run on the CPU, as in the published run.
run_clique_timing(
    sweep=[
        ([5, 7, 9, 11], 50000, [201, 202, 203, 204, 205]),
        ([5, 7, 9, 11], 500000, [301, 302, 303, 304, 305]),
        ([5], 5000000, [511, 512, 513, 514, 515]),
        ([7, 9, 11], 5000000, [401, 402, 403, 514, 515]),
    ],
    rounds=5,
    p_circuit=0.001,
    max_order=4,
    inference_eps=(1.6e-4, 3e-5),
    code_task='surface_code:rotated_memory_x',
    device='cpu',
    base_dir='$BASE_DIR',
)
"
}

run_surface_decode() {
    echo "========== Surface Code: Decoding =========="
    python -c "
from experiments import run_decode_from_files
from utils import get_ca_base_dir

ler_paths = run_decode_from_files(
    get_ca_base_dir(
        code_task='surface_code:rotated_memory_x',
        distance=5,
        rounds=5,
        base_dir='$BASE_DIR',
    ),
    shots_analysis_list=[50000, 500000, 5000000],
    inference_eps=[1.6e-4, 3e-5],
    target_logical_errors=200,
    decoder='bposd',
)
print('Surface results saved:', ler_paths)
"
}

run_color_ca() {
    echo "========== Color Code: Correlation Analysis =========="
    python -c "
from experiments import run_correlation_analysis

run_correlation_analysis(
    distance=5,
    rounds=4,
    p_circuit=0.001,
    shots_analysis_list=[150000, 1500000, 15000000],
    max_order=8,
    inference_eps=(6e-5, 3e-5),
    code_task='color_code:memory_xyz',
    device='$DEVICE',
    CA_mode=['given', 'inference'],
    batch_shots=50000,
    base_dir='$BASE_DIR',
)
"
}

run_color_ca_sensitivity() {
    echo "========== Color Code: Threshold Sensitivity (Appendix E) =========="
    python -c "
from experiments import run_correlation_analysis

# d=5, r=4 color code, Table E2: eps scaled to 1/2 and 3/2 of the reference values.
# Keep batch_shots conservative here as well for the new inference settings.
run_correlation_analysis(
    distance=5,
    rounds=4,
    p_circuit=0.001,
    shots_analysis_list=[150000, 1500000, 15000000],
    max_order=8,
    inference_eps=(3e-5, 1.5e-5),
    code_task='color_code:memory_xyz',
    device='$DEVICE',
    CA_mode=['given', 'inference'],
    batch_shots=5000,
    base_dir='$BASE_DIR',
)

run_correlation_analysis(
    distance=5,
    rounds=4,
    p_circuit=0.001,
    shots_analysis_list=[150000, 1500000, 15000000],
    max_order=8,
    inference_eps=(9e-5, 4.5e-5),
    code_task='color_code:memory_xyz',
    device='$DEVICE',
    CA_mode=['given', 'inference'],
    batch_shots=5000,
    base_dir='$BASE_DIR',
)
"
}

run_color_decode() {
    echo "========== Color Code: Decoding =========="
    python -c "
from experiments import run_decode_from_files
from utils import get_ca_base_dir

ler_paths = run_decode_from_files(
    get_ca_base_dir(
        code_task='color_code:memory_xyz',
        distance=5,
        rounds=4,
        base_dir='$BASE_DIR',
    ),
    shots_analysis_list=[150000, 1500000, 15000000],
    inference_eps=[6e-5, 3e-5],
    target_logical_errors=400,
    decoder='bposd',
)
print('Color results saved:', ler_paths)
"
}

# Execute
if [[ $RUN_TIMING -eq 1 ]]; then
    run_surface_clique_timing
fi

if [[ $RUN_SURFACE -eq 1 && $RUN_TIMING -eq 0 ]]; then
    if [[ $RUN_CA -eq 1 ]]; then
        if [[ $RUN_SENSITIVITY -eq 1 ]]; then
            run_surface_ca_sensitivity
        else
            run_surface_ca
        fi
    fi
    if [[ $RUN_DECODE -eq 1 ]]; then
        run_surface_decode
    fi
fi

if [[ $RUN_COLOR -eq 1 && $RUN_TIMING -eq 0 ]]; then
    if [[ $RUN_CA -eq 1 ]]; then
        if [[ $RUN_SENSITIVITY -eq 1 ]]; then
            run_color_ca_sensitivity
        else
            run_color_ca
        fi
    fi
    if [[ $RUN_DECODE -eq 1 ]]; then
        run_color_decode
    fi
fi

echo ""
echo "========== Experiments completed =========="
