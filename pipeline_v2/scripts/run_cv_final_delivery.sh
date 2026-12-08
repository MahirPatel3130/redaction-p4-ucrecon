#!/usr/bin/env bash
set -e
set +u
set -o pipefail

REPO=/home/mpate132/redaction-p4-ucrecon
PIPELINE=${REPO}/pipeline_v2
DATA=/home/mpate132/protected_ucr_full_20261110/ucr_production
PREVIOUS_RUN=/home/mpate132/research_runs_v2/economics_final_full_001
TEMPLATE=/home/mpate132/v2_config/economics_final_full_001.yaml
METADATA=/home/mpate132/protected_metadata/deidentified_application_data.csv
CONFIG=/home/mpate132/v2_config/economics_cv_final_delivery_001.yaml
RUN_ROOT=/home/mpate132/research_runs_v2/economics_cv_final_delivery_001
STATE_ROOT=/home/mpate132/research_state_v2_cv_final_delivery_001
UNIT=economics-cv-final-delivery-001

CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate academic-pipeline-v2

test -f "${METADATA}" || {
    echo "ERROR: application metadata CSV is missing: ${METADATA}"
    exit 1
}
test -d "${PREVIOUS_RUN}" || {
    echo "ERROR: reusable previous run is missing: ${PREVIOUS_RUN}"
    exit 1
}

cd "${REPO}"
git pull origin main
echo "Installed commit: $(git rev-parse --short HEAD)"

cd "${PIPELINE}"
python -m pip install --no-deps -e .
python -m pytest -q \
    -k "recommendation_letter_retains_journal_names or application_id_crosswalk or release_ledger_plural or cv_merge_does_not_pair or field_grounding_recovers"

if test ! -f "${RUN_ROOT}/protected/inventory.json"
then
    python scripts/prepare_final_full.py \
        --data-root "${DATA}" \
        --previous-run "${PREVIOUS_RUN}" \
        --template "${TEMPLATE}" \
        --config "${CONFIG}" \
        --run-root "${RUN_ROOT}" \
        --state-root "${STATE_ROOT}" \
        --application-metadata-csv "${METADATA}"
fi

python -c 'import sys; from pathlib import Path; from academic_pipeline_v2.config import load_config; c=load_config(Path(sys.argv[1])); print("CONFIGURATION VALID"); print("Output:", c.output_root); print("Metadata:", c.application_metadata_csv); print("Canonical reuse:", c.reuse_canonical_from); print("Letter semantic reuse:", c.reuse_semantic_from)' "${CONFIG}"
curl --fail --silent http://127.0.0.1:8000/v1/models >/dev/null

if test -f "${RUN_ROOT}/protected/inventory.json"
then
    COMMAND="academic-pipeline-v2 resume --config='${CONFIG}' && academic-pipeline-v2 export --config='${CONFIG}' --candidate && academic-pipeline-v2 validate-release --config='${CONFIG}' && python scripts/cv_loss_waterfall.py --run-root='${RUN_ROOT}'"
else
    COMMAND="academic-pipeline-v2 inventory --config='${CONFIG}' && academic-pipeline-v2 extract --config='${CONFIG}' && academic-pipeline-v2 process --config='${CONFIG}' && academic-pipeline-v2 resume --config='${CONFIG}' && academic-pipeline-v2 export --config='${CONFIG}' --candidate && academic-pipeline-v2 validate-release --config='${CONFIG}' && python scripts/cv_loss_waterfall.py --run-root='${RUN_ROOT}'"
fi

systemctl --user stop "${UNIT}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT}.service" 2>/dev/null || true
systemd-run --user --collect \
    --unit="${UNIT}" \
    --property=Restart=no \
    --property=MemoryHigh=150G \
    --property=MemoryMax=165G \
    --setenv=PATH="${PATH}" \
    --setenv=PYTHONPATH="${PIPELINE}/src" \
    /bin/bash -lc "cd '${PIPELINE}' && ${COMMAND}"

sleep 3
systemctl --user show "${UNIT}.service" \
    -p ActiveState \
    -p SubState \
    -p MainPID \
    -p NRestarts
echo "Run root: ${RUN_ROOT}"
echo "Monitor: journalctl --user -u ${UNIT}.service -f"
echo "Status: academic-pipeline-v2 status --config=${CONFIG}"
