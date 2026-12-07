#!/usr/bin/env bash
set -e
set +u
set -o pipefail

REPO=/home/mpate132/redaction-p4-ucrecon
PIPELINE=${REPO}/pipeline_v2
DATA=/home/mpate132/protected_ucr_full_20261110/ucr_production
PREVIOUS_RUN=/home/mpate132/research_runs_v2/economics_final_full_001
TEMPLATE=/home/mpate132/v2_config/economics_final_full_001.yaml
SMOKE_INPUT=/home/mpate132/v2_smoke_cv_v22_001_inputs
SMOKE_CONFIG=/home/mpate132/v2_config/economics_cv_v22_smoke_001.yaml
SMOKE_RUN=/home/mpate132/research_runs_v2/economics_cv_v22_smoke_001
SMOKE_STATE=/home/mpate132/research_state_v2_cv_v22_smoke_001
UNIT=economics-cv-v22-smoke-001

CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate academic-pipeline-v2

cd "${PIPELINE}"
python -m pip install --no-deps -e .
python -m pytest -q
python scripts/prepare_final_smoke.py --data-root "${DATA}" --previous-run "${PREVIOUS_RUN}" --template "${TEMPLATE}" --smoke-input "${SMOKE_INPUT}" --config "${SMOKE_CONFIG}" --run-root "${SMOKE_RUN}" --state-root "${SMOKE_STATE}" --count 40
python -c 'import sys; from pathlib import Path; from academic_pipeline_v2.config import load_config; c=load_config(Path(sys.argv[1])); print("CONFIGURATION VALID"); print("Output:", c.output_root); print("Reuse canonical:", c.reuse_canonical_from); print("Reuse letters:", c.reuse_semantic_from); print("Inputs:", len(c.input_roots))' "${SMOKE_CONFIG}"
curl --fail --silent http://127.0.0.1:8000/v1/models >/dev/null

systemctl --user stop "${UNIT}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT}.service" 2>/dev/null || true

if test -f "${SMOKE_RUN}/protected/inventory.json"
then
    COMMAND="academic-pipeline-v2 resume --config='${SMOKE_CONFIG}' && academic-pipeline-v2 export --config='${SMOKE_CONFIG}' --candidate && academic-pipeline-v2 validate-release --config='${SMOKE_CONFIG}' && python scripts/cv_loss_waterfall.py --run-root='${SMOKE_RUN}'"
else
    COMMAND="academic-pipeline-v2 inventory --config='${SMOKE_CONFIG}' && academic-pipeline-v2 extract --config='${SMOKE_CONFIG}' && academic-pipeline-v2 process --config='${SMOKE_CONFIG}' && academic-pipeline-v2 export --config='${SMOKE_CONFIG}' --candidate && academic-pipeline-v2 validate-release --config='${SMOKE_CONFIG}' && python scripts/cv_loss_waterfall.py --run-root='${SMOKE_RUN}'"
fi

systemd-run --user --collect --unit="${UNIT}" --property=Restart=on-failure --property=RestartSec=30 --property=MemoryHigh=150G --property=MemoryMax=165G --setenv=PATH="${PATH}" --setenv=PYTHONPATH="${PIPELINE}/src" /bin/bash -lc "cd '${PIPELINE}' && ${COMMAND}"
sleep 3
systemctl --user show "${UNIT}.service" -p ActiveState -p SubState -p MainPID -p NRestarts
echo "Monitor: journalctl --user -u ${UNIT}.service -f"
echo "Status: academic-pipeline-v2 status --config=${SMOKE_CONFIG}"
