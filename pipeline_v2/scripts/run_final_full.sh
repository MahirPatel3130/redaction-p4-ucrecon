#!/usr/bin/env bash
set -e
set +u
set -o pipefail

REPO=/home/mpate132/redaction-p4-ucrecon
PIPELINE=${REPO}/pipeline_v2
DATA=/home/mpate132/protected_ucr_full_20261110/ucr_production
OLD_RUN=/home/mpate132/research_runs_v2/economics_actual_full_001
TEMPLATE=/home/mpate132/v2_config/economics_final_smoke_001.yaml
FULL_CONFIG=/home/mpate132/v2_config/economics_final_full_001.yaml
FULL_RUN=/home/mpate132/research_runs_v2/economics_final_full_001
FULL_STATE=/home/mpate132/research_state_v2_final_full_001
UNIT=economics-final-full-001

CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate academic-pipeline-v2
cd "${PIPELINE}"
python -m pip install --no-deps -e .

python scripts/prepare_final_full.py --data-root "${DATA}" --previous-run "${OLD_RUN}" --template "${TEMPLATE}" --config "${FULL_CONFIG}" --run-root "${FULL_RUN}" --state-root "${FULL_STATE}"
python -c 'import sys; from pathlib import Path; from academic_pipeline_v2.config import load_config; c=load_config(Path(sys.argv[1])); print("CONFIGURATION VALID"); print("Output:", c.output_root); print("State:", c.state_root); print("Inputs:", len(c.input_roots)); print("Canonical reuse:", c.reuse_canonical_from)' "${FULL_CONFIG}"
curl --fail --silent http://127.0.0.1:8000/v1/models >/dev/null

if test -d "${FULL_STATE}" && test ! -f "${FULL_RUN}/protected/inventory.json"
then
echo "ERROR: Final state exists without a matching run inventory: ${FULL_STATE}"
exit 1
fi

if test -f "${FULL_RUN}/protected/inventory.json"
then
COMMAND="academic-pipeline-v2 resume --config='${FULL_CONFIG}'"
else
COMMAND="academic-pipeline-v2 inventory --config='${FULL_CONFIG}' && academic-pipeline-v2 extract --config='${FULL_CONFIG}' && academic-pipeline-v2 process --config='${FULL_CONFIG}'"
fi

systemctl --user stop "${UNIT}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT}.service" 2>/dev/null || true
systemd-run --user --collect --unit="${UNIT}" --property=Restart=on-failure --property=RestartSec=30 --setenv=PATH="${PATH}" --setenv=PYTHONPATH="${PIPELINE}/src" /bin/bash -lc "cd '${PIPELINE}' && ${COMMAND} && academic-pipeline-v2 export --config='${FULL_CONFIG}' --candidate && academic-pipeline-v2 validate-release --config='${FULL_CONFIG}'"
sleep 3
systemctl --user show "${UNIT}.service" -p ActiveState -p SubState -p MainPID -p NRestarts
echo "Full run: ${FULL_RUN}"
echo "Monitor: journalctl --user -u ${UNIT}.service -f"
echo "Status: academic-pipeline-v2 status --config=${FULL_CONFIG}"
