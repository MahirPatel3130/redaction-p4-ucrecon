#!/usr/bin/env bash
set -e
set +u
set -o pipefail

REPO=/home/mpate132/redaction-p4-ucrecon
PIPELINE=${REPO}/pipeline_v2
CONFIG=/home/mpate132/v2_config/economics_final_full_001.yaml
RUN_ROOT=/home/mpate132/research_runs_v2/economics_final_full_001
UNIT=economics-final-full-privacy-ready-001

CONDA_BASE=$(conda info --base)
source "${CONDA_BASE}/etc/profile.d/conda.sh"
conda activate academic-pipeline-v2
cd "${PIPELINE}"
python -m pip install --no-deps -e .

python - "${CONFIG}" <<'PY'
import sys
from pathlib import Path
import yaml

path = Path(sys.argv[1])
payload = yaml.safe_load(path.read_text(encoding="utf-8"))
payload["model"]["max_inflight"] = 4
path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
print("Privacy-ready max_inflight:", payload["model"]["max_inflight"])
PY

python -c 'import sys; from pathlib import Path; from academic_pipeline_v2.config import load_config; c=load_config(Path(sys.argv[1])); print("CONFIGURATION VALID"); print("Output:", c.output_root); print("Max inflight:", c.model.max_inflight)' "${CONFIG}"
test -f "${RUN_ROOT}/protected/inventory.json"
curl --fail --silent http://127.0.0.1:8000/v1/models >/dev/null

systemctl --user stop "${UNIT}.service" 2>/dev/null || true
systemctl --user reset-failed "${UNIT}.service" 2>/dev/null || true

systemd-run --user --collect --unit="${UNIT}" --property=Restart=on-failure --property=RestartSec=30 --property=MemoryHigh=150G --property=MemoryMax=165G --setenv=PATH="${PATH}" --setenv=PYTHONPATH="${PIPELINE}/src" /bin/bash "${PIPELINE}/scripts/privacy_ready_job.sh" "${CONFIG}"
sleep 3
systemctl --user show "${UNIT}.service" -p ActiveState -p SubState -p MainPID -p NRestarts -p MemoryCurrent -p MemoryPeak
echo "Monitor: journalctl --user -u ${UNIT}.service -f"
echo "Status: academic-pipeline-v2 status --config=${CONFIG}"
