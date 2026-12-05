#!/usr/bin/env bash
set -e
set -o pipefail

ACTION=${1:-status}
REMOTE_HOST=${UCR_REMOTE_HOST:-rct.cs.ucr.edu}
REMOTE_USER=${UCR_REMOTE_USER:-mpate132}
REMOTE_REPO=${UCR_REMOTE_REPO:-/home/mpate132/redaction-p4-ucrecon}
SSH_KEY=${UCR_SSH_KEY:-}

if test -z "${SSH_KEY}"
then
echo "UCR_SSH_KEY is not set."
echo "Example: export UCR_SSH_KEY=\$HOME/.ssh/ucr_private_key"
exit 2
fi

if test ! -f "${SSH_KEY}"
then
echo "SSH key not found: ${SSH_KEY}"
exit 2
fi

DESTINATION=${REMOTE_USER}@${REMOTE_HOST}
SSH=(ssh -i "${SSH_KEY}" -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=6)

case "${ACTION}" in
sync)
"${SSH[@]}" "${DESTINATION}" "cd '${REMOTE_REPO}' && git pull origin main && git rev-parse --short HEAD"
;;
smoke)
"${SSH[@]}" "${DESTINATION}" "cd '${REMOTE_REPO}' && git pull origin main && bash pipeline_v2/scripts/run_final_smoke.sh"
;;
status)
"${SSH[@]}" "${DESTINATION}" "source \"\$(conda info --base)/etc/profile.d/conda.sh\" && conda activate academic-pipeline-v2 && academic-pipeline-v2 status --config=/home/mpate132/v2_config/economics_final_smoke_001.yaml; systemctl --user show economics-final-smoke-001-v5.service -p ActiveState -p SubState -p MainPID -p NRestarts"
;;
logs)
exec "${SSH[@]}" -t "${DESTINATION}" "journalctl --user -u economics-final-smoke-001-v5.service -f"
;;
check)
"${SSH[@]}" "${DESTINATION}" "date; nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader; curl --fail --silent http://127.0.0.1:8000/v1/models >/dev/null && echo 'vLLM: ready'; systemctl --user show economics-final-smoke-001-v5.service -p ActiveState -p SubState -p MainPID -p NRestarts"
;;
shell)
exec "${SSH[@]}" -t "${DESTINATION}"
;;
*)
echo "Usage: $0 {sync|smoke|status|logs|check|shell}"
exit 2
;;
esac
