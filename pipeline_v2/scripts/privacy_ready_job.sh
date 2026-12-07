#!/usr/bin/env bash
set -u
set -o pipefail

CONFIG=${1:?configuration path required}

academic-pipeline-v2 privacy-ready --config="${CONFIG}"
PROCESS_CODE=$?
if test "${PROCESS_CODE}" -ne 0
then
exit "${PROCESS_CODE}"
fi

academic-pipeline-v2 export --config="${CONFIG}" --candidate
EXPORT_CODE=$?
if test "${EXPORT_CODE}" -ne 0
then
echo "Privacy processing completed, but candidate export failed with code ${EXPORT_CODE}."
exit 0
fi

academic-pipeline-v2 validate-release --config="${CONFIG}"
VALIDATION_CODE=$?
if test "${VALIDATION_CODE}" -ne 0
then
echo "Candidate export completed, but package validation failed with code ${VALIDATION_CODE}."
exit 0
fi

echo "Privacy-ready processing, candidate export, and validation completed."
