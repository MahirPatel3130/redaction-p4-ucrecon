# Academic Document Pipeline V2

V2 is an isolated, offline, text-first pipeline for converting P4-sensitive academic CVs and
recommendation letters into a semantic-preserving de-identified research dataset. It does not
import or change the repository's v1 pipeline.

The source PDF is processed once into protected canonical text. Native PyMuPDF extraction is used
when reliable; PaddleOCR handles deficient pages. All later model extraction, identity resolution,
de-identification, finite privacy validation, and export reuse the cached canonical representation.

Privacy validation is evidence-grounded and terminating. Grounded structured fields, deterministic
patterns, and protected aliases are authoritative. A local offline NER model proposes additional
source spans. Policy-prohibited PERSON, ORG, and WORK labels are accepted as grounded NER evidence;
Qwen only classifies ambiguous candidates such as locations that may or may not be postal addresses.
It cannot invent text or offsets. Code unions full-context and masked-context NER scans before one
replacement batch, then verifies substitutions and scans for deterministic identifiers and accepted
aliases. It does not rerun a context-sensitive NER model over placeholder-modified prose. Contextual
re-identification is assessed separately at application
level and never drives character-span deletion. The terminal states
are `validated_candidate`, `review_required`, and `withheld`. Only `validated_candidate` documents
enter the candidate researcher package. Ambiguous grounded privacy spans are conservatively replaced;
the stratified sample is an optional audit and does not require per-document adjudication. Confirmed
deterministic or protected-alias leakage still withholds content.

## V2.1 final-revision behavior

- Every PDF is inventoried regardless of filename or application document count.
- Filename, canonical-text evidence, and (only when needed) constrained Qwen classification assign
  `cv`, `recommendation_letter`, or `other`. Low-confidence documents become `other` rather than
  being guessed.
- Exact duplicate PDFs are represented but processed once. Every distinct CV is retained, assigned
  a version index, and one successfully parsed CV is deterministically marked primary.
- CV sections and publication batches have independent checkpoints. Publication batches contain at
  most 20 nonblank source rows and approximately 12,000 characters by default. A bounded second pass
  targets only measured coverage or grounding gaps.
- Every semantic null has an explicit status and null reason. CSV research fields use separate value,
  status, model-confidence, confidence-source, null-reason, and validation-flag columns.
- A clean registry is recommended for the final run. Applicants resolve structurally within an
  application; recommenders resolve across applications using verified identifiers, compatible exact
  contacts, or an exact conflict-free full recommender name with recorded lower confidence.

## Output boundary

```text
RUN_ROOT/
├── protected/                 # P4: canonical text, values, mappings, checkpoints, QA
├── metrics/                   # sanitized timings and counts
├── researcher_candidate/      # de-identified, pending sampled approval
└── researcher/                # de-identified approved release

STATE_ROOT/
└── registry.sqlite            # P4: stable identities and protected aliases
```

Never transfer `protected/` or `registry.sqlite` as part of the standard researcher delivery.

## Environment

Create the pipeline environment:

```bash
cd pipeline_v2
conda env create -f environments/pipeline.yml
conda activate academic-pipeline-v2
python -m pip install --no-deps -e .
```

Install exactly one offline NER adapter in the pipeline environment (both may be installed for a
paired benchmark):

```bash
python -m pip install -e '.[ner-spacy]'
# or
python -m pip install -e '.[ner-gliner]'
```

Stage the NER weights before entering offline mode. Production configuration must point to an
existing local directory; V2 will not download NER weights at runtime. Suggested benchmark models
are spaCy `en_core_web_lg` and `urchade/gliner_medium-v2.1`. Neither is automatically designated the
winner: compare recall, false-positive replacements, withholding, latency, and memory first.

On an air-gapped production host, stage all wheels, PaddleOCR models, and LLM weights through the
approved process first. Runtime commands must not download dependencies or models.

Set `ocr.text_detection_model_dir` and `ocr.text_recognition_model_dir` to existing local model
directories. V2 refuses to initialize PaddleOCR without explicit local paths, preventing accidental
runtime downloads. The orientation model path is optional.

Create the separate model-server environment after validating a Blackwell-compatible vLLM/Torch
combination:

```bash
conda env create -f environments/model_server.yml
conda activate academic-pipeline-v2-vllm
```

Start Qwen3-14B from a local model directory. Bind only to loopback:

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
vllm serve /protected/models/Qwen3-14B \
  --served-model-name Qwen/Qwen3-14B \
  --host 127.0.0.1 \
  --port 8000 \
  --max-model-len 32768
```

Use the exact vLLM options supported by the version validated on the restricted host; the pipeline
requires only the local OpenAI-compatible chat-completions endpoint and JSON-schema responses.

## Configuration

Copy `configs/default.yaml` to a protected location and set:

- Every recruitment `input_root`.
- A new immutable `output_root` for the run.
- A new protected `state_root` for a clean final identity registry.
- Optional `reuse_canonical_from` pointing to a prior run. Only successful canonical artifacts whose
  source and artifact SHA-256 checksums match are promoted; semantic/privacy artifacts are never
  imported this way.
- The local model name served by vLLM.
- The loopback endpoint and privacy policy path.
- `ner.enabled: true`, one of `spacy` or `gliner`, and the staged local `ner.model_path`.

Leaving NER disabled is fail-closed: documents become `review_required` rather than being treated as
privacy validated.

Paths are configuration-relative when not absolute. Do not commit production configuration if it
contains protected paths.

## Mac remote control (no command relaying)

After cloning this repository on a trusted Mac, set the path to its private SSH key once:

```bash
export UCR_SSH_KEY="$HOME/.ssh/ucr_private_key"
```

Then control the restricted server directly from the Mac:

```bash
bash pipeline_v2/scripts/ucr_remote.sh smoke
bash pipeline_v2/scripts/ucr_remote.sh status
bash pipeline_v2/scripts/ucr_remote.sh logs
bash pipeline_v2/scripts/ucr_remote.sh check
```

The controller sends commands over SSH but never copies the key or protected data into Git.
Override the defaults with `UCR_REMOTE_HOST`, `UCR_REMOTE_USER`, or `UCR_REMOTE_REPO` when needed.

## Normal workflow

```bash
academic-pipeline-v2 inventory --config /protected/v2/config.yaml
academic-pipeline-v2 extract --config /protected/v2/config.yaml
academic-pipeline-v2 process --config /protected/v2/config.yaml
academic-pipeline-v2 status --config /protected/v2/config.yaml
academic-pipeline-v2 export --config /protected/v2/config.yaml --candidate
academic-pipeline-v2 validate-release --config /protected/v2/config.yaml
```

Create a protected audit sample of any remaining findings before changing policy or prompts:

```bash
academic-pipeline-v2 audit-privacy --config /protected/v2/config.yaml --per-type 5
```

The resulting `protected/audit/privacy_findings.csv` contains P4 text and must never be transferred
with the researcher package. It is intended to label representative findings as true identifiers,
false positives, or ambiguous cases.

`process` also runs canonical extraction when it has not already completed. Canonical extraction,
semantic extraction, and privacy validation are independently cached.

Optionally audit the stratified sample of automatically releasable documents listed in:

```text
RUN_ROOT/protected/review/sample.csv
```

When `privacy.require_human_review` is explicitly enabled, enter `pass` for every genuinely inspected
passing row and bind that review to the candidate. With the V2.1 default (`false`), candidate
validation and final export do not require this optional audit:

```bash
academic-pipeline-v2 finalize-review \
  --config /protected/v2/config.yaml \
  --decisions /protected/v2/runs/run_001/protected/review/sample.csv

academic-pipeline-v2 export --config /protected/v2/config.yaml --release
```

The deliverable is `RUN_ROOT/researcher/`.

## Resume and automatic recovery

After interruption, or to retry only failed/withheld stages:

```bash
academic-pipeline-v2 resume --config /protected/v2/config.yaml
```

To finish privacy validation and packaging for documents that already have compatible semantic
artifacts, without making any new semantic extraction calls:

```bash
academic-pipeline-v2 privacy-ready --config /protected/v2/config.yaml
```

This delivery-first mode is checkpoint-safe. Documents without a completed semantic artifact are
included in quality metadata as withheld and can be recovered later with `resume`; they cannot block
privacy processing of the completed set.

Validated compatible checkpoints are reused. Failed canonical/semantic stages and withheld or
review-required privacy stages are retried. Changing the NER backend, model path, threshold, or
candidate batch size invalidates only privacy artifacts; canonical and semantic artifacts remain
reusable. `privacy.maximum_repairs` remains configuration-compatible, but privacy validation performs
exactly one deterministic replacement batch when it is greater than zero. There is no generative
repair loop. Unresolved documents remain withheld without blocking safe documents.

Example detached production run:

```bash
tmux new-session -d -s academic-v2-process bash -lc '
source /home/USER/miniconda3/etc/profile.d/conda.sh
conda activate academic-pipeline-v2
cd /path/to/repository/pipeline_v2
academic-pipeline-v2 process --config /protected/v2/config.yaml
'
```

Monitor only the sanitized log:

```bash
tail -f /protected/v2/runs/run_001/metrics/pipeline.log
```

## Synthetic tests and smoke run

Tests do not require a GPU, network, or private data:

```bash
python -m pip install -e '.[test]'
pytest
```

Generate fictional PDFs:

```bash
python scripts/generate_synthetic_fixtures.py --output-root fixtures/generated
```

For a complete mock smoke run, copy `configs/benchmark.yaml`, change `model.backend` to `mock`, and
run inventory, process, candidate export, and validation. The mock backend is never selected by a
production configuration unless explicitly requested.

Build a deterministic 40-application symlink-only production smoke corpus, including irregular
counts and prior failures when available:

```bash
python scripts/create_stratified_smoke.py \
  --input-root /home/mpate132/protected_ucr_full_20261110/ucr_production/recruitment_JPF01795 \
  --input-root /home/mpate132/protected_ucr_full_20261110/ucr_production/recruitment_JPF01796 \
  --input-root /home/mpate132/protected_ucr_full_20261110/ucr_production/recruitment_JPF01801 \
  --input-root /home/mpate132/protected_ucr_full_20261110/ucr_production/recruitment_JPF02019 \
  --previous-run /home/mpate132/research_runs_v2/economics_actual_full_001 \
  --output-root /home/mpate132/v2_smoke_final_inputs \
  --count 40
```

## Benchmarking

Run the same fixture/configuration with the Gemma v1 baseline, Qwen3-14B, and Qwen3-32B. For each
v2 run:

```bash
academic-pipeline-v2 process --config /protected/v2/benchmark_qwen14b.yaml
academic-pipeline-v2 export --config /protected/v2/benchmark_qwen14b.yaml --candidate
academic-pipeline-v2 evaluate --config /protected/v2/benchmark_qwen14b.yaml
```

Compare `metrics/evaluation.json`, `metrics/run_summary.json`, and document timings. Do not select a
winner without paired accuracy, privacy, latency, token, and VRAM measurements.

The timing files include `structured_mention_count`, `ner_backend`, NER candidate counts, and
preserved-candidate counts. Dataset-level contextual advisories are stored separately under
`protected/contextual_risk/`; they do not change span-level release status.

## Optional v1 identity migration

Preview first:

```bash
academic-pipeline-v2 migrate-v1-registry \
  --config /protected/v2/config.yaml \
  --v1-registry /protected/relationship_state/identity_registry.json \
  --dry-run
```

Apply once after reviewing the summary:

```bash
academic-pipeline-v2 migrate-v1-registry \
  --config /protected/v2/config.yaml \
  --v1-registry /protected/relationship_state/identity_registry.json \
  --apply
```

Normal v2 runs never read v1 state.

## Researcher package

The clean v2 package includes canonical JSONL records for all document coverage, every released CV
version, and released letters; normalized CSVs for education, employment, publications, authors,
people, organizations, works, relationships, and quality; plus documentation and checksums.
`applications.csv` identifies the selected primary CV while retaining version counts. Original
values, paths, filenames, evidence spans, geometry, mappings, and model responses remain protected.

See [architecture](docs/architecture.md) and [benchmark design](docs/benchmark.md).

## Targeted incomplete-document repair

`resume` preserves compatible completed canonical, semantic, and privacy artifacts. It retries
failed pages with configured local OCR, labels unrecoverable pages
`canonical_page_unrecoverable`, and uses bounded section-specific extraction when a dense CV
truncates the full CV contract. Blank pages are recorded separately and do not fail a document.

Ambiguous NER findings are never automatically approved. Reviewers may provide a protected local
CSV with one explicit document-level decision per reviewed document:

```csv
document_id,decision,reviewer_note
document_opaque_id,preserve,Reviewed all ambiguous spans
document_other_id,withhold,Identity remains ambiguous
```

Valid decisions are `preserve` and `withhold`. Apply them inside the protected environment:

```bash
academic-pipeline-v2 apply-ner-review \
  --config /protected/v2/config.yaml \
  --decisions /protected/v2/ner_review_decisions.csv
```

Then rerun candidate export. The review file and protected evidence are never copied into the
researcher package.

## V2.2 evidence-first CV recovery

V2.2 replaces line-count coverage estimates with a protected candidate ledger. Education,
employment, and publication candidates have stable source spans, boundary signals, an explicit
disposition, and section-level coverage counts. Publication batches contain at most eight candidate
entries by default. A failed batch is isolated: successful sections and batches remain available
for partial safe release, and only unresolved candidates receive one changed-strategy recovery
attempt.

Each model-emitted CV item must name a candidate from its current document and batch. Batch
envelopes and individual items are validated separately, so an invalid sibling is recorded with a
safe failure code without discarding valid items. Candidate linkage and semantic grounding are
different measurements: `accepted_candidate_count` has candidate units, `emitted_item_count` and
`candidate_linked_item_count` have item units, and `grounded_item_count` counts linked items whose
found source fields have evidence within the candidate. Every candidate has exactly one terminal
disposition: accepted item, non-item, unresolved, or interpretation failure.

Candidate discovery is intentionally not treated as ground truth. Heading-bounded fallback
candidates allow extraction when line heuristics miss entries; precision and recall must still be
measured against the stratified protected smoke review.

The researcher `cv_profiles.jsonl` records `candidate_coverage` for each section. The protected
loss waterfall can be regenerated without model calls:

```bash
python scripts/cv_loss_waterfall.py --run-root /protected/research_runs/run_name
```

For the final CV-focused delivery on the restricted UCR host, upload the de-identified
application metadata CSV to `/home/mpate132/protected_metadata/deidentified_application_data.csv`
and run `bash scripts/run_cv_final_delivery.sh`. The launcher reuses canonical text and letter
semantics, reruns CV semantics and privacy, writes `application_id_crosswalk.csv`, retries
incomplete CV checkpoints once, and never enters an automatic restart loop.

New immutable runs may set both `reuse_canonical_from` and `reuse_semantic_from`. Canonical reuse is
checksum-verified for every document. Semantic reuse is deliberately limited to compatible,
checksum-verified recommendation-letter artifacts; V2.1 CV semantics are never imported into the
V2.2 CV subsystem.

Candidate export writes `release_ledger.json` and reconciles `metrics/run_summary.json` from the
final document-ID ledger. Recommendation-letter placeholders are parsed; malformed placeholder
syntax is withheld at export rather than silently repaired.

On the restricted UCR machine, launch the 40-application V2.2 smoke test with:

```bash
cd /home/mpate132/redaction-p4-ucrecon
git pull origin main
bash pipeline_v2/scripts/run_cv_v22_smoke.sh
```
