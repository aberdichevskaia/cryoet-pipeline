# The evidence: E27's project of two series, with an MRA run of the whole default
# schedule (five iterations) and its report, made here rather than kept in git,
# since its volumes are noise (make_run.py). Needs the pipeline's python first on
# PATH, as E17's setup does.
set -euo pipefail
case_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHONPATH=src python3 "$case_dir/make_run.py" outputs/ryr1-bin8
PYTHONPATH=src python3 scripts/dynamo_classification_report.py outputs/ryr1-bin8/mra/bin8-ssn
rm -f outputs/ryr1-bin8/artifacts.json.lock
