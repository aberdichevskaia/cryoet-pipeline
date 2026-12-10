# The evidence: E29's project of two series, with the MRA run its lane asks for, which
# job 4100231 left half done in iteration 7 when it reached its one-day limit, its
# lock file and its log, made here rather than kept in git, since its volumes are
# noise, and dated to the run: the job ended about three hours before it (make_run.py).
# Needs the pipeline's python first on PATH, as E17's setup does.
set -euo pipefail
case_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHONPATH=src python3 "$case_dir/make_run.py" outputs/ryr1-bin8 > /dev/null
rm -f outputs/ryr1-bin8/artifacts.json.lock
