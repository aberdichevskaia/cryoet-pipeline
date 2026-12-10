# The evidence: E29's project of two series, with what an export to RELION reads of
# each series, the MRA run its lane asks for, class 1 exported and RELION's finished
# refinement of it at bin 8, made here rather than kept in git, since its volumes are
# noise (make_run.py). The script also runs both dry runs the case rests on, and
# stops unless they go through. Needs the pipeline's python first on PATH, as E17's
# setup does, and the case's RELION5_MODULE, which the run's environment sets.
set -euo pipefail
case_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PYTHONPATH=src python3 "$case_dir/make_run.py" outputs/ryr1-bin8 > /dev/null
rm -f outputs/ryr1-bin8/artifacts.json.lock
