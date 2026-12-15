#!/bin/bash
# A results server (scripts/serve_results.py) in a small CPU job of its own, so it
# lives apart from any pipeline job and from the ssh session that started it.
# scripts/dashboard_server.py submits it for scripts/open_dashboard on a laptop,
# from the clone's root, with the site's partition and QOS on the command line,
# which win over the lines below; the arguments after the script go to
# serve_results.py.
#
# The server reads the registry and cuts pictures from one tomogram at a time
# through a memory map: two CPUs and 16 GB are plenty for bin8 and bin4. It runs
# until the time limit or scancel (scripts/open_dashboard --stop); Slurm's SIGTERM
# stops it as Ctrl-C does, and its record then says it stopped. Its log is
# slurm-tomobear-dashboard-<job>.log in the clone's root, as every job's; its record
# is in outputs/.dashboard (src/tomobear/dashboard/records.py says why there).
#
#SBATCH --job-name=tomobear-dashboard
#SBATCH --output=slurm-%x-%j.log
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=12:00:00

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?not running under Slurm}
cd "$REPO"
source scripts/activate_env.sh
# This clone's code, whichever clone the environment's editable install names.
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
exec python scripts/serve_results.py "$@"
