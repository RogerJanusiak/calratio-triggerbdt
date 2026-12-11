#!/usr/bin/env bash
# Run `rjbdt results` on 16 cores in the background (nohup), so it
# survives a closed/timed-out browser tab. Run this ON the Jupyter lab instance
# or on the login node (it uses the repo's .venv there).
#
#   bash run_results.sh            start the run (refuses if one is already running)
#   bash run_results.sh status     is it running? + latest progress lines
#   bash run_results.sh tail       follow the log live (Ctrl-C leaves the run alone)
#   bash run_results.sh stop       stop the run (checkpoints are kept; rerun resumes)
#
# Extra args after `start` are passed through to rjbdt results, e.g.
#   bash run_results.sh start --no-resume
#   bash run_results.sh start --limited-events
#   bash run_results.sh start --daod
#
# Environment overrides: WORKERS (default 16; use fewer on the shared login node),
# RJBDT (path to the rjbdt executable).
set -uo pipefail

REPO="$HOME/WorkingDirectory/CalRatio/calratiobdt"
if [ -z "${RJBDT:-}" ]; then
    if [ -x "$REPO/.venv/bin/rjbdt" ]; then
        RJBDT="$REPO/.venv/bin/rjbdt"
    else
        RJBDT="$HOME/envs/rjbdt/bin/rjbdt"
    fi
fi
WORKERS="${WORKERS:-16}"
LOG="$REPO/run_results.log"
PIDFILE="$REPO/run_results.pid"

cd "$REPO" || exit 1

running_pid() {
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null && cat "$PIDFILE"
}

cmd="${1:-start}"
[ $# -gt 0 ] && shift

case "$cmd" in
start)
    if pid=$(running_pid); then
        echo "Already running (PID $pid). Use: bash run_results.sh status"
        exit 1
    fi
    # Agg: the notebook kernel's inline matplotlib backend is invalid outside it.
    # *_NUM_THREADS=1: one thread per worker, so N workers use N cores total.
    export MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    {
        echo "=== started $(date) : rjbdt results --workers $WORKERS $* ==="
    } >> "$LOG"
    # setsid + nohup: detached from the kernel/terminal, immune to SIGHUP.
    setsid nohup "$RJBDT" results --workers "$WORKERS" -v "$@" \
        >> "$LOG" 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "Started (PID $(cat "$PIDFILE")). Log: $LOG"
    echo "Check in with: bash $REPO/run_results.sh status"
    ;;
status)
    if pid=$(running_pid); then
        echo "Running (PID $pid):"
        ps -p "$pid" -o pid,stat,etime,%cpu,%mem,cmd
        echo "Worker processes: $(pgrep -P "$pid" | wc -l)"
    else
        echo "Not running."
    fi
    for dir in results_checkpoints_all_by_id results_checkpoints_by_id; do
        if [ -d "$dir" ]; then
            echo "$dir: $(find "$dir" -name '*.npz' | wc -l) checkpoint files"
        fi
    done
    if [ -f "$LOG" ]; then
        echo
        echo "--- last progress lines ---"
        # rich redraws progress bars with bare \r: read only the tail, then split.
        tail -c 20000 "$LOG" | tr '\r' '\n' | sed '/^[[:space:]]*$/d' | tail -8
    else
        echo "No log yet."
    fi
    [ -f "$REPO/pages/results_report.html" ] && ls -l "$REPO/pages/results_report.html"
    ;;
tail)
    tail -f "$LOG" | tr '\r' '\n'
    ;;
stop)
    if pid=$(running_pid); then
        pkill -TERM -P "$pid"; kill -TERM "$pid"
        echo "Stopped PID $pid. Checkpoints kept; 'start' resumes."
    else
        echo "Not running."
    fi
    ;;
*)
    echo "usage: bash run_results.sh [start|status|tail|stop]"; exit 2
    ;;
esac
