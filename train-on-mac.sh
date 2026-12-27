#!/bin/bash
# Train on the Mac with the code that is on the robot. Run this ON THE MAC:
#
#   ./train-on-mac.sh                 train a clean gait from scratch, and watch it in a 3D window
#   ./train-on-mac.sh watch [run]     open the 3D window again (default: the newest run)
#   ./train-on-mac.sh --from stand-12c --name stand-12d --steps 4e6      or choose the options
#
# It copies the current code from the Jetson, trains here, and copies that one run back to the
# Jetson. All options go to sim/train.py. Ctrl+C stops early: the run is saved and still copied back.
# Works in its own folder (~/quad7-train), not in any other copy of the project.
#
# Settings: JETSON=user@host  REMOTE=folder on the Jetson  WORK=folder here
#           QUAD7_PYTHON=a Python that already has requirements.txt installed
#           VIEW=0 to train without the 3D window (closing the window doesn't stop the training)
set -eu

JETSON=${JETSON:-orin@orin1.local}
REMOTE=${REMOTE:-quad7}
WORK=${WORK:-$HOME/quad7-train}
RUNS=servo-dashboard/sim/runs

die() { echo "Error: $*" >&2; exit 1; }

works() { "$1" -c 'import torch, mujoco, gymnasium, stable_baselines3, tensorboard' >/dev/null 2>&1; }
py=
find_python() {
  local p
  for p in "${QUAD7_PYTHON:-}" "$HOME/quad7/.venv/bin/python" "$WORK/.venv/bin/python"; do
    if [ -n "$p" ] && [ -x "$p" ] && works "$p"; then py=$p; return; fi
  done
}

# ---------- watch ----------
if [ "${1:-}" = watch ]; then
  cd "$WORK/$RUNS" 2>/dev/null || die "nothing trained here yet"
  run=${2:-$(ls -td */ 2>/dev/null | head -1)}
  run=${run%/}
  [ -n "$run" ] && [ -d "$run" ] || die "no run '$run' in $WORK/$RUNS"
  find_python
  [ -n "$py" ] || die "the training packages aren't installed yet: train once first"
  follow=
  if [ ! -f "$run/model.zip" ] || pgrep -f "sim/train.py.*$run" >/dev/null; then follow=--follow; fi
  exec "$(dirname "$py")/mjpython" "$WORK/servo-dashboard/sim/play.py" "$run" $follow
fi

# ---------- which run ----------
# Nothing said about how to walk: train clean, not train.py's default (trot rewards)
clean=1 speed= steps=
for a in "$@"; do
  case "$a" in
    --gait*|--base*|--symmetry*|--mirror*|--resume*|--from*) clean= ;;
    --speed*) speed=1 ;;
    --steps*) steps=1 ;;
  esac
done
if [ -n "$clean" ]; then
  set -- "$@" --gait clean
  [ -n "$speed" ] || set -- "$@" --speed 0.15
  [ -n "$steps" ] || set -- "$@" --steps 10e6
fi
name= resume= prev=
for a in "$@"; do
  case "$prev" in --name) name=$a ;; --resume) resume=$a ;; esac
  case "$a" in
    --name=*) name=${a#*=} ;;
    --resume=*) resume=${a#*=} ;;
    -h|--help) sed -n '2,16s/^# \{0,1\}//p' "$0"; exit 0 ;;
  esac
  prev=$a
done
if [ -n "$resume" ]; then
  run=$resume
elif [ -n "$name" ]; then
  run=$name
else
  run=mac-$(date +%m%d-%H%M)
  set -- "$@" --name "$run"
fi
case "$run" in *[!A-Za-z0-9._-]*|.*|-*) die "run name '$run': use letters, digits, dots, - and _" ;; esac

[ "$(uname -s)" = Darwin ] || die "this is $(hostname), not the Mac. Run it in a Terminal on the Mac itself (a VS Code window connected to the Jetson runs things on the Jetson)"
command -v node >/dev/null || die "Node.js is needed (the sim uses it to read the gait)"

# ---------- code and models from the Jetson ----------
# One shared connection, so a password is asked for once, not for every copy. (It is asked for again
# at the end if the connection dropped while training; ssh-copy-id on the Mac avoids passwords altogether.)
sock=$(mktemp -d /tmp/quad7.XXXXXX)
SSH="ssh -o ControlMaster=auto -o ControlPersist=yes -o ControlPath=$sock/s -o ServerAliveInterval=30"
trap '$SSH -O exit "$JETSON" 2>/dev/null; rm -rf "$sock"' EXIT
$SSH "$JETSON" "test -d $REMOTE/servo-dashboard/sim" || die "can't reach $REMOTE on $JETSON"
if [ -z "$resume" ]; then
  [ ! -e "$WORK/$RUNS/$run" ] || die "run $run already exists in $WORK: pick another --name"
  $SSH "$JETSON" "test ! -e $REMOTE/$RUNS/$run" || die "run $run already exists on the Jetson: pick another --name"
fi
echo "Copying the code from $JETSON..."
mkdir -p "$WORK/$RUNS"
rsync -e "$SSH" -az "$JETSON:$REMOTE/requirements.txt" "$WORK/"
rsync -e "$SSH" -az "$JETSON:$REMOTE/servo-dashboard/package.json" "$WORK/servo-dashboard/"
for d in sim robot public lib data; do
  rsync -e "$SSH" -az --delete --exclude /runs/ --exclude __pycache__ "$JETSON:$REMOTE/servo-dashboard/$d/" "$WORK/servo-dashboard/$d/"
done
# -u: keep a run here if it is newer than the Jetson's (its copy back didn't work last time)
rsync -e "$SSH" -azu --exclude checkpoints --exclude 'curves_*' "$JETSON:$REMOTE/$RUNS/" "$WORK/$RUNS/"

# ---------- Python ----------
find_python
if [ -z "$py" ]; then
  for p in python3.12 python3.13 python3.14 python3; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then base=$p; break; fi
  done
  [ -n "${base:-}" ] || die "no Python 3.12 or newer found: install one, or set QUAD7_PYTHON to the project's .venv/bin/python"
  echo "First time: installing the training packages in $WORK/.venv..."
  "$base" -m venv "$WORK/.venv"
  py=$WORK/.venv/bin/python
  "$py" -m pip install -q -r "$WORK/requirements.txt"
fi

# ---------- train ----------
echo "Gait settings from the dashboard: $(tr -d ' \n' < "$WORK/servo-dashboard/data/gait.json")"
if command -v caffeinate >/dev/null; then caffeinate -i -w $$ & fi   # keep the Mac awake
viewer=
if [ "${VIEW:-1}" != 0 ]; then
  echo "A 3D window opens at the first checkpoint. Closed it? Get it back with: $0 watch $run"
  "$(dirname "$py")/mjpython" "$WORK/servo-dashboard/sim/play.py" "$run" --follow >"$WORK/viewer.log" 2>&1 &
  viewer=$!
fi
trap : INT                                                            # Ctrl+C stops the training, not this script
status=0
"$py" "$WORK/servo-dashboard/sim/train.py" "$@" || status=$?
trap - INT

# ---------- copy the run back ----------
[ -f "$WORK/$RUNS/$run/model.zip" ] || { [ -z "$viewer" ] || kill "$viewer" 2>/dev/null || :; }
[ -f "$WORK/$RUNS/$run/model.zip" ] || die "training ended without a saved model (exit $status); see $WORK/$RUNS/$run"
[ "$status" = 0 ] || echo "Training ended with exit code $status; copying back what was saved."
echo "Copying $run to $JETSON..."
if ! rsync -e "$SSH" -az --exclude checkpoints "$WORK/$RUNS/$run/" "$JETSON:$REMOTE/$RUNS/$run/"; then
  echo "Copying back failed. The run is safe in $WORK/$RUNS/$run. Try again with:" >&2
  echo "  rsync -az --exclude checkpoints '$WORK/$RUNS/$run/' '$JETSON:$REMOTE/$RUNS/$run/'" >&2
  exit 1
fi
echo "Done: $run is on the Jetson in $REMOTE/$RUNS/$run"
echo "Watch it again: $0 watch $run"
exit "$status"
