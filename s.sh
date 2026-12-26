#!/bin/bash
# s.sh "script" : one paused step; every step is logged to runs/steps.log
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
echo "$(date +%T) $1" >> runs/steps.log
python drive.py --pause "$1" >/dev/null || echo FAILED
