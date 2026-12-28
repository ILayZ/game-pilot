#!/bin/bash
# go.sh [минут] : бот идёт по маршруту без Gemini, игра на паузе
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
audio=()
if [[ ${AUDIO_ALERT:-0} == 1 ]]; then
  audio+=(--audio-alert)
elif [[ ${AUDIO_CUE:-0} == 1 ]]; then
  audio+=(--audio-cue)
fi
python play.py --control --now --offline --route ${ROUTE:-routes/west_arcade} --minutes ${1:-2} "${audio[@]}" | grep -vE '"start"|УПРАВ|Перейд'
python runs/sheet.py
