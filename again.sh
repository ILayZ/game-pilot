#!/bin/bash
# again.sh : перезагрузить сохранение и дать боту дойти до конца показанного маршрута
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
python reload.py && bash go.sh ${1:-3} | tail -${2:-7}
