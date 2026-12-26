#!/bin/bash
# until.sh [попыток] : загружать сохранение и пускать бота, пока он не дойдёт до конца маршрута
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
for i in $(seq 1 ${1:-5}); do
  python reload.py || exit 1
  out=$(bash go.sh ${MIN:-4})
  end=$(echo "$out" | grep route_end); echo "попытка $i: $(echo "$out" | tail -1) $end"
  echo "$end" | grep -q '"done": true' && exit 0
done
exit 2
