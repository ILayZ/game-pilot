#!/bin/bash
# sweep.sh УЗЕЛ СЕКУНДА... : бот пробует выходить от узла в разное время; кто дальше прошёл
cd "$(dirname "$0")"; export PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1
node=$1; shift
for t in "$@"; do
  python runs/after.py $node $t >/dev/null; python reload.py >/dev/null || { echo "загрузка не удалась"; exit 1; }
  end=$(bash go.sh 6 | grep -E "route_end|runs"); echo "выход $t: $end"
  echo "$end" | grep -q '"done": true' && exit 0
done
exit 2
