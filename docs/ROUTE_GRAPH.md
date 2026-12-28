# GP-11: граф маршрута (формат v1)

Первая часть GP-11: проверка формата без управления игрой. Старый маршрут
`route.json` + `NNNN.jpg` загружается как раньше. Если в папке есть
`graph.json`, линейный проигрыватель откажется работать, чтобы не проиграть
случайно только часть графа. Включение графа в проигрыватель — второй PR.

Сначала запишите каждый направленный отрезок обычным `teach.py` в отдельную
папку. Начало и конец отрезка должны быть осмысленными кадрами у развилки,
в одной и той же точке для всех примыкающих отрезков (курс может различаться).
Не публикуйте кадры и маршруты. Пример структуры, только имена:

```text
routes/branch-demo/
  graph.json
  segments/
    primary/route.json, 0000.jpg, 0001.jpg, ...
    detour/route.json, ...
    breaker/route.json, ...
    retreat/route.json, ...
    return/route.json, ...
    finish/route.json, ...
```

Пример схемы (условные времена, не результаты игры):

```json
{
  "version": 1,
  "start": "junction",
  "finish": "exit",
  "required_goals": ["breaker_1"],
  "anchors": [
    {"id": "junction", "safe_wait": false},
    {"id": "before_breaker", "safe_wait": false},
    {"id": "after_breaker", "safe_wait": false},
    {"id": "shelter", "safe_wait": true},
    {"id": "exit", "safe_wait": false}
  ],
  "edges": [
    {"id":"primary","source":"junction","target":"before_breaker","segment":"segments/primary","seconds":5,"risk":0.2,"confidence":0.9,"requires":[],"mode":"travel"},
    {"id":"detour","source":"junction","target":"before_breaker","segment":"segments/detour","seconds":9,"risk":0.1,"confidence":0.8,"requires":[],"mode":"travel"},
    {"id":"breaker","source":"before_breaker","target":"after_breaker","segment":"segments/breaker","seconds":2,"risk":0.1,"confidence":0.9,"requires":[],"mode":"travel","confirms":{"goal":"breaker_1","node":1}},
    {"id":"retreat","source":"junction","target":"shelter","segment":"segments/retreat","seconds":3,"risk":0.1,"confidence":0.9,"requires":[],"mode":"escape"},
    {"id":"return","source":"shelter","target":"junction","segment":"segments/return","seconds":3,"risk":0.1,"confidence":0.9,"requires":[],"mode":"travel"},
    {"id":"finish","source":"after_breaker","target":"exit","segment":"segments/finish","seconds":4,"risk":0.1,"confidence":0.9,"requires":["breaker_1"],"mode":"travel"}
  ]
}
```

`python -m bot.route_graph routes/branch-demo` проверяет файл, пути,
все кадры и достижимость финиша с обязательными целями в заданном порядке.
Папка отрезка содержит не менее двух узлов. Один отрезок — одно ребро;
обратный путь надо записать отдельно. `seconds` — положительная оценка
времени до 3600 с, `risk` — [0,1], `confidence` — (0,1].
Из конца каждого отхода должен вести записанный путь до финиша с уже подтверждёнными
целями, иначе граф не загрузится: бот остался бы в тупике.
`safe_wait` — только отмеченное владельцем место ожидания, не гарантия
от врага. `mode: escape` — отдельный путь отхода, не часть обычного пути.
`requires` — уже подтверждённые цели; `confirms` указывает единственное
ребро и индекс нажатия E для каждой обязательной цели. В v1 другие E
в сегменте не допускаются: нельзя молча обойти или объявить их выполненными.
Само нажатие или конец ребра подтверждением не являются.
Граф проверяет геометрию ссылок и порядок, но не семантику реального кадра
или проходимость. Сходство видов на развилке проверит проигрыватель перед
переключением; до второй части проигрывание графа не разрешено.
