# ScienceViz · газ в 3D и космологические прогоны

**13 декабря 2026 года, ветка `physics`.** Однопроцессный расчёт 256³ дошёл от a = 0,02 до 1 за 450 шагов. Время — 1 ч 28 мин, пиковая память — 3,49 ГиБ, максимальный относительный дрейф массы — 4,84 × 10⁻¹⁰. Сторона куба 256 Мпк/h, размер ячейки 1 Мпк/h. [Параметры, история массы и спектры](runs/qzz29-256/README.md)

![Рендер плотности газа на сетке 256³ при a = 1](runs/qzz29-256/frame.png)

## Быстрый запуск

В корне ветки `physics`, с компилятором C++17, CMake и FFTW3:

```bash
cmake -S . -B build-cosmo -DCMAKE_BUILD_TYPE=Release -DSCIENCEVIZ_BUILD_SIM3D=ON
cmake --build build-cosmo --parallel
build-cosmo/scienceviz_sim3d runs/qzz29-32/initial out/demo32 25 0.3175 0.02 0.1 0.25 0.5 1
build-cosmo/scienceviz --bin out/demo32/density_004.f32 --out out/demo32/frame.png
```

Используйте новый каталог вывода для каждого расчёта. Команды запускают короткий пример 32³ с сохранёнными начальными полями. Для просмотра готового снимка достаточно открыть PNG выше.

## Что проверено

- **Газ и расширение.** Схема HLL–MUSCL–SSP-RK2 прошла тесты трубы Сода вдоль трёх осей. На RTX 4050 и CPU пять снимков плотности и журнал массы совпали за 396 шагов на 32³. [Сверка и время газового шага](runs/qzz37/README.md)
- **MPI.** На одной машине результаты на 1, 2 и 3 рангах совпали с последовательной сборкой. Есть перезапуск из контрольной точки, распределённый CG и двухсеточный решатель. [Физический отчёт](runs/qzz36/README.md) · [Сравнение решателей](runs/mpi-nodes/README.md)
- **Внешнее сравнение.** Измерены спектры газа и CAMELS при z = 0, воспроизведены прогоны старого Barnes–Hut и Particle-Mesh. [График и условия сравнения](runs/qzz40/README.md)

## Прогоны

Адиабатический газ, сторона области 25 Мпк/h, зерно 42, от `a = 0.02` до `a = 1`. Снимки сохранены при `a = 0.1, 0.25, 0.5, 1.0`.

| Сетка | Результат | Файлы |
|---|---|---|
| **32³** | C++ и Python получили одинаковые начальные поля `float32` и сделали по 396 шагов. Максимальный дрейф массы C++ — `7,03×10⁻⁹`. Максимальное относительное расхождение спектральной мощности с Python — `1,54×10⁻⁷` по трём первым оболочкам и всем четырём снимкам. | [Начальные поля и снимки](https://github.com/qzzkq/scienceviz/tree/qzz-29-3d-gravity/runs/qzz29-32) · [Сверка с Python](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-32/comparison.csv) · [Лог массы](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-32/cpp/mass.csv) |
| **64³** | C++ дошёл до `a = 1` за 459 шагов. На Apple M1 расчёт занял **66,87 с** при пиковом RSS **61,92 МиБ**. Максимальный дрейф массы — `8,47×10⁻⁹`. | [Замер](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-64/benchmark.json) · [Лог массы](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-64/mass.csv) |

## Как сверить 32³ с Python

Из корня репозитория. Для C++ нужен FFTW3 двойной точности (`brew install fftw` на macOS или `libfftw3-dev` на Debian/Ubuntu). Для сверки нужны Python-зависимости из `requirements-prototype.txt`.

```bash
git fetch origin
git switch physics
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-prototype.txt
cmake -S . -B build-cosmo -DCMAKE_BUILD_TYPE=Release \
  -DSCIENCEVIZ_BUILD_SIM3D=ON -DPython3_EXECUTABLE="$PWD/.venv/bin/python"
cmake --build build-cosmo --parallel
ctest --test-dir build-cosmo --output-on-failure
.venv/bin/python prototype/compare_sim3d.py \
  --solver build-cosmo/scienceviz_sim3d --out out/qzz29-32-repeat
```

Для кадра из уже сохранённого C++-снимка соберите `scienceviz` и запустите
`build-cosmo/scienceviz --bin runs/qzz29-32/cpp/density_004.f32 --out frame.png`.
Это плотность при `a = 1`. Файлы `.f32` содержат плотность без гало в порядке
`[z,y,x]`. Архивы `.npz` содержат те же серии в порядке `[x,y,z]` для Python-адаптера рендера.

## Что осталось

Команде предстоит согласовать точность штатных полей для слабых возмущений и параметры финального показа. Для выбора распределённого решателя нужны выделенные физические узлы и замеры межузловых обменов. [Текущие задачи и ответственные](TASKS.md) · [Инструкция для трёх узлов](runs/mpi-nodes/README.md)
