# ScienceViz · газ в 3D и космологические прогоны

Состояние на **11 декабря 2026 года**. Репозиторий [qzzkq/scienceviz](https://github.com/qzzkq/scienceviz).

## Что готово

| Задача | Что сделано | Ревью |
|---|---|---|
| [QZZ-25](https://linear.app/qzzkq/issue/QZZ-25) | Шаг 3D-газа на одном CPU на периодической `Grid3D`. Схема HLL–MUSCL–SSP-RK2, полная энергия и энтропия для адиабатического газа, хаббловское трение и адиабатическое охлаждение при заданных масштабных факторах. | [PR №5](https://github.com/qzzkq/scienceviz/pull/5) готов к ревью. Ветка `qzz-25-3d-gas` → `main`. |
| [QZZ-29](https://linear.app/qzzkq/issue/QZZ-29) | Фон плоской ΛCDM с аналитическим `a(t)`, периодический решатель Пуассона через FFTW и главный цикл «полукик — газ — полукик». Есть исполняемый файл `scienceviz_sim3d`, снимки плотности и лог массы на каждом шаге. | [PR №6](https://github.com/qzzkq/scienceviz/pull/6) в черновике. Ветка `qzz-29-3d-gravity` → `qzz-25-3d-gas`. |

На обоих PR зелёные **4/4 проверки GitHub CI**. В Linear обе задачи в **In Progress**.

Шаг газа сверили с C++-решателем 1D на периодической трубе Сода вдоль x, y и z. Максимальное расхождение плотности — `2,8×10⁻⁷`. Отдельный шаг с расширением сверили с Python на неоднородной сетке 8×7×6. Максимальное расхождение плотности — `6,0×10⁻⁸`.

## Прогоны

Адиабатический газ, сторона области 25 Мпк/h, зерно 42, от `a = 0.02` до `a = 1`. Снимки сохранены при `a = 0.1, 0.25, 0.5, 1.0`.

| Сетка | Результат | Файлы |
|---|---|---|
| **32³** | C++ и Python получили одинаковые начальные поля `float32` и сделали по 396 шагов. Максимальный дрейф массы C++ — `7,03×10⁻⁹`. Максимальное относительное расхождение спектральной мощности с Python — `1,54×10⁻⁷` по трём первым оболочкам и всем четырём снимкам. | [Начальные поля и снимки](https://github.com/qzzkq/scienceviz/tree/qzz-29-3d-gravity/runs/qzz29-32) · [Сверка с Python](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-32/comparison.csv) · [Лог массы](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-32/cpp/mass.csv) |
| **64³** | C++ дошёл до `a = 1` за 459 шагов. На Apple M1 расчёт занял **66,87 с** при пиковом RSS **61,92 МиБ**. Максимальный дрейф массы — `8,47×10⁻⁹`. | [Замер](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-64/benchmark.json) · [Лог массы](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-64/mass.csv) |

## Как повторить 32³

Из корня репозитория. Для C++ нужен FFTW3 двойной точности (`brew install fftw` на macOS или `libfftw3-dev` на Debian/Ubuntu). Для сверки нужны Python-зависимости из `requirements-prototype.txt`.

```bash
git fetch origin
git switch qzz-29-3d-gravity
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

- **Ревью.** Сначала PR №5. PR №6 основан на его ветке и содержит космологический цикл, гравитацию и результаты прогонов.
- **MPI.** Интеграция обмена гало с 3D-шагом и сверка на 1, 2 и 3 процессах идут по [QZZ-26](https://linear.app/qzzkq/issue/QZZ-26).
- **256³.** Полный прогон отложен. Оценка пикового RSS — **3,49 ГиБ**, при замере macOS показывала около **3,04 ГиБ** доступной памяти. [Расчёт памяти](https://github.com/qzzkq/scienceviz/blob/qzz-29-3d-gravity/runs/qzz29-64/memory-estimate.json)
