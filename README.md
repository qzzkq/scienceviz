# scienceviz

## Что можно запустить сейчас

Сборка и проверки C++ из корня репозитория:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure
./build/scienceviz_sim1d examples/sod.cfg
./build/scienceviz --size 64 --out build/synthetic.png
```

Ожидаемые результаты: тесты проходят, 1D-расчёт пишет `examples/sod.csv` и
`examples/sod.chk`, рендер пишет `build/synthetic.png` размером 1280×720.
Для Python-прототипа нужны отдельные библиотеки:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-prototype.txt
.venv/bin/python prototype/test_prototype.py
.venv/bin/python prototype/render_snapshot.py --size 16 --out build/prototype-frame.png
```

На Windows используйте `.venv\Scripts\python.exe` и `build\Debug\scienceviz.exe`
при сборке Visual Studio. Для короткого видео дополнительно нужен FFmpeg с
кодировщиком `libx264`; команды приведены ниже.

**Текущая граница:** C++ считает 1D-газовую ударную трубу, а космологический
3D-расчёт работает в Python. Рендер принимает его снимки через Python-адаптер.
Единого C++-расчёта 3D с гравитацией, MPI и GPU пока нет. Файлы 1D-расчёта —
CSV и контрольная точка; формат будущих распределённых 3D-снимков ещё не
реализован.

## Газ в 1D

C++-расчёт читает конфигурацию в формате `ключ=значение`. Из корня репозитория:

```bash
cmake -S . -B build
cmake --build build
./build/scienceviz_sim1d examples/sod.cfg
ctest --test-dir build --output-on-failure
```

Команда создаёт `examples/sod.csv` (состояние ячеек), `examples/sod.chk`
(контрольную точку) и промежуточные CSV через каждые 50 шагов. Пример считает
ударную трубу Сода: поток HLL, реконструкция MC, шаг SSP-RK2. `order=1`
включает первый порядок. В `gas` допустимы `adiabatic`, `isothermal`, `dust`;
в `boundary` — `outflow`, `periodic`; в `initial` — `sod`, `iso`, `sine`.
Для продолжения укажите `restart=examples/sod.chk` и увеличьте `end_time`.
Ошибки конфигурации и несовместимые контрольные точки дают ненулевой код выхода.

CSV содержит центр ячейки, плотность, импульс, полную энергию и давление.
Контрольная точка хранит консервативные величины, время, номер шага и параметры
схемы. В этом 1D-расчёте пока нет расширения Вселенной и гравитации. Тест
`sim1d_reference` сверяет газ с `prototype/hydro1d.py` на одинаковых начальных
данных.

Офлайн-рендер куба плотности. Синтетическое поле, проход лучей, кадр PNG.

```bash
cmake -S . -B build
cmake --build build
./build/scienceviz --size 64 --out frame.png
ctest --test-dir build --output-on-failure
```

На Windows исполняемый файл — `build/scienceviz.exe`.

Куб пишется и читается как `cube.f32` (`--dump` / `--bin`). Один эталонный куб float32 — `--npy`. Откуда брать CAMELS и Quijote: [data/README.md](data/README.md).

## От Python-расчёта к кадру

Для расчёта нужны Python, NumPy версии 2 или выше, SciPy и Matplotlib. Сначала соберите C++-код командами выше. Затем из корня репозитория:

```bash
python3 prototype/render_snapshot.py --size 16 --out prototype/output/frame.png
```

Команда считает адиабатический газ в Python, передаёт плотность в C++-сетку с периодическим гало и рендерит её. Вместо нового расчёта можно загрузить ранее сохранённый архив прототипа:

```bash
python3 prototype/render_snapshot.py --snapshot prototype/output/web3d_64.npz --out prototype/output/frame.png
```

`--matter` выбирает `adiabatic`, `isothermal`, `dust` или `dm`; `--a` — момент снимка: `0.1`, `0.25`, `0.5` или `1.0`. `--dump prototype/output/cube.f32` дополнительно сохраняет куб для рендера. В Python плотность индексируется как `[x,y,z]`, при передаче в C++ оси переставляются так, чтобы x был самым быстрым индексом. Для передачи используется float32.

Для этого пути 3D-расчёт с гравитацией выполняется в Python. В C++ одномерный
решатель считает газ, а отдельный MPI-пример проверяет обмен гало на задаче
трёхмерной диффузии. Передаточная функция рендера настроена на синтетические данные.

`ctest --test-dir build --output-on-failure` проверяет также передачу снимка через сетку и рендер, если при конфигурации CMake найден Python с NumPy.

## Пролёт камеры и переход между снимками

Для видео нужны Python с NumPy и FFmpeg с кодировщиком `libx264`. Перед запуском
пересоберите рендер из корня репозитория и проверьте, что FFmpeg доступен:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ffmpeg -version
```

Если FFmpeg находится вне `PATH`, добавьте к команде рендера `--ffmpeg` с
полным путём к программе, например `--ffmpeg "C:/tools/ffmpeg/bin/ffmpeg.exe"`.
Для сборки Visual Studio укажите `--renderer build/Release/scienceviz.exe`.

В JSON-файле `eyes` задаёт точки сплайна Катмулла–Рома, `target` — общую точку взгляда.
Координаты куба идут от 0 до 1. Для одного PNG можно передать `--eye x,y,z`
и `--target x,y,z` напрямую в `scienceviz`.
Для архива плотности линейно смешиваются между соседними снимками с равномерным шагом по масштабному фактору.
`--matter` выбирает поле, `--frames` и `--fps` — число кадров и частоту.

Для проверки создайте снимки 16³ и соберите короткий ролик. Расчёт выполняет
линейную проверку и может занять несколько минут. Для него нужны SciPy и
Matplotlib. Архивы снимков создаются локально и не входят в репозиторий.

```bash
python prototype/web3d.py run 16 25
python prototype/render_video.py --snapshot prototype/output/web3d_16.npz --camera examples/final-flythrough.json --frames 24 --fps 24 --out build/flythrough-preview.mp4
```

Если у вас уже есть куб CAMELS, его можно передать напрямую через `--npy`.
[Подготовка куба CAMELS](data/README.md).

Траектория `examples/final-flythrough.json` начинается с общего плана, затем
камера приближается и отходит. При 240 кадрах и 24 fps пролёт занимает 10 секунд.
Подставьте путь к имеющемуся архиву 64³ или создайте его первым вызовом.

```bash
python prototype/web3d.py run 64 64
python prototype/render_video.py --snapshot prototype/output/web3d_64.npz --camera examples/final-flythrough.json --frames 240 --fps 24 --out build/final-flythrough.mp4
```

Если CMake находит OpenMP, рендер параллелит строки кадра. Число потоков можно
задать переменной окружения `OMP_NUM_THREADS`. Для контрольного замера используйте
одинаковый куб, камеру и разрешение с одним и несколькими потоками.

## Графики замеров MPI

Сборка MPI, проверка обмена гало и получение CSV через `scripts/benchmark_diffusion.py` описаны в [инструкции по диффузии](docs/mpi.md).

```bash
python prototype/plot_timings.py out/mpi-benchmark/timings-phases.csv --out build/mpi-timings.png
```

Скрипту нужен Matplotlib и CSV с колонками `processes,phase,elapsed_ms`.
Одна строка — время одной фазы в миллисекундах. Для повторов используется медиана.
Фаза `total` содержит измеренное полное время, включая запуск на одном процессе.
Ускорение считается как `T(1) / T(p)` по `total`. Времена отдельных фаз
могут относиться к разным рангам MPI, поэтому на графике они показаны отдельными линиями.

## src/core

Библиотека `svcore` содержит одномерный решатель газа и сетку.
`svcore::Grid3D` — локальный блок `nx*ny*nz` своих ячеек плюс гало толщиной 1
или 2. На каждое поле (`rho`, `mom_x`, `mom_y`, `mom_z`, `phi`) свой плоский
массив `float`.

Индекс x самый быстрый, как в `Volume`, поэтому плоскость `z = const` лежит в
памяти одним куском, а слой гало по z — тоже: при декомпозиции слоями по z его
можно отдать в `MPI_Sendrecv` как есть (`z_send_lo`, `z_send_hi`, `z_recv_lo`,
`z_recv_hi`, `z_slab_count`). Свои ячейки это `[0, n)`, гало адресуется теми же
функциями индексами от `-halo` до `n + halo`; проверить попадание —
`contains_own` и `contains_with_halo`. Для одного процесса гало заполняется
периодически: `fill_halo_periodic`.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build
ctest --test-dir build --output-on-failure   # scienceviz_tests и svcore_tests
ctest --test-dir build -R svcore --output-on-failure   # только ядро
```
