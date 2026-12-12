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

В C++ доступны 1D-газовая ударная труба и последовательный космологический
3D-расчёт с FFTW. Python-прототип служит эталоном для сверки. Оба расчёта
пишут снимки плотности, которые можно открыть в рендере.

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

## Шаг газа в 3D

`svcore::Hydro3D` продвигает газ на периодической `Grid3D` на одном процессе.
Схема использует поток HLL, ограничитель MC и шаг SSP-RK2. Плотность, импульс,
энергия и энтропия хранятся в `float`, промежуточные расчёты идут в `double`.
Для расширения вызывающий код передаёт `a` в начале, середине и конце шага.
`timestep()` учитывает условие Куранта и заданное `H`.

```bash
ctest --test-dir build -R hydro3d -V
```

`hydro3d_tests` сверяет периодическую трубу Сода с C++-решателем 1D вдоль
каждой оси и проверяет однородное расширение. При конфигурации с Python,
NumPy и SciPy также подключается `hydro3d_reference`, сверка шага с Python
на неоднородном блоке при расширении и нулевой гравитации.

## Космологический прогон 32³ на CPU

Для сборки нужен FFTW3 двойной точности (`brew install fftw` на macOS
или пакет `libfftw3-dev` на Debian/Ubuntu). Установите Python-зависимости из
`requirements-prototype.txt` в `.venv` и выполните из корня репозитория.

```bash
cmake -S . -B build-cosmo -DCMAKE_BUILD_TYPE=Release -DSCIENCEVIZ_BUILD_SIM3D=ON
cmake --build build-cosmo --parallel
.venv/bin/python prototype/compare_sim3d.py \
  --solver build-cosmo/scienceviz_sim3d --out out/qzz29-32
```

Скрипт генерирует общие начальные поля для куба со стороной 25 Мпк/h при
`a = 0.02`, зерно 42 и температура 100 К. Симулятор использует точное
`a(t)` плоской ΛCDM, дискретный периодический Пуассон через FFTW и два
полукика вокруг газового шага. Снимки пишутся при `a = 0.1, 0.25, 0.5, 1.0`.
Для повторного прогона укажите новый каталог вывода.

- `initial/*.f32` — общие начальные поля. `run.json` содержит параметры,
  контрольные суммы входов и прямую команду C++.
- `cpp/density_*.f32` — снимки C++ в формате `SVZCUBE1`, без гало, в порядке
  `[z,y,x]`. Первый снимок содержит начальную плотность. Рендер читает этот
  формат через `scienceviz --bin`.
- `cpp_snapshots.npz` и `python_snapshots.npz` — серии в порядке `[x,y,z]`
  для Python-адаптера рендера.
- `cpp/mass.csv` — масса на каждом шаге и соответствие файлов масштабным
  факторам. `comparison.csv` содержит массу, ошибку по плотности и
  `P(k)/P_linear(k)` в трёх первых спектральных оболочках.

Контрольный прогон 32³ с начальными полями, снимками и логами сохранён в
[`runs/qzz29-32`](runs/qzz29-32). Поле `git_head` в его манифесте указывает
на базовый коммит рабочей копии в момент запуска.

## Офлайн-рендер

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

Для этого пути 3D-расчёт выполняется в Python. C++-ядро уже умеет считать газ
в 1D; 3D-эволюция, гравитация и MPI в нём пока не реализованы. Передаточная
функция рендера пока настроена на синтетические данные.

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

```bash
python prototype/plot_timings.py build/mpi-timings.csv --out build/mpi-timings.png
```

Скрипту нужен Matplotlib и CSV с колонками `processes,phase,elapsed_ms`.
Одна строка — время одной фазы в миллисекундах. Для повторов используется медиана.
Фаза `total` содержит измеренное полное время, включая запуск на одном процессе.
Ускорение считается как `T(1) / T(p)` по `total`. Времена отдельных фаз
могут относиться к разным рангам MPI, поэтому на графике они показаны отдельными линиями.

## src/core

Ядро симулятора находится в библиотеке `svcore`. Сетка
`svcore::Grid3D` — локальный блок `nx*ny*nz` своих ячеек плюс гало толщиной 1
или 2. На каждое поле (`rho`, `mom_x`, `mom_y`, `mom_z`, `phi`, `energy`,
`entropy`) выделяется свой плоский массив `float`.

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
ctest --test-dir build --output-on-failure
ctest --test-dir build -R 'svcore|hydro3d' --output-on-failure
```

### Космологический прогон с MPI и FFTW

Соберите с флагами `-DSV_ENABLE_MPI=ON -DSCIENCEVIZ_BUILD_SIM3D=ON`.
Исполняемый файл принимает те же шесть начальных полей и параметры, что
и последовательный scienceviz_sim3d. Например, для куба со стороной 25 Мпк/h:

```bash
mpiexec -n 3 build/scienceviz_mpi_sim3d initial results-mpi 25 0.3175 0.02 0.1 0.25 0.5 1
```

Выберите новый каталог для результата. Ранг 0 читает исходный куб, распределяет
поля слоями вдоль z, собирает плотность для периодического решателя Пуассона
FFTW и возвращает потенциал на каждый ранг. Ранг 0 также записывает журнал
массы и снимки. Число рангов должно оставлять минимум две собственные плоскости
на ранг. Память ранга 0 должна вмещать глобальный куб и рабочие массивы FFTW.

Для записи общего файла HDF5 каждым рангом включите `-DSV_MPI_HDF5=ON`
в сборке MPI-решателя с parallel HDF5, собранной под тот же MPI.
Добавьте `--hdf5` после списка эпох. Корневой атрибут `a` хранит
масштабный фактор, набор `density` — собственные ячейки float32 в порядке
z, y, x. Имя готового файла появляется после коллективного закрытия.
Для рендера используйте Python с h5py и NumPy:

```bash
python3 prototype/render_hdf_snapshot.py results-mpi/density_004.h5 build/scienceviz frame.png
```

Для итерационного периодического Пуассона добавьте флаг `--cg` в конце
команды MPI-решателя. Метод сопряжённых градиентов обменивает соседние
плоскости вдоль z. FFTW на ранге 0 служит контрольным режимом.
Файл `poisson.csv` содержит число итераций и относительную рекуррентную
невязку до записи потенциала в float32 для начального решения и каждого шага.
