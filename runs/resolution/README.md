# Проверка точности и времени шага

## Рост слабых возмущений

В тесте пыли 32³ от a=0,02 до 0,25 сравниваем рост мощности с линейной
теорией. В единственном диапазоне ниже 0,1 частоты Найквиста участвуют
18 мод. По отношению P/Pтеория ошибка [float](float-growth.csv) равна
2,098%, [double](double-growth.csv) — 0,326%. Порог 1% пройден в double.
Вход и выход теста имеют точность float32 в обоих случаях.

## Время полного шага на одном узле

Core i5-12450H, четыре потока OpenMP, RTX 4050, Release, поля float32.
CPU использует FFTW, GPU — cuFFT и газовый шаг CUDA. Обмен с GPU включён.
Выбор шага, гравитационные полушаги и гало остаются на CPU. Приведена
медиана трёх шагов после одного прогрева, без вывода снимков и создания
планов FFT. [Измерения](study.csv) включают амплитуды обеих мод и дрейф
массы. Эти величины совпали для CPU и GPU на каждой сетке.

| Сетка | CPU, с | GPU, с | Ускорение |
|---|---:|---:|---:|
| 64³ | 0,108 | 0,075 | 1,44× |
| 128³ | 0,886 | 0,603 | 1,47× |
| 256³ | 7,477 | 4,901 | 1,53× |

## Сходимость амплитуд

В кубе со стороной 64 Мпк/h задаём в центрах ячеек плотность
1 + 0,05 cos θ + 0,01 sin 2θ, где θ = 2π(x + 2y + z)/64.
Скорость нулевая, давление равно 0,01ρ. Четыре одинаковых для всех
сеток интервала Δa = 0,0008 ведут от a = 0,1 до 0,1032.
В [отдельном расчёте double](convergence.csv) без OpenMP измеряем
проекции конечного контраста плотности на те же две моды.

| Мода | Разность 64³ и 128³ по модулю | Разность 128³ и 256³ по модулю | log₂ отношения разностей |
|---|---:|---:|---:|
| cos θ | 2,799·10⁻⁸ | 3,056·10⁻⁹ | 3,20 |
| sin 2θ | 7,420·10⁻⁸ | 8,771·10⁻⁹ | 3,08 |

Обе амплитуды сближаются. По двум проекциям за четыре шага нельзя установить
порядок точности всей схемы или оценить ошибку на поздних нелинейных стадиях.

## MPI

Три локальных процесса, 32³ → 16³ → 8³ → 4³, 42 шага. Максимальная
[относительная невязка](poisson.csv) V-цикла составила 7,51·10⁻⁹
при пороге 10⁻⁸. [Среднеквадратичное отличие плотности от FFTW](field-errors.csv)
равно 1,51·10⁻⁸. [Медианы времени](summary.csv) составили 0,55 с для FFTW,
0,82 с для CG и 0,84 с для multigrid. Грубые сетки обрабатывает процесс 0.
Масштабирование на разных машинах здесь не измерялось.

## Воспроизведение из корня проекта

Нужны FFTW, MPI, CUDA, NumPy, SciPy и Matplotlib. Архитектуру CUDA и номера
ядер в taskset подберите под машину.

```bash
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DSCIENCEVIZ_BUILD_SIM3D=ON \
  -DSV_ENABLE_MPI=ON -DSV_HYDRO_OPENMP=ON -DSV_CUDA_GAS=ON -DSV_CUFFT=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake -S . -B build-double -DCMAKE_BUILD_TYPE=Release -DSCIENCEVIZ_BUILD_SIM3D=ON \
  -DSV_ENABLE_MPI=ON -DSV_DOUBLE_GRID=ON
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
for b in build-gpu build-double; do
  cmake --build "$b" -j4
  ctest --test-dir "$b" --output-on-failure
done
python3 prototype/gravity_reference.py out/weak.npz
# Контроль float ожидаемо возвращает код 1 при превышении порога.
python3 prototype/check_cpp_growth.py out/weak.npz build-gpu/ch1_dust_growth
python3 prototype/check_cpp_growth.py out/weak.npz build-double/ch1_dust_growth
for n in 64 128 256; do
  for mode in cpu gpu; do
    OMP_PLACES=cores OMP_PROC_BIND=true taskset -c 0,2,4,6 build-gpu/resolution_study "$n" "$mode"
  done
  build-double/resolution_study "$n" cpu
done
MPIEXEC=mpiexec.hydra bash runs/mpi-nodes/benchmark.sh build-gpu out/mg --local
```

## Длительная серия с одним случайным полем

Требуются зависимости из `requirements-prototype.txt`. Команды используют
сборки из раздела выше. Для CPU уберите `--gpu`. У каждой сборки должен
быть свой каталог результатов.

```bash
python3 prototype/resolution_series.py build-gpu/scienceviz_sim3d out/matched --gpu
python3 prototype/resolution_report.py out/matched out/matched-report
python3 prototype/test_resolution_series.py build-double/scienceviz_sim3d
```

Первая команда считает 64³, 128³ и 256³ с a = 0,02 до 1. Для быстрой
проверки добавьте `--sizes 8 16 32 --epochs 0.025 0.03` и смените каталог.
Повторный запуск проверяет контрольные суммы и пропускает готовые сетки.
Если расчёт остановился, он сохранит незавершённый каталог и пересчитает
только незавершённые сетки с начальной эпохи.

Вторая команда создаёт таблицы спектров и баланса массы, графики и
автономный просмотрщик `out/matched-report/index.html`. Откройте его
в браузере для сравнения трёх проекций в пяти эпохах. Ключ `--partial`
позволяет анализировать первые две готовые сетки до окончания третьей.

Начальные условия для адиабатического газа используют T₀ = 100 K,
зерно 42 и куб 256 Мпк/h. Коэффициенты плотности генерируются один раз
по правилу для базовой сетки N₀ = 64 и воспроизводятся детерминированно.
При переходе на N ячеек вдоль оси они умножаются на (N/N₀)³ для
нормировки БПФ и на exp[iπ(mₓ+mᵧ+m_z)(1/N−1/N₀)] для центров ячеек.
Скорости восстанавливаются по линейной теории из этих же мод. Дополнительные
короткие волны на мелких сетках изначально отсутствуют. Это отдельный
эксперимент от [полного спектра 256³](../qzz29-256/README.md).

В анализ входят все моды с 0 < |m| < N₀/2. Вес равен двум для положительной
третьей компоненты индекса rFFT и единице в плоскости m_z = 0. В каждой
оболочке сравниваем P = L³⟨|δₖ|²⟩ и нормированный взаимный спектр
Re⟨δ₁δ₂*⟩ / √(⟨|δ₁|²⟩⟨|δ₂|²⟩). Единичное отношение мощностей само по
себе не гарантирует совпадения фаз.

Для сравнения точности и вычислительных устройств на одном входе:

```bash
build-gpu/scienceviz_sim3d out/matched/64/initial out/cpu64 256 0.3175 0.02 0.1 0.25 0.5 1
build-double/scienceviz_sim3d out/matched/64/initial out/double64 256 0.3175 0.02 0.1 0.25 0.5 1
python3 prototype/compare_trajectories.py out/matched/64/result out/cpu64 64
python3 prototype/compare_trajectories.py out/cpu64 out/double64 64
```

[Результаты длительной серии до a = 1](matched/README.md)
