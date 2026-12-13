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
