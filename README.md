# PandaPickCube · Практика №2

В задаче PandaPickCube манипулятор Franka Panda захватывает куб и переносит его к заданной цели. В практике сравнивались базовое обучение PPO, сокращение числа итераций и три изменения весов функции награды.

## Результаты

SR измерен на 10 эпизодах с seed 42–51. Эпизод засчитывался, если конечное расстояние от куба до цели было строго меньше 0,05 м. Для обучения использовались 4096 параллельных сред в Google Colab с GPU T4. Инференс выполнялся в локальном Docker на CPU Apple Silicon.

| Эксперимент | Изменение | Последний `Training/mean_reward` | SR | Время обучения |
|---|---|---:|---:|---:|
| [baseline](logs/baseline/) | Стандартные веса, 1001 итерация | 1360,79 (1000) | 10/10 | 2057 с |
| [max_iters_500](logs/max_iters_500/) | `MAX_ITERS = 500` | 683,27 (497) | 0/10 | 923 с |
| [box_target_strong](logs/box_target_strong/) | `env_cfg.reward_config.scales.box_target = 40.0` | 2615,80 (1000) | 9/10 | 1919 с |
| [qpos_strong](logs/qpos_strong/) | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | 4532,32 (998) | 0/10 | 1632 с |
| [box_target_4](logs/box_target_4/) | `env_cfg.reward_config.scales.box_target = 4.0` | 961,75 (1000) | 9/10 | 2007 с |

SR сравнивает выполнение одной задачи в одинаковых условиях. При изменении весов награды разница `mean_reward` отражает также изменение шкалы оценки.

Подробности экспериментов, гипотеза и выводы. [Отчёт практики](practice_results/baseline.md) · [Сравнительный график TensorBoard](practice_results/mean_reward_comparison.png)

В каждой папке `logs/<эксперимент>/` лежат финальный чекпоинт, конфигурация PPO, события TensorBoard, `inference_results.txt` и `inference.mp4`.

## Воспроизведение

Для Colab доступны [пять ноутбуков](notebooks/). Три ноутбука с изменением награды перенесены из локальных экспортов. `baseline.ipynb` и `max_iters_500.ipynb` восстановлены по сохранённой конфигурации и коду курса. Вес награды задаётся в ячейке обучения перед созданием среды.

Для локального запуска откройте Docker Desktop на macOS или Docker Engine на Linux и из корня репозитория запустите учебный скрипт.

```bash
./scripts/run_container.sh --cpu
```

noVNC открывается на Docker-хосте по адресу `http://127.0.0.1:6080/vnc.html`. В Docker Desktop порт опубликован только на IPv4 loopback хоста. Для этой изоляции используйте Docker Engine 28.0 или новее. В Linux с `--network host` websockify слушает непосредственно `127.0.0.1:6080`. x11vnc принимает только локальные соединения и обслуживает websockify без пароля. Для удалённого Docker-хоста можно пробросить noVNC через SSH.

```bash
ssh -N -L 127.0.0.1:6080:127.0.0.1:6080 пользователь@хост
```

Для контейнера Practice_2, созданного до изменения сетевых настроек, однократно запустите `./scripts/run_container.sh --cpu --restart`. Скрипт пересоздаст контейнер с новыми настройками. Если порты на хосте заняты другим учебным контейнером, сначала освободите их.

Скрипт открывает оболочку в `/workspace`. В CPU-образе закреплены PyTorch 2.6.0 CPU, JAX 0.6.2, `playground` 0.1.0, MuJoCo 3.5.0 и RSL-RL 6.1.0. В ноутбуках Colab для GPU закреплены `playground` 0.2.0 и MuJoCo 4.0.1. При первом создании PandaPickCube пакет загружает модели MuJoCo Menagerie. [Конфигурация CPU-образа](environment/Dockerfile.cpu)

В открывшейся оболочке можно воспроизвести десять эпизодов baseline. Запуск с `--record` сохраняет результат в отдельный MP4 рядом с опубликованной записью.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2
export XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
taskset -c 0-3 python3 inference.py --checkpoint logs/baseline/model_1000.pt \
  --device cpu --seed 42 --episodes 10 --record logs/baseline/inference_replay.mp4
```

Используйте `taskset -c 0-3` на Linux-среде с доступными ядрами 0–3. Команда `python3 inference.py` также работает без привязки к этим ядрам. Для `max_iters_500` укажите `model_499.pt`. Для остальных вариантов используйте соответствующий `model_1000.pt` и один из флагов `--box-target-weight 40.0`, `--robot-target-qpos-weight 30.0` или `--box-target-weight 4.0`. Укажите отдельный выходной путь для записи каждого прогона.
