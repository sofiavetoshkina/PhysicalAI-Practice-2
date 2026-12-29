#!/usr/bin/env bash
set -euo pipefail

removed=false
for CONTAINER in mujoco-sim-practice2 mujoco-sim-practice2-cpu; do
  if docker inspect "$CONTAINER" &>/dev/null; then
    docker rm -f "$CONTAINER"
    echo "Контейнер '$CONTAINER' удалён."
    removed=true
  fi
done

if ! $removed; then
  echo "Контейнеры практики 2 не найдены."
fi
