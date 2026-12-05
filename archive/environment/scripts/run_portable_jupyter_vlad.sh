#!/usr/bin/env bash
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
SCRIPT_DIR="$(cd "$(dirname "$SCRIPT_PATH")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_TAR="${PROJECT_ROOT}/environment/images/nifti-analysis.tar"
NB_USER="vlad"
IMAGE_NAME="nifti-analysis:latest"
CONTAINER_WORKDIR="/home/${NB_USER}"
CONTAINER_MOUNT="${CONTAINER_WORKDIR}/work"
HOST_DIR="${PROJECT_ROOT}"

if [ ! -d "$HOST_DIR" ]; then
  echo "Error: project directory does not exist: $HOST_DIR"
  exit 1
fi

if [ ! -f "$IMAGE_TAR" ]; then
  echo "Error: Docker image tar not found: $IMAGE_TAR"
  echo "Script path: $SCRIPT_PATH"
  echo "Script directory: $SCRIPT_DIR"
  echo "Project root: $PROJECT_ROOT"
  exit 1
fi

echo "Loading Docker image from tar: $IMAGE_TAR"
docker load -i "$IMAGE_TAR"

if ! docker images --format '{{.Repository}}:{{.Tag}}' | grep -qx "$IMAGE_NAME"; then
  echo "Error: image $IMAGE_NAME was not found after docker load"
  echo "Available images are:"
  docker images
  exit 1
fi

echo "Starting JupyterLab container..."
echo "Project root mounted from host: $HOST_DIR"
echo "Container folder: $CONTAINER_MOUNT"
echo "Notebook user: $NB_USER"
echo "Image: $IMAGE_NAME"
echo "Open the URL printed below in your browser."

docker run -it --rm \
  -p 8888:8888 \
  --user root \
  -e NB_USER="$NB_USER" \
  -e CHOWN_HOME=yes \
  -e CHOWN_HOME_OPTS='-R' \
  -w "$CONTAINER_WORKDIR" \
  -v "$HOST_DIR":"$CONTAINER_MOUNT" \
  "$IMAGE_NAME" \
  start-notebook.py
