#!/bin/bash
# Build the AWS EFA variant of the CI test image: docker/Dockerfile.efa on top
# of the test image, as the release pipeline builds *-efa on the release image.
# It swaps in DeepEP from the amazon-contributing fork (deepep_v2 over EFA
# through NCCL GIN) and sets NCCL_NET_PLUGIN=ofi. Only the p5en EFA jobs use it.
#
# Usage: image_build_efa.sh <registry> <test_image_tag>
# Pushes <test_image_tag>-efa.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <registry> <test_image_tag>" >&2
  exit 1
fi
REGISTRY=$1
BASE_IMAGE=$2
IMAGE_TAG="${BASE_IMAGE}-efa"

aws ecr-public get-login-password --region us-east-1 |
  docker login --username AWS --password-stdin "$REGISTRY"

if docker manifest inspect "$IMAGE_TAG" >/dev/null 2>&1; then
  echo "Image already exists: $IMAGE_TAG"
  exit 0
fi

DOCKER_BUILDKIT=1 docker build --progress plain \
  --build-arg BASE_IMAGE="$BASE_IMAGE" \
  -t "$IMAGE_TAG" -f docker/Dockerfile.efa docker/
docker push "$IMAGE_TAG"
