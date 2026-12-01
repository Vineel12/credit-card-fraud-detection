#!/usr/bin/env bash
# Build the API image, push it to ECR and roll it out on ECS with Terraform.
#
# Usage (from the repository root, with AWS credentials configured):
#   python -m src.train                 # the model is baked into the image
#   deployment/aws/deploy.sh            # first run creates all infrastructure
#
# Requires: aws CLI v2, docker, terraform >= 1.6, git
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
TF_DIR="$ROOT/deployment/aws/terraform"
TF="terraform -chdir=$TF_DIR"

if ! ls "$ROOT"/models/model_*.json >/dev/null 2>&1; then
  echo "No trained model in models/. Run: python -m src.train" >&2
  exit 1
fi

if [ -n "$(git -C "$ROOT" status --porcelain -- src requirements.txt Dockerfile)" ]; then
  echo "Uncommitted changes in src/, requirements.txt or Dockerfile - commit first so the image tag matches the code." >&2
  exit 1
fi
TAG="$(git -C "$ROOT" rev-parse --short=12 HEAD)"

$TF init -input=false

# 1. The ECR repository must exist before an image can be pushed to it.
$TF apply -input=false -auto-approve -target=aws_ecr_repository.api
REPO="$($TF output -raw ecr_repository_url)"
REGION="$(echo "$REPO" | cut -d. -f4)"

# 2. Build and push (tags are immutable, so an existing tag is reused as is).
if aws ecr describe-images --region "$REGION" --repository-name "${REPO#*/}" --image-ids imageTag="$TAG" >/dev/null 2>&1; then
  echo "Image $TAG already in ECR, skipping build."
else
  aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "${REPO%%/*}"
  docker build --platform linux/amd64 -t "$REPO:$TAG" "$ROOT"
  docker push "$REPO:$TAG"
fi

# 3. Create/update everything else and roll out the new image.
#    Review the plan; Terraform asks for confirmation before changing anything.
$TF apply -input=false -var "image_tag=$TAG"

echo
echo "Deployed $TAG. Waiting for the service to become stable..."
aws ecs wait services-stable --region "$REGION" \
  --cluster "$($TF output -raw ecs_cluster_name)" --services "$($TF output -raw ecs_service_name)"
echo "API: $($TF output -raw api_url)/docs"
