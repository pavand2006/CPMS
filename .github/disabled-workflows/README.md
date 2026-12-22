# Disabled GitHub Actions Workflows

## Why `ci-cd.yml` Is Temporarily Disabled

The workflow file `.github/workflows/ci-cd.yml` has been relocated here (`.github/disabled-workflows/ci-cd.yml`) to prevent automatic CI/CD execution on pushes to `main`.

Specifically:
- AWS deployment (ECR image push and ECS Fargate service updates) is **not yet authorized** for this repository.
- The original workflow contents are preserved unchanged so CI/CD can be reviewed, gated, and restored during the cloud deployment phase.
