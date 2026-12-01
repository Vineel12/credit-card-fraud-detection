# AWS deployment (Terraform, ECS Fargate)

```
Internet ──► ALB (HTTP→HTTPS redirect, /metrics blocked) ──► ECS Fargate tasks (port 8000)
                                                              │  image from ECR
                                                              │  API_KEY from Secrets Manager
                                                              └► CloudWatch Logs (app + audit log)
```

| File | What it creates |
|---|---|
| `network.tf` | A VPC in 2 availability zones with public subnets and an internet gateway. Optionally, private subnets plus a NAT gateway. Two security groups: the ALB accepts 80/443, and the tasks accept port 8000 **from the ALB only**. |
| `alb.tf` | The load balancer. HTTPS is enabled when `certificate_arn` is set, with HTTP redirecting to it. The health check is `/health/ready`, so a task gets traffic only once its model is loaded. `/metrics` is blocked from the internet. |
| `ecs.tf` | The ECR repository (immutable tags, scan on push, keeps the last 20 images), the CloudWatch log group, the API key in Secrets Manager, the ECS cluster, task definition and service (with rollback if a deployment fails), and CPU autoscaling (target 60%). |
| `iam.tf` | The execution role (pull the image, write logs, read the API key) and a task role with no permissions. |

## Deploy

Prerequisites: AWS CLI v2 configured with credentials, Docker, Terraform ≥ 1.6, and a trained model (`python -m src.train`).

```bash
cp deployment/aws/terraform/terraform.tfvars.example deployment/aws/terraform/terraform.tfvars   # optional
deployment/aws/deploy.sh
```

`deploy.sh` does three things:

1. Creates the ECR repository.
2. Builds and pushes the image, tagged with the git commit SHA.
3. Runs `terraform apply` for everything else. Terraform shows the plan and asks before changing anything.

Run the same script again to deploy a new version.

Get the API key:

```bash
aws secretsmanager get-secret-value --secret-id "$(terraform -chdir=deployment/aws/terraform output -raw api_key_secret_arn)" --query SecretString --output text
```

## Notes

- **Cost:** with the defaults (2 tasks of 0.5 vCPU / 1 GB, plus the ALB), expect roughly $40–50/month in us-east-1. `use_nat_gateway = true` adds about $32/month.
- **HTTPS:** request a certificate in ACM, set `certificate_arn`, and point a DNS CNAME at the `api_url` output. Without HTTPS the API key travels in clear text.
- **Audit log:** written to stdout and so into CloudWatch, because Fargate disks are ephemeral. To find audit records, filter on `{ $.event = "prediction" }`.
- **Metrics:** each task serves `/metrics/` on port 8000 inside the VPC. To scrape it, use Amazon Managed Service for Prometheus or the CloudWatch agent with Prometheus support. It is not exposed through the ALB.
- **State:** the Terraform state contains the generated API key. Use the encrypted S3 backend in `versions.tf` for anything shared.
- **Tear down:** `terraform -chdir=deployment/aws/terraform destroy`. The secret is kept for 7 days before deletion.
