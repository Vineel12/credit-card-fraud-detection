output "api_url" {
  description = "Base URL of the API"
  value       = "${local.https_enabled ? "https" : "http"}://${aws_lb.api.dns_name}"
}

output "ecr_repository_url" {
  description = "Push images here (deploy.sh does this)"
  value       = aws_ecr_repository.api.repository_url
}

output "ecs_cluster_name" {
  value = aws_ecs_cluster.main.name
}

output "ecs_service_name" {
  value = aws_ecs_service.api.name
}

output "log_group" {
  description = "CloudWatch log group (app logs + audit log)"
  value       = aws_cloudwatch_log_group.api.name
}

output "api_key_secret_arn" {
  description = "Read the key with: aws secretsmanager get-secret-value --secret-id <arn> --query SecretString --output text"
  value       = aws_secretsmanager_secret.api_key.arn
}
