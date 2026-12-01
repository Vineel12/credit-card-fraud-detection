variable "project_name" {
  description = "Prefix for all resource names"
  type        = string
  default     = "fraud-detection"
}

variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-east-1"
}

variable "vpc_cidr" {
  description = "CIDR block of the VPC"
  type        = string
  default     = "10.20.0.0/16"
}

variable "use_nat_gateway" {
  description = "true: tasks in private subnets behind a NAT gateway (about $32/month extra). false: tasks in public subnets with a public IP; their security group still only accepts traffic from the load balancer."
  type        = bool
  default     = false
}

variable "image_tag" {
  description = "Tag of the image in the ECR repository to deploy (deploy.sh uses the git commit SHA)"
  type        = string
  default     = "bootstrap"
}

variable "model_version" {
  description = "Model version baked into the image to serve (MODEL_VERSION)"
  type        = string
  default     = "v2.0"
}

variable "cpu" {
  description = "Fargate task CPU units (1024 = 1 vCPU)"
  type        = number
  default     = 512
}

variable "memory" {
  description = "Fargate task memory in MiB"
  type        = number
  default     = 1024
}

variable "desired_count" {
  description = "Initial number of API tasks (autoscaling then keeps it between min_capacity and max_capacity)"
  type        = number
  default     = 2
}

variable "min_capacity" {
  description = "Minimum number of API tasks"
  type        = number
  default     = 2
}

variable "max_capacity" {
  description = "Maximum number of API tasks"
  type        = number
  default     = 6
}

variable "certificate_arn" {
  description = "ACM certificate ARN for HTTPS. Empty = HTTP only, which is not suitable for production because the API key travels in clear text."
  type        = string
  default     = ""
}

variable "allowed_ingress_cidrs" {
  description = "CIDR blocks allowed to reach the load balancer"
  type        = list(string)
  default     = ["0.0.0.0/0"]
}

variable "enable_auth" {
  description = "Require the X-API-Key header. The key is generated and stored in Secrets Manager."
  type        = bool
  default     = true
}

variable "log_retention_days" {
  description = "CloudWatch log retention in days (includes the prediction audit log)"
  type        = number
  default     = 30
}
