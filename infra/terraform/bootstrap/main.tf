# One-time bootstrap: the versioned GCS bucket that holds the Terraform state of infra/terraform.
# Local state (this folder's terraform.tfstate is copied into the bucket under bootstrap/ after apply; see README).
terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
  }
}

variable "project_id" {
  description = "Google Cloud project"
  type        = string
  default     = "vibespace-mlops"
}

variable "region" {
  description = "Bucket location"
  type        = string
  default     = "us-east1"
}

variable "state_bucket" {
  description = "Name of the Terraform state bucket"
  type        = string
  default     = "vibespace-tf-state"
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_storage_bucket" "tf_state" {
  name                        = var.state_bucket
  location                    = upper(var.region)
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = false

  versioning {
    enabled = true
  }

  # keep the last 10 versions of every state file, delete older ones after 90 days
  lifecycle_rule {
    condition {
      num_newer_versions = 10
      with_state         = "ARCHIVED"
    }
    action {
      type = "Delete"
    }
  }
  lifecycle_rule {
    condition {
      days_since_noncurrent_time = 90
      with_state                 = "ARCHIVED"
    }
    action {
      type = "Delete"
    }
  }

  labels = {
    app        = "vibespace"
    managed-by = "terraform"
    purpose    = "terraform-state"
  }

  lifecycle {
    prevent_destroy = true
  }
}

output "state_bucket" {
  description = "Terraform state bucket"
  value       = google_storage_bucket.tf_state.name
}
