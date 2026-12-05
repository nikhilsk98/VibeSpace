# DVC remote (audit F6): object versioning on, noncurrent versions deleted after 30 days. The bucket already exists
# and is imported; its other settings are written exactly as they are, so the only change is versioning +
# lifecycle. Objects are never touched. prevent_destroy: Terraform can never delete this bucket.
import {
  to = google_storage_bucket.dvc
  id = "${var.project_id}/vibespace-dvc-nsk"
}

resource "google_storage_bucket" "dvc" {
  name                        = "vibespace-dvc-nsk"
  location                    = "US-EAST1"
  storage_class               = "STANDARD"
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  soft_delete_policy {
    retention_duration_seconds = 604800
  }

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      with_state                 = "ARCHIVED" # noncurrent versions only
      days_since_noncurrent_time = 30
    }
    action {
      type = "Delete"
    }
  }

  lifecycle {
    prevent_destroy = true
  }
}
