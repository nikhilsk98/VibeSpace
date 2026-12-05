terraform {
  required_version = ">= 1.11" # write-only attributes keep generated passwords out of the state

  backend "gcs" {
    bucket = "vibespace-tf-state"
    prefix = "platform"
  }

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 8.12"
    }
    google-beta = {
      source  = "hashicorp/google-beta"
      version = "~> 8.12"
    }
    upstash = {
      source  = "upstash/upstash"
      version = "~> 2.1"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.9"
    }
  }
}
