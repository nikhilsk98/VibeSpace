# Upstash Redis (serverless, free tier): sessions, room state and rate-limit counters. TLS only, eviction on.
resource "upstash_redis_database" "redis" {
  database_name  = "vibespace-redis"
  region         = "global"
  primary_region = var.upstash_region
  tls            = true
  eviction       = true
}
