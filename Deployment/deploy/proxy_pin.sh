# shellcheck shell=bash disable=SC2034  # sourced: PROXY_VERSION is used by the caller
# Cloud SQL Auth Proxy, pinned with the checksums published on its release page (sourced by deploy_staging.sh and
# db_prepare.sh, so there is one pin).
PROXY_VERSION="v2.28.1"
proxy_sha256() {  # platform -> checksum (bash 3.2 compatible: no associative arrays)
  case "$1" in
    darwin.arm64) echo 6383fd8cc784fae8a1165cf85165adb8ec08273d1d4b425eea526fc376a0a6eb ;;
    darwin.amd64) echo d08fbef9a37f9826317f75262c208ef801d65ae826f1ba113f0186988e2052ae ;;
    linux.amd64) echo 91d6022698c1d34d9c314fecea05382c93850961dc10d59437769d72b5f02d52 ;;
    linux.arm64) echo d9395cfd27f4b75966ad9a1a80a460b0fdf251c284c95309b9767178a0f26bdb ;;
    *) echo "" ;;
  esac
}
