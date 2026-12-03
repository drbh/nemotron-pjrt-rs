#!/usr/bin/env bash
set -euo pipefail
mkdir -p runtime/cpu-0.117.2
archive=runtime/pjrt_cpu_0.117.2.tar.gz
if [[ ! -f "$archive" ]]; then
  curl -fL https://github.com/gomlx/pjrt-cpu-binaries/releases/download/v0.117.2/pjrt_cpu_linux_amd64.tar.gz -o "$archive"
fi
printf '%s  %s\n' 5adfe595a99e9f32e6395340b9616e5e7d477aea8dd5bd0155ea8d1ce0d01e4a "$archive" | sha256sum -c -
tar -xzf "$archive" -C runtime/cpu-0.117.2
printf '%s  %s\n' 6c6304ff8005fe24e591b75008c65a01337e122e7b41eb18bb4bef93c96c4936 runtime/cpu-0.117.2/pjrt_c_api_cpu_v0.117.2_plugin.so | sha256sum -c -
