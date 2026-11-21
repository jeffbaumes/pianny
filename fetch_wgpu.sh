#!/bin/sh
# Downloads prebuilt wgpu-native (WebGPU C API) into third_party/wgpu.
set -e
VER=v29.0.1.1
case "$(uname -s)-$(uname -m)" in
  Darwin-x86_64) PKG=wgpu-macos-x86_64-release ;;
  Darwin-arm64)  PKG=wgpu-macos-aarch64-release ;;
  Linux-x86_64)  PKG=wgpu-linux-x86_64-release ;;
  Linux-aarch64) PKG=wgpu-linux-aarch64-release ;;
  *) echo "unsupported platform"; exit 1 ;;
esac
cd "$(dirname "$0")"
mkdir -p third_party
rm -rf third_party/wgpu && mkdir third_party/wgpu
curl -L -o third_party/wgpu.zip "https://github.com/gfx-rs/wgpu-native/releases/download/$VER/$PKG.zip"
unzip -q third_party/wgpu.zip -d third_party/wgpu
rm third_party/wgpu.zip
echo "wgpu-native $VER -> third_party/wgpu"
