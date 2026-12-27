#!/usr/bin/env bash
# 从当前源码构建供本机测试的 Apple Silicon DMG。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/electron"

fail() {
  echo "[package-mac] $*" >&2
  exit 1
}

[[ $(uname -s) == Darwin ]] || fail "请在 macOS 上打包。"
for tool in node npm codesign hdiutil lipo; do
  command -v "$tool" >/dev/null || fail "缺少命令 $tool。"
done
if ! node -e "for (const pkg of ['electron', 'electron-builder', 'typescript', 'vite']) require.resolve(pkg)" 2>/dev/null; then
  fail "缺少桌面端依赖，请在仓库根目录执行 npm install。"
fi

unset ELECTRON_RUN_AS_NODE
export VITE_DEV=0
export VITE_API_URL="${VITE_API_URL:-http://127.0.0.1:8000}"
export VITE_API_BASE_URL="$VITE_API_URL"
export CSC_IDENTITY_AUTO_DISCOVERY=false

# 从桌面工作区解析依赖，避免误用仓库根目录另一版本的 Electron。
electron_dir="$(node -p "require('path').dirname(require.resolve('electron/package.json'))")"
electron_version="$(node -p "require('electron/package.json').version")"
version="$(node -p "require('./package.json').version")"
product="$(node -p "require('./package.json').build.productName")"
runtime="$electron_dir/dist/Electron.app/Contents/MacOS/Electron"
if [[ ! -x "$runtime" || ! -f "$electron_dir/path.txt" ]]; then
  ELECTRON_INSTALL_ARCH=arm64 node "$electron_dir/install.js"
fi
[[ $(lipo -archs "$runtime") == arm64 ]] || fail "当前 Electron 运行时需要为 macOS arm64。"

mkdir -p dist
stage="$(mktemp -d "$PWD/dist/.mac-arm64.XXXXXX")"
trap 'rm -rf "$stage"' EXIT
output="$PWD/dist/QuantMind-${version}-arm64.dmg"

npm run typecheck
npm run build
npm exec --offline -- electron-builder --mac dir --arm64 --publish never \
  --config.electronVersion="$electron_version" \
  --config.electronDist="$electron_dir/dist" \
  --config.mac.icon=public/logo.png \
  --config.directories.output="$stage"

folder="$stage/mac-arm64"
app="$folder/$product.app"
[[ $(lipo -archs "$app/Contents/MacOS/$product") == arm64 ]] || fail "应用架构校验失败。"
codesign --force --deep --sign - --timestamp=none "$app"
codesign --verify --deep --strict "$app"

# 在临时目录封装并校验，打包失败时保留上次成功生成的 DMG。
ln -s /Applications "$folder/Applications"
hdiutil create -volname "$product" -srcfolder "$folder" -fs HFS+ -format UDZO "$stage/QuantMind.dmg"
hdiutil verify "$stage/QuantMind.dmg"
mv -f "$stage/QuantMind.dmg" "$output"
echo "[package-mac] 已生成 $output"
