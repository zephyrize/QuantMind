#!/usr/bin/env bash
# ./enable_electron.sh 开发调试，./enable_electron.sh --build 测试本地编译产物。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/electron"

if [[ $# -gt 1 || ( -n ${1:-} && $1 != --build ) ]]; then
  echo "用法: [VITE_PORT=3000] ./enable_electron.sh [--build]" >&2
  exit 2
fi

if ! command -v npm >/dev/null || ! command -v node >/dev/null; then
  echo "请先安装 Node.js 和 npm。" >&2
  exit 1
fi
if ! node -e "for (const pkg of ['vite', 'typescript', 'electron']) require.resolve(pkg)" 2>/dev/null; then
  echo "缺少桌面端依赖，请先在仓库根目录执行 npm install。" >&2
  exit 1
fi

unset ELECTRON_RUN_AS_NODE
export VITE_API_URL="${VITE_API_URL:-http://127.0.0.1:8000}"
export VITE_API_BASE_URL="$VITE_API_URL"

if [[ ${1:-} == --build ]]; then
  export VITE_DEV=0
  npm run build
else
  export VITE_PORT="${VITE_PORT:-3000}"
  if [[ ! $VITE_PORT =~ ^[1-9][0-9]{0,4}$ ]] || (( VITE_PORT > 65535 )); then
    echo "VITE_PORT 必须是 1 到 65535 之间的整数。" >&2
    exit 2
  fi
  npm run build:electron
  export VITE_DEV=1
fi

export npm_package_version="$(node -p "require('./package.json').version")"
exec node --input-type=module <<'NODE'
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import electron from 'electron';
import { createServer } from 'vite';

let server;
try {
  if (process.env.VITE_DEV === '1') {
    // 本次 Vite 成功监听后再打开窗口，避免加载占用同一端口的其他应用。
    server = await createServer({
      server: { host: '127.0.0.1', port: Number(process.env.VITE_PORT), strictPort: true },
    });
    await server.listen();
    server.printUrls();
  }
  const client = spawn(electron, ['.'], { stdio: 'inherit' });
  process.once('SIGINT', () => client.kill());
  process.once('SIGTERM', () => client.kill());
  const [code, signal] = await once(client, 'exit');
  process.exitCode = code ?? (['SIGINT', 'SIGTERM'].includes(signal) ? 0 : 1);
} finally {
  await server?.close();
}
NODE
