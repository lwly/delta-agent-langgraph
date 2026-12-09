/**
 * delta-agent-langgraph 桌面壳 —— Electron main 进程。
 *
 * 架构：main 进程以子进程方式拉起 PyInstaller 打包的独立后端
 * （delta-lg-backend = FastAPI/uvicorn 的 `delta-lg serve`），后端同源托管
 * web 构建产物（resources/web，extraResources）与 /api、/ws、SSE；
 * BrowserWindow 加载 127.0.0.1:<随机端口>。后端缺失或启动失败时，
 * 退化为壳内置静态服务器仅托管 UI（API 不可用）。
 *
 * 安全基线：contextIsolation + sandbox 开启、nodeIntegration 关闭；
 * 后端仅绑定回环地址；静态 server 仅监听回环地址随机端口。
 */
import { spawn, type ChildProcess } from 'node:child_process';
import * as http from 'node:http';
import * as fs from 'node:fs';
import * as net from 'node:net';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import { app, BrowserWindow, dialog, nativeTheme } from 'electron';

const HERE = path.dirname(fileURLToPath(import.meta.url));

/** 单实例锁：防双实例重复占用端口/写库 */
if (!app.requestSingleInstanceLock()) {
  app.quit();
}

// 控制台为深色 UI：强制 dark 原生主题，避免白色标题栏与深色页面割裂
nativeTheme.themeSource = 'dark';

/** 拉起的后端子进程（退出时回收） */
let backendProc: ChildProcess | undefined;

/** 应用正在退出（区别于后端异常崩溃，退出流程不弹窗） */
let shuttingDown = false;

/** 后端日志路径（弹窗与排查共用） */
function backendLogPath(): string {
  return path.join(app.getPath('userData'), 'backend.log');
}

/** Vue 构建产物解析：打包形态 extraResources > 仓库 dev 形态 > 显式 env */
function resolveWebDistDir(): string | undefined {
  const candidates = [
    process.env.DELTA_WEB_DIST,
    // electron-builder extraResources（打包后 resources/web）
    process.resourcesPath ? path.join(process.resourcesPath, 'web') : undefined,
    // dev 形态：packages/desktop/dist/main.js 相对仓库 packages/web/dist
    path.resolve(HERE, '..', '..', 'web', 'dist'),
  ];
  for (const dir of candidates) {
    if (dir && fs.existsSync(path.join(dir, 'index.html'))) return dir;
  }
  return undefined;
}

/** 后端二进制解析：显式 env > 打包形态 resources/backend > dev 形态 backend/dist */
function resolveBackendBin(): string | undefined {
  const candidates = [
    process.env.DELTA_BACKEND_BIN,
    // electron-builder extraResources（打包后 resources/backend/delta-lg-backend/）
    process.resourcesPath
      ? path.join(process.resourcesPath, 'backend', 'delta-lg-backend', 'delta-lg-backend')
      : undefined,
    // dev 形态：PyInstaller onedir 产物
    path.resolve(HERE, '..', 'backend', 'dist', 'delta-lg-backend', 'delta-lg-backend'),
  ];
  for (const bin of candidates) {
    if (bin && fs.existsSync(bin)) return bin;
  }
  return undefined;
}

/** 取一个空闲回环端口（先占后放，存在理论竞态，冲突概率可忽略） */
function getFreePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const server = net.createServer();
    server.unref();
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (addr && typeof addr === 'object') {
        const port = addr.port;
        server.close(() => resolve(port));
      } else {
        reject(new Error('failed to acquire free port'));
      }
    });
  });
}

/** 轮询后端就绪（HTTP 层有响应即视为活着） */
function waitForBackendReady(origin: string, timeoutMs = 30000): Promise<boolean> {
  const deadline = Date.now() + timeoutMs;
  return new Promise((resolve) => {
    const probe = (): void => {
      const req = http.get(`${origin}/`, { timeout: 2000 }, (res) => {
        res.resume();
        resolve(true);
      });
      req.on('error', scheduleNext);
      req.on('timeout', () => {
        req.destroy();
        scheduleNext();
      });
    };
    const scheduleNext = (): void => {
      if (Date.now() >= deadline) {
        resolve(false);
        return;
      }
      setTimeout(() => {
        if (!backendProc || backendProc.exitCode !== null) {
          resolve(false);
          return;
        }
        probe();
      }, 400);
    };
    probe();
  });
}

/** 启动后端子进程并等待就绪；成功返回 origin */
async function startBackend(webDist: string): Promise<string | undefined> {
  const bin = resolveBackendBin();
  if (!bin) return undefined;
  const port = await getFreePort();
  const origin = `http://127.0.0.1:${port}`;
  backendProc = spawn(bin, ['--port', String(port), '--web-dist', webDist], {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env, PYTHONUNBUFFERED: '1' },
  });
  // 后端日志落 userData 目录，便于排查打包形态问题
  const logPath = backendLogPath();
  try {
    const logStream = fs.createWriteStream(logPath, { flags: 'a' });
    backendProc.stdout?.pipe(logStream);
    backendProc.stderr?.pipe(logStream);
  } catch {
    // 日志失败不影响主流程
  }
  // 运行中异常退出：弹窗告知（正常退出流程 shuttingDown 已置位，不弹）
  backendProc.on('exit', (code) => {
    if (shuttingDown) return;
    dialog
      .showMessageBox({
        type: 'error',
        title: '后端已退出',
        message: `内置后端进程异常退出（code=${code ?? '未知'}），会话 / API 功能将不可用。`,
        detail:
          '重启应用可重试。常见原因：未配置模型 Provider（终端执行 `uv run delta-lg models add` 保存 Key）。\n日志：' +
          logPath,
        buttons: ['好'],
      })
      .catch(() => {});
  });
  const ready = await waitForBackendReady(origin);
  if (!ready) {
    backendProc.kill();
    backendProc = undefined;
    return undefined;
  }
  return origin;
}

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.gif': 'image/gif',
  '.webp': 'image/webp',
  '.ico': 'image/x-icon',
  '.woff': 'font/woff',
  '.woff2': 'font/woff2',
  '.ttf': 'font/ttf',
  '.map': 'application/json',
  '.txt': 'text/plain; charset=utf-8',
  '.webmanifest': 'application/manifest+json',
};

/** 壳内置静态文件服务（后端缺失时的退化形态，仅 UI 无 API） */
function startStaticServer(root: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const url = new URL(req.url ?? '/', 'http://127.0.0.1');
        const pathname = path.posix.normalize(decodeURIComponent(url.pathname));
        let filePath = path.join(root, pathname === '/' ? 'index.html' : pathname);
        if (!filePath.startsWith(root)) {
          res.writeHead(403).end();
          return;
        }
        if (!fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
          filePath = path.join(root, 'index.html');
        }
        const ext = path.extname(filePath).toLowerCase();
        // 预压缩产物（.gz）：存在同名 .gz 且客户端接受时直接回 gzip 版本
        const acceptGzip = (req.headers['accept-encoding'] ?? '').includes('gzip');
        const gzPath = `${filePath}.gz`;
        if (acceptGzip && ext !== '.gz' && fs.existsSync(gzPath)) {
          res.writeHead(200, {
            'content-type': MIME[ext] ?? 'application/octet-stream',
            'content-encoding': 'gzip',
          });
          fs.createReadStream(gzPath).pipe(res);
          return;
        }
        res.writeHead(200, { 'content-type': MIME[ext] ?? 'application/octet-stream' });
        fs.createReadStream(filePath).pipe(res);
      } catch {
        res.writeHead(500).end();
      }
    });
    server.on('error', reject);
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address();
      if (addr && typeof addr === 'object') {
        resolve(`http://127.0.0.1:${addr.port}/`);
      } else {
        reject(new Error('static server failed to listen'));
      }
    });
  });
}

async function createWindow(): Promise<void> {
  const webDist = resolveWebDistDir();
  if (!webDist) {
    dialog.showErrorBox(
      'delta-agent',
      '未找到 web 控制台构建产物（packages/web/dist）。\n请先执行：pnpm --filter @delta/web build',
    );
    app.quit();
    return;
  }

  // 首选：拉起内置后端（同源 UI + API）；失败：弹窗说明原因与排查路径，再退化为仅 UI
  let backendMode = true;
  let origin = await startBackend(webDist);
  if (!origin) {
    backendMode = false;
    await dialog.showMessageBox({
      type: 'warning',
      title: '后端启动失败',
      message: '内置后端未能启动，将以「仅 UI」模式运行（API / 会话功能不可用）。',
      detail:
        '常见原因：\n' +
        '1. 未配置模型 Provider —— 请在终端执行一次 `uv run delta-lg models add` 保存 API Key（应用会复用 ~/.delta-lg 的存储配置）；\n' +
        '2. 后端进程崩溃 —— 详情见日志：' + backendLogPath(),
      buttons: ['好'],
      defaultId: 0,
    });
    origin = await startStaticServer(webDist);
  }

  const win = new BrowserWindow({
    width: 1440,
    height: 900,
    minWidth: 1024,
    minHeight: 640,
    backgroundColor: '#0f1115',
    autoHideMenuBar: true,
    title: 'delta-agent',
    webPreferences: {
      preload: path.join(HERE, 'preload.cjs'),
      contextIsolation: true,
      sandbox: true,
      nodeIntegration: false,
    },
  });
  win.webContents.setWindowOpenHandler(({ url }) => {
    // 外链交给系统浏览器，避免在壳内跳出控制台
    import('electron').then(({ shell }) => shell.openExternal(url));
    return { action: 'deny' };
  });
  await win.loadURL(origin);
  // 后端退化形态时在标题上标注，避免误以为 API 可用
  if (!backendMode) win.setTitle('delta-agent（后端未启动，仅 UI）');
}

app.whenReady().then(() => {
  createWindow();
  app.on('activate', () => {
    // macOS：dock 图标点击时若已无窗口则重建
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  // 非 macOS：关窗即退出；macOS 驻留（dock 常驻，符合桌面应用惯例）
  if (process.platform !== 'darwin') app.quit();
});

app.on('quit', () => {
  // 回收后端子进程，避免孤儿进程占端口
  shuttingDown = true;
  backendProc?.kill();
  backendProc = undefined;
});
