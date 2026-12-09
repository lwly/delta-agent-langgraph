/**
 * delta-agent-langgraph 桌面壳 —— preload（contextIsolation + sandbox）。
 *
 * 当前最小实现：不暴露任何 IPC（壳只托管静态页面，无需桥接）。
 * 保留 .cts 形式的原因同 delta-agent：本包 package.json 是 "type": "module"，
 * preload 必须 CommonJS（.cjs）才能被 sandbox 窗口加载，.ts 会编译出 ESM
 * 而被 Electron 静默忽略。
 */
import { contextBridge } from 'electron';

contextBridge.exposeInMainWorld('deltaDesktop', {
  version: process.env.npm_package_version ?? '0.1.0',
});
