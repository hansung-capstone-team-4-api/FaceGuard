import { spawn, spawnSync, type ChildProcess } from 'child_process'
import { closeSync, existsSync, mkdirSync, openSync, renameSync } from 'fs'
import { createServer, type AddressInfo } from 'net'
import { join } from 'path'
import { app } from 'electron'
import type {
  DeepfakeRequest,
  DeepfakeResult,
  EngineHealth,
  InspectResult,
  ModelStatus,
  ProtectProgress,
  ProtectRequest,
  ProtectResult,
  Result
} from '../../shared/types'

// 로컬 엔진(위키 architecture/backend.md)을 켜고 HTTP로 부르는 곳.
// FACEGUARD_ENGINE_URL이 있으면 이미 떠 있는 엔진을 쓰고, 없으면 엔진을 자식 프로세스로 켠다.
const PORT = Number(process.env['FACEGUARD_ENGINE_PORT'] ?? 8765)
const EXTERNAL_URL = process.env['FACEGUARD_ENGINE_URL']
let engineUrl = EXTERNAL_URL ?? `http://127.0.0.1:${PORT}`
let starting = false
const POLL_MS = 500

let child: ChildProcess | null = null
let stopping = false
let restarts = 0
const MAX_RESTARTS = 3

function defaultCommand(): string {
  // 설치판: engine/packaging/build_engine.py로 만든 폴더를 electron-builder가 resources/engine에 넣는다
  if (app.isPackaged) {
    const exe = process.platform === 'win32' ? 'faceguard-engine.exe' : 'faceguard-engine'
    return join(process.resourcesPath, 'engine', exe)
  }
  const script = process.platform === 'win32' ? 'run_engine.bat' : 'run_engine.sh'
  return join(app.getAppPath(), '..', 'engine', script)
}

/** 설치판 엔진 출력은 %APPDATA%\FaceGuard\logs\engine.log에 남긴다 (오류 보고용, 직전 실행은 engine-previous.log) */
function engineLog(): number {
  const dir = app.getPath('logs')
  mkdirSync(dir, { recursive: true })
  const file = join(dir, 'engine.log')
  if (existsSync(file)) renameSync(file, join(dir, 'engine-previous.log'))
  return openSync(file, 'w')
}

/** 이 포트를 쓸 수 있으면 그대로, 다른 프로그램이 잡고 있으면 OS가 주는 빈 포트 */
export function freePort(preferred: number): Promise<number> {
  const listen = (port: number): Promise<number> =>
    new Promise((resolve, reject) => {
      const server = createServer()
      server.once('error', reject)
      server.listen(port, '127.0.0.1', () => {
        const got = (server.address() as AddressInfo).port
        server.close(() => resolve(got))
      })
    })
  return listen(preferred).catch(() => listen(0))
}

export async function startEngine(): Promise<void> {
  if (EXTERNAL_URL || child || starting) return
  // 8765를 다른 프로그램(예: VS Code의 포트 전달)이 잡고 있으면 엔진이 못 떠서 앱이 "엔진 켜는 중"에 머문다(11/5 노트북)
  starting = true
  const port = await freePort(PORT)
  starting = false
  if (port !== PORT) console.log(`포트 ${PORT}을 다른 프로그램이 쓰고 있어 ${port}로 엔진을 켭니다`)
  engineUrl = `http://127.0.0.1:${port}`
  const cmd = process.env['FACEGUARD_ENGINE_CMD'] ?? defaultCommand()
  const args = ['--port', String(port)]
  // 설치판은 바로가기 대상 끝에 --dev-tools를 붙여 켠다(시연용 딥페이크 확인, 0.2.0)
  if (process.env['FACEGUARD_DEV_TOOLS'] === '1' || process.argv.includes('--dev-tools'))
    args.push('--dev-tools')
  // windowsHide: 콘솔 없이 켠 앱(설치판·바로가기)에서 엔진용 cmd 창이 뜨지 않게 한다.
  // .bat만 cmd로 돌린다 — 설치판 exe를 shell로 돌리면 경로의 띄어쓰기에서 잘린다
  const log = app.isPackaged ? engineLog() : null
  const proc = spawn(cmd, args, {
    stdio: log === null ? 'inherit' : ['ignore', log, log],
    shell: process.platform === 'win32' && cmd.endsWith('.bat'),
    windowsHide: true
  })
  child = proc
  if (log !== null) closeSync(log) // 엔진이 자기 핸들을 갖고 있다
  proc.on('error', (error) => console.error('엔진을 켜지 못했습니다:', error.message))
  proc.on('exit', (code) => {
    console.log(`엔진 종료 (code ${code})`)
    if (child === proc) child = null
    // 쓰는 도중 꺼지면(메모리 부족 등) 다시 켠다. 켜자마자 또 꺼지는 경우(포트 사용 중 등)가 돌지 않게 3번까지만
    if (!stopping && restarts < MAX_RESTARTS) {
      restarts++
      setTimeout(startEngine, 1000)
    }
  })
}

export function stopEngine(): void {
  stopping = true
  if (child?.pid && process.platform === 'win32') {
    // 개발 실행에서 child는 run_engine.bat을 돌리는 cmd.exe라서, kill()로는 그 아래 python 엔진이 남는다
    spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { windowsHide: true })
  } else {
    child?.kill()
  }
  child = null
}

async function call<T>(
  method: 'GET' | 'POST' | 'DELETE',
  path: string,
  body?: unknown
): Promise<Result<T>> {
  try {
    const res = await fetch(engineUrl + path, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body)
    })
    const json = await res.json()
    if (!res.ok) {
      return {
        ok: false,
        error: json?.error ?? { code: 'INTERNAL', message: `엔진 오류 (${res.status})` }
      }
    }
    return { ok: true, data: json as T }
  } catch {
    // 앱 쪽에서만 쓰는 코드: 엔진이 아직 안 떴거나 꺼졌다.
    return { ok: false, error: { code: 'ENGINE_OFFLINE', message: '엔진에 연결하지 못했어요' } }
  }
}

interface JobState {
  jobId: string
  state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled'
  progress: ProtectProgress
  result: ProtectResult | null
  error: { code: string; message: string } | null
}

export const engine = {
  health: () => call<EngineHealth>('GET', '/health'),
  models: () => call<ModelStatus>('GET', '/models'),
  downloadModels: () => call<ModelStatus>('POST', '/models/download'),
  inspect: (path: string) => call<InspectResult>('POST', '/inspect', { path }),
  deleteJob: (jobId: string) => call<unknown>('DELETE', `/jobs/${jobId}`),
  cancelJob: (jobId: string) => call<unknown>('POST', `/jobs/${jobId}/cancel`),
  deepfakeCheck: (req: DeepfakeRequest) => call<DeepfakeResult>('POST', '/dev/deepfake-check', req),

  /** 작업을 넣고 끝날 때까지 상태를 물어 진행·결과를 알린다. 반환값은 jobId */
  async protect(
    req: ProtectRequest,
    onProgress: (p: ProtectProgress) => void,
    onDone: (r: Result<ProtectResult>) => void
  ): Promise<Result<string>> {
    const started = await call<{ jobId: string }>('POST', '/jobs/protect', req)
    if (!started.ok) return started
    const { jobId } = started.data
    const poll = async (): Promise<void> => {
      const job = await call<JobState>('GET', `/jobs/${jobId}`)
      if (!job.ok) return onDone(job)
      const { state, progress, result, error } = job.data
      if (state === 'done' && result) return onDone({ ok: true, data: result })
      if (state === 'failed') {
        return onDone({ ok: false, error: error ?? { code: 'INTERNAL', message: '처리 실패' } })
      }
      if (state === 'cancelled') {
        await call<unknown>('DELETE', `/jobs/${jobId}`) // 취소한 작업의 파일은 남기지 않는다
        return onDone({
          ok: false,
          error: error ?? { code: 'CANCELLED', message: '처리를 취소했어요' }
        })
      }
      onProgress(progress)
      setTimeout(poll, POLL_MS)
    }
    setTimeout(poll, POLL_MS)
    return { ok: true, data: jobId }
  }
}

export type EngineClient = typeof engine
