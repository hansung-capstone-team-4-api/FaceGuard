// FaceGuard QA MCP 서버
// Claude 같은 MCP 클라이언트가 Playwright(_electron)로 FaceGuard 데스크톱 앱을 직접 조작·관찰하게 한다.
// 전송: stdio. 로그는 반드시 stderr로만 쓴다(stdout은 MCP 프로토콜 전용).
//
// 환경변수
//   FACEGUARD_APP_DIR      face-guard-app/app 경로 (기본: ../app)
//   FACEGUARD_ENGINE_URL   이미 켜진 엔진 주소 (예: http://127.0.0.1:8765). 앱에 그대로 전달한다
//   QA_OUT_DIR             스크린샷 저장 폴더 (기본: ../out/qa_mcp/<실행시각>)
import { McpServer } from '@modelcontextprotocol/sdk/server/mcp.js'
import { StdioServerTransport } from '@modelcontextprotocol/sdk/server/stdio.js'
import { _electron as electron } from 'playwright-core'
import { z } from 'zod'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createRequire } from 'node:module'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const APP_DIR = path.resolve(process.env.FACEGUARD_APP_DIR ?? path.join(HERE, '..', 'app'))
const stamp = new Date().toISOString().replace(/[:.]/g, '-')
const OUT_DIR = path.resolve(process.env.QA_OUT_DIR ?? path.join(HERE, '..', 'out', 'qa_mcp', stamp))

const log = (...a) => console.error('[faceguard-qa-mcp]', ...a)

/** @type {{app: import('playwright-core').ElectronApplication, page: import('playwright-core').Page, userData: string, consoleLog: string[], dialogs: object} | null} */
let session = null

const text = (s) => ({ content: [{ type: 'text', text: typeof s === 'string' ? s : JSON.stringify(s, null, 2) }] })
const fail = (e) => ({ isError: true, content: [{ type: 'text', text: String(e?.message ?? e) }] })
const need = () => {
  if (!session) throw new Error('앱이 켜져 있지 않습니다. 먼저 launch_app을 호출하세요.')
  return session
}
/** 도구 핸들러를 감싸 예외를 isError 결과로 바꾼다 */
const tool = (fn) => async (args) => {
  try {
    return await fn(args ?? {})
  } catch (e) {
    return fail(e)
  }
}

// 화면의 의미 있는 요소(버튼·입력·제목·알림)와 본문 글을 요약한다. 클라이언트가 다음 행동을 고르는 근거.
async function snapshot(page) {
  return page.evaluate(() => {
    const vis = (el) => {
      const r = el.getBoundingClientRect()
      const s = getComputedStyle(el)
      return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'
    }
    const label = (el) => (el.getAttribute('aria-label') || el.textContent || '').trim().replace(/\s+/g, ' ')
    const pick = (sel) => [...document.querySelectorAll(sel)].filter(vis)
    return {
      title: document.title,
      headings: pick('h1,h2,h3').map(label),
      buttons: pick('button,[role=button]').map((b) => ({ text: label(b), disabled: b.disabled === true })),
      inputs: pick('input,textarea,select').map((i) => ({
        type: i.type || i.tagName.toLowerCase(),
        label: i.getAttribute('aria-label') || i.placeholder || i.name || '',
        value: i.type === 'file' ? '' : i.value
      })),
      alerts: pick('[role=alert],[role=status]').map(label),
      images: pick('img').map((i) => ({ alt: i.alt, w: i.naturalWidth, h: i.naturalHeight })),
      bodyText: document.body.innerText.slice(0, 4000)
    }
  })
}

const server = new McpServer({ name: 'faceguard-qa', version: '0.1.0' })

server.registerTool(
  'launch_app',
  {
    description:
      'FaceGuard 앱(Electron)을 새로 켜고 엔진이 준비될 때까지 기다린다. QA를 시작할 때 가장 먼저 호출한다. ' +
      '실행 대상: exe_path(또는 환경변수 FACEGUARD_EXE)가 있으면 엔진이 들어 있는 설치판, 없으면 개발 빌드(app/out, `pnpm build` 필요)이며 개발 빌드는 엔진을 따로 켜 두어야 한다. ' +
      '데이터 폴더: 기본은 이번 실행만 쓰는 임시 폴더(종료 시 삭제), persistent_data=true면 QA 전용 고정 폴더(%LOCALAPPDATA%\\FaceGuard-QA)로 모델·갤러리가 다음 실행에도 남는다. ' +
      '어느 쪽이든 사용자의 실제 갤러리(%APPDATA%\\FaceGuard)는 건드리지 않는다. ' +
      '파일 열기/저장/확인 대화상자는 가짜로 바꿔 두므로 클릭 전에 set_dialog_paths로 경로를 정한다.',
    inputSchema: {
      exe_path: z.string().optional().describe('설치된 FaceGuard.exe 경로. 주면 개발 빌드 대신 설치판(엔진 포함)을 띄운다. 환경변수 FACEGUARD_EXE도 같음'),
      persistent_data: z.boolean().default(false).describe('true면 QA 전용 고정 폴더(%LOCALAPPDATA%\\FaceGuard-QA)를 써서 내려받은 모델을 재사용한다(갤러리도 쌓인다). 실제 사용자 갤러리와는 별개'),
      engine_url: z.string().optional().describe('이미 켜진 엔진 주소. 없으면 환경변수 FACEGUARD_ENGINE_URL, 그것도 없으면 앱이 자체 엔진을 켠다'),
      wait_text: z.string().default('준비됨').describe('이 글이 보일 때까지 기다린다(엔진 준비 표시)'),
      timeout_ms: z.number().default(90000)
    }
  },
  tool(async ({ exe_path, persistent_data, engine_url, wait_text, timeout_ms }) => {
    if (session) throw new Error('이미 앱이 켜져 있습니다. close_app 후 다시 시도하세요.')
    const exe = exe_path ?? process.env.FACEGUARD_EXE
    let executablePath, appArgs
    if (exe) {
      if (!fs.existsSync(exe)) throw new Error(`설치판을 찾을 수 없습니다: ${exe}`)
      executablePath = exe
      appArgs = []
    } else {
      if (!fs.existsSync(path.join(APP_DIR, 'out', 'main', 'index.js')))
        throw new Error(`빌드 산출물이 없습니다: ${APP_DIR}\out\main\index.js — app 폴더에서 pnpm build를 먼저 실행하거나 exe_path로 설치판을 지정하세요.`)
      executablePath = createRequire(path.join(APP_DIR, 'package.json'))('electron')
      appArgs = [APP_DIR]
    }
    const userData = persistent_data
      ? path.join(process.env.LOCALAPPDATA ?? os.tmpdir(), 'FaceGuard-QA')
      : fs.mkdtempSync(path.join(os.tmpdir(), 'faceguard-qa-mcp-'))
    fs.mkdirSync(userData, { recursive: true })
    fs.mkdirSync(OUT_DIR, { recursive: true })
    // VS Code·Electron 기반 호스트가 물려주는 ELECTRON_RUN_AS_NODE가 있으면 Electron이 Node처럼 떠서 실패한다
    const env = { ...process.env }
    delete env.ELECTRON_RUN_AS_NODE
    const url = engine_url ?? process.env.FACEGUARD_ENGINE_URL
    if (url) env.FACEGUARD_ENGINE_URL = url
    const app = await electron.launch({
      executablePath,
      args: ['--no-sandbox', `--user-data-dir=${userData}`, ...appArgs],
      env,
      timeout: 60000
    })
    const page = await app.firstWindow()
    const consoleLog = []
    page.on('console', (m) => consoleLog.push(`[${m.type()}] ${m.text()}`.slice(0, 500)))
    page.on('pageerror', (e) => consoleLog.push(`[pageerror] ${e.message}`.slice(0, 500)))
    // 네이티브 대화상자를 가짜로: 호출 기록을 남기고 미리 정한 값을 돌려준다
    await app.evaluate(({ dialog }) => {
      const st = (globalThis.__qa = { open: [], save: '', leave: 0, asked: { open: 0, save: 0, message: 0 } })
      dialog.showOpenDialog = async () => {
        st.asked.open++
        const p = st.open.length > 1 ? st.open.shift() : st.open[0]
        return p ? { canceled: false, filePaths: [p] } : { canceled: true, filePaths: [] }
      }
      dialog.showSaveDialog = async () => {
        st.asked.save++
        return st.save ? { canceled: false, filePath: st.save } : { canceled: true }
      }
      dialog.showMessageBox = async () => {
        st.asked.message++
        return { response: st.leave, checkboxChecked: false }
      }
    })
    session = { app, page, userData, consoleLog }
    app.on('close', () => {
      session = null
    })
    await page.waitForFunction((t) => document.body.innerText.includes(t), wait_text, { timeout: timeout_ms })
    return text({ launched: true, userData, outDir: OUT_DIR, snapshot: await snapshot(page) })
  })
)

server.registerTool(
  'set_dialog_paths',
  {
    description:
      '가짜 대화상자가 돌려줄 값을 정한다. open_paths: 사진 열기 창이 순서대로 돌려줄 파일(마지막 값은 반복). ' +
      'save_path: 저장 창 경로. leave_response: 저장 안 한 결과를 두고 떠날 때 묻는 창의 버튼 번호(0이 보통 "나가기").',
    inputSchema: {
      open_paths: z.array(z.string()).optional(),
      save_path: z.string().optional(),
      leave_response: z.number().optional()
    }
  },
  tool(async ({ open_paths, save_path, leave_response }) => {
    const { app } = need()
    await app.evaluate((_e, a) => {
      const st = globalThis.__qa
      if (a.open_paths) st.open = a.open_paths
      if (a.save_path !== undefined) st.save = a.save_path
      if (a.leave_response !== undefined) st.leave = a.leave_response
    }, { open_paths, save_path, leave_response })
    return text('ok')
  })
)

server.registerTool(
  'snapshot',
  { description: '현재 화면의 제목·버튼(비활성 여부)·입력·알림·본문 글을 텍스트로 돌려준다. 행동 전후에 호출해 상태를 확인한다.', inputSchema: {} },
  tool(async () => text(await snapshot(need().page)))
)

server.registerTool(
  'screenshot',
  {
    description: '화면을 PNG로 저장하고 이미지로 돌려준다. 파일은 QA_OUT_DIR에 남는다.',
    inputSchema: { name: z.string().default('screen').describe('파일 이름(확장자 제외). 같은 이름이면 덮어쓰지 않고 번호를 붙인다') }
  },
  tool(async ({ name }) => {
    const { page } = need()
    fs.mkdirSync(OUT_DIR, { recursive: true })
    const safe = name.replace(/[^\w\-가-힣]/g, '_')
    let file = path.join(OUT_DIR, `${safe}.png`)
    for (let i = 2; fs.existsSync(file); i++) file = path.join(OUT_DIR, `${safe}_${i}.png`)
    const buf = await page.screenshot({ path: file })
    return {
      content: [
        { type: 'text', text: `saved: ${file}` },
        { type: 'image', data: buf.toString('base64'), mimeType: 'image/png' }
      ]
    }
  })
)

server.registerTool(
  'click',
  {
    description: '버튼·링크를 글자로 찾아 누른다(부분 일치, 보이는 것만). 글자가 겹치면 index로 고른다. selector를 주면 CSS/Playwright 선택자를 쓴다.',
    inputSchema: {
      text: z.string().optional(),
      selector: z.string().optional(),
      index: z.number().default(0),
      timeout_ms: z.number().default(10000)
    }
  },
  tool(async ({ text: t, selector, index, timeout_ms }) => {
    const { page } = need()
    if (!t && !selector) throw new Error('text 또는 selector가 필요합니다.')
    const loc = selector
      ? page.locator(selector)
      : page.locator('button,[role=button],a,[role=tab],[role=menuitem]').filter({ hasText: t })
    await loc.nth(index).click({ timeout: timeout_ms })
    return text(`clicked ${selector ?? t}`)
  })
)

server.registerTool(
  'fill',
  {
    description: '입력칸에 글을 넣는다. selector 또는 label(aria-label/placeholder)로 찾는다.',
    inputSchema: { value: z.string(), selector: z.string().optional(), label: z.string().optional() }
  },
  tool(async ({ value, selector, label }) => {
    const { page } = need()
    const loc = selector ? page.locator(selector) : page.getByLabel(label ?? '').or(page.getByPlaceholder(label ?? ''))
    await loc.first().fill(value, { timeout: 10000 })
    return text('filled')
  })
)

server.registerTool(
  'press_key',
  {
    description: '키보드 키를 누른다. 예: "Control+V", "Escape", "Enter".',
    inputSchema: { key: z.string() }
  },
  tool(async ({ key }) => {
    await need().page.keyboard.press(key)
    return text(`pressed ${key}`)
  })
)

server.registerTool(
  'wait_for_text',
  {
    description: '화면에 글이 나타나(또는 사라져) 기다린다. 보호 처리처럼 오래 걸리는 단계에 쓴다(기본 최대 2분).',
    inputSchema: {
      text: z.string(),
      gone: z.boolean().default(false).describe('true면 글이 사라질 때까지 기다린다'),
      timeout_ms: z.number().default(120000)
    }
  },
  tool(async ({ text: t, gone, timeout_ms }) => {
    const { page } = need()
    await page.waitForFunction(([s, g]) => document.body.innerText.includes(s) !== g, [t, gone], { timeout: timeout_ms })
    return text(`${gone ? 'gone' : 'found'}: ${t}`)
  })
)

server.registerTool(
  'drop_file',
  {
    description:
      '사진 파일을 앱의 끌어다 놓기 영역에 놓는다(디스크 파일 경로 기준). 앱의 openPhotoPath와 같은 경로 검사(JPG·PNG 외 거부)를 거친다.',
    inputSchema: { path: z.string().describe('절대 경로'), expect_ok: z.boolean().optional() }
  },
  tool(async ({ path: p, expect_ok }) => {
    const { page } = need()
    if (!fs.existsSync(p)) throw new Error(`파일이 없습니다: ${p}`)
    const res = await page.evaluate((f) => window.api.openPhotoPath(f), p)
    if (expect_ok !== undefined && Boolean(res?.ok) !== expect_ok)
      throw new Error(`예상과 다름(ok=${res?.ok}): ${JSON.stringify(res)}`)
    return text(res)
  })
)

server.registerTool(
  'dialog_status',
  { description: '가짜 대화상자가 몇 번 호출됐는지와 현재 설정을 돌려준다(열기·저장·확인 창이 떴는지 검증용).', inputSchema: {} },
  tool(async () => text(await need().app.evaluate(() => globalThis.__qa)))
)

server.registerTool(
  'console_log',
  {
    description: '앱 화면(renderer)의 콘솔·예외 로그를 돌려준다. clear=true면 비운다. QA에서 오류 유무 확인용.',
    inputSchema: { clear: z.boolean().default(false), only_errors: z.boolean().default(false) }
  },
  tool(async ({ clear, only_errors }) => {
    const s = need()
    const out = only_errors ? s.consoleLog.filter((l) => /^\[(error|pageerror)\]/.test(l)) : [...s.consoleLog]
    if (clear) s.consoleLog.length = 0
    return text(out.length ? out.join('\n') : '(없음)')
  })
)

server.registerTool(
  'close_app',
  { description: '앱을 끄고(엔진도 같이 종료) QA를 마친다. 임시 데이터 폴더는 지우고, persistent_data로 켠 QA 전용 폴더는 그대로 둔다.', inputSchema: {} },
  tool(async () => {
    const s = need()
    session = null
    await s.app.close().catch(() => {})
    if (!s.userData.endsWith('FaceGuard-QA')) fs.rmSync(s.userData, { recursive: true, force: true })
    return text('closed')
  })
)

process.on('unhandledRejection', (e) => log('unhandledRejection', e))
process.on('uncaughtException', (e) => log('uncaughtException', e))

const shutdown = async () => {
  if (session) await session.app.close().catch(() => {})
  process.exit(0)
}
process.on('SIGINT', shutdown)
process.on('SIGTERM', shutdown)
process.stdin.on('end', shutdown)

await server.connect(new StdioServerTransport())
log('ready; app dir =', APP_DIR)
