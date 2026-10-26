// UI smoke test (dev only): runs the built app under Electron, replaces the native file dialogs with fixed
// paths, clicks through 시작 → 사진 확인 → 보호 처리 → 결과 → 딥페이크 확인 → 저장 → 갤러리, and saves a PNG per screen.
// Usage (engine already running): FACEGUARD_ENGINE_URL=http://127.0.0.1:8765 \
//   UI_SMOKE_PHOTO=... UI_SMOKE_TARGET=... UI_SMOKE_OUT=... pnpm smoke:ui
import { app, dialog, type BrowserWindow } from 'electron'
import fs from 'fs'
import os from 'os'
import path from 'path'
import { fileURLToPath } from 'url'

const HERE = path.dirname(fileURLToPath(import.meta.url))

const OUT = process.env.UI_SMOKE_OUT as string
const picks = [process.env.UI_SMOKE_PHOTO as string, process.env.UI_SMOKE_TARGET as string]
fs.mkdirSync(OUT, { recursive: true })
app.setPath('userData', fs.mkdtempSync(path.join(os.tmpdir(), 'faceguard-ui-smoke-')))
dialog.showOpenDialog = (async () => ({
  canceled: false,
  filePaths: [picks.length > 1 ? (picks.shift() as string) : picks[0]]
})) as typeof dialog.showOpenDialog
dialog.showSaveDialog = (async () => ({
  canceled: false,
  filePath: path.join(OUT, 'saved.jpg')
})) as typeof dialog.showSaveDialog

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms))

async function run(win: BrowserWindow): Promise<void> {
  const js = (code: string): Promise<unknown> => win.webContents.executeJavaScript(code)
  const shot = async (name: string): Promise<void> =>
    fs.writeFileSync(path.join(OUT, name + '.png'), (await win.webContents.capturePage()).toPNG())
  const waitText = async (text: string, ms = 120000): Promise<void> => {
    for (let t = 0; t < ms; t += 500) {
      if (await js(`document.body.innerText.includes(${JSON.stringify(text)})`)) return
      await sleep(500)
    }
    throw new Error('timeout waiting for: ' + text)
  }
  const click = (text: string): Promise<unknown> =>
    js(
      `(() => { const b = [...document.querySelectorAll('button')].find((b) => b.textContent.includes(${JSON.stringify(text)})); if (!b) throw new Error('no button ' + ${JSON.stringify(text)}); b.click() })()`
    )

  await waitText('엔진 정상', 60000)
  await sleep(300)
  await shot('01_start')
  await click('사진 열기')
  await waitText('보호 강도')
  await sleep(800)
  await shot('02_photo')
  await click('보호하기')
  await sleep(1500)
  await shot('03_processing')
  await waitText('원본과의 차이', 180000)
  await sleep(800)
  await shot('04_result')
  await click('합성 대상 사진')
  await waitText('보호 사진으로 합성 ·', 180000)
  await sleep(800)
  await shot('05_deepfake')
  await click('저장')
  await waitText('저장함')
  await click('갤러리')
  await waitText('이 PC에만 저장돼요')
  await sleep(1200)
  await shot('06_gallery')
  console.log('UI smoke OK ->', OUT)
}

app.on('browser-window-created', (_e, win) => {
  win.webContents.once('did-finish-load', () => {
    run(win)
      .catch((err: Error) => {
        console.error('UI smoke FAILED:', err.message)
        process.exitCode = 1
      })
      .finally(() => app.quit())
  })
})

// compiled to out/scripts/ui_smoke.mjs, so the built main process is ../main/index.js
await import(path.join(HERE, '..', 'main', 'index.js'))
