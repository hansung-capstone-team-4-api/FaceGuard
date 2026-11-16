// UI smoke test (dev only): runs the built app under Electron, replaces the native file dialogs with fixed
// paths, clicks through 시작 → 사진 확인 → 보호 처리 → 결과 → 딥페이크 확인 → 저장 → 갤러리, and saves a PNG per screen.
// Also checks the 처음으로 button and the leave prompt for an unsaved result, a drop of a non-photo file, Ctrl+V with only text on the clipboard, the dropped-path format check, cancel during processing, saving twice,
// and that leaving an unsaved result removes its job files. The engine must run on this PC (it checks its temp folder).
// Usage (engine already running): FACEGUARD_ENGINE_URL=http://127.0.0.1:8765 \
//   UI_SMOKE_PHOTO=... UI_SMOKE_TARGET=... UI_SMOKE_OUT=... pnpm smoke:ui
import { app, clipboard, dialog, type BrowserWindow } from 'electron'
import fs from 'fs'
import os from 'os'
import path from 'path'
import { fileURLToPath, pathToFileURL } from 'url'

const HERE = path.dirname(fileURLToPath(import.meta.url))

const OUT = process.env.UI_SMOKE_OUT as string
const picks = [process.env.UI_SMOKE_PHOTO as string, process.env.UI_SMOKE_TARGET as string]
fs.mkdirSync(OUT, { recursive: true })
app.setPath('userData', fs.mkdtempSync(path.join(os.tmpdir(), 'faceguard-ui-smoke-')))
dialog.showOpenDialog = (async () => ({
  canceled: false,
  filePaths: [picks.length > 1 ? (picks.shift() as string) : picks[0]]
})) as typeof dialog.showOpenDialog
// 저장하지 않은 결과를 두고 떠날 때 묻는 창: 늘 "나가기", 몇 번 물었는지 센다
let leaveAsked = 0
dialog.showMessageBox = (async () => {
  leaveAsked++
  return { response: 0, checkboxChecked: false }
}) as typeof dialog.showMessageBox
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

  await waitText('준비됨', 60000)
  await sleep(300)
  await shot('01_start')
  // ② 끌어다 놓기: 디스크 파일이 아닌 것을 놓으면 안내, 경로 확인은 JPG·PNG만 통과
  await js(
    `(() => { const dt = new DataTransfer(); dt.items.add(new File(['x'], 'note.txt')); document.querySelector('main.main').dispatchEvent(new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true })) })()`
  )
  await waitText('사진 파일을 끌어다 놓아 주세요')
  const bad = (await js(
    `window.api.openPhotoPath(${JSON.stringify(path.join(HERE, 'ui_smoke.mjs'))})`
  )) as {
    ok: boolean
    error?: { code: string }
  }
  if (bad.ok || bad.error?.code !== 'UNSUPPORTED_FORMAT')
    throw new Error('drop format check failed')
  const good = (await js(`window.api.openPhotoPath(${JSON.stringify(picks[0])})`)) as {
    ok: boolean
  }
  if (!good.ok) throw new Error('drop path check rejected the photo')
  // ② 붙여 넣기: 실제 Ctrl+V 키 입력, 클립보드에 글만 있으면 안내 (그림·파일 붙여 넣기는 11/4 노트북에서 확인)
  clipboard.writeText('글자만')
  for (const type of ['keyDown', 'char', 'keyUp'] as const)
    win.webContents.sendInputEvent({
      type,
      keyCode: type === 'char' ? 'v' : 'V',
      modifiers: ['control']
    })
  await waitText('복사한 사진이 없어요')
  await click('사진 선택')
  await waitText('보호 강도')
  await sleep(800)
  // 사진이 실제로 보이는지 (HEIC는 엔진이 만든 JPEG 사본으로 보인다)
  if (!(await js(`document.querySelector('.photo-frame img').naturalWidth > 0`)))
    throw new Error('photo did not render')
  await shot('02_photo')
  // ④ 처리 중 취소 → 사진 확인 화면으로 돌아온다
  await click('보호하기')
  await waitText('보호 노이즈를 만드는 중')
  await click('취소')
  await waitText('처리를 취소했어요', 60000)
  await waitText('보호 강도')
  await sleep(500)
  await shot('02b_cancelled')
  await click('보호하기')
  await sleep(1500)
  await shot('03_processing')
  await waitText('원본과의 차이', 180000)
  await sleep(800)
  await shot('04_result')
  await click('합성 대상 사진')
  await waitText('한 장 확인이며', 180000)
  await sleep(800)
  await shot('05_deepfake')
  await click('저장')
  await waitText('사진을 저장했습니다')
  // 한 번 더 저장: 엔진 작업 파일은 첫 저장 때 지웠으니 갤러리 사본에서 복사돼야 하고, 갤러리 항목은 늘지 않는다
  const saved = path.join(OUT, 'saved.jpg')
  fs.rmSync(saved)
  await click('한 번 더 저장')
  for (let t = 0; !fs.existsSync(saved); t += 250) {
    if (t > 10000) throw new Error('second save did not write the file')
    await sleep(250)
  }
  // 저장한 뒤 홈으로: 묻지 않고 바로 간다
  await click('홈')
  await waitText('사진 속 얼굴을 보호합니다')
  if (leaveAsked) throw new Error('asked to leave a saved result')
  await click('갤러리')
  await waitText('이 PC에만 저장됩니다')
  await sleep(1200)
  await shot('06_gallery')
  if (((await js('window.api.galleryList()')) as unknown[]).length !== 1)
    throw new Error('gallery should hold exactly one item')
  // 저장하지 않고 떠난 결과는 엔진 작업 파일(보호 사진 사본)이 바로 지워진다
  await click('홈')
  await click('사진 선택')
  await waitText('보호하기')
  await click('보호하기')
  await waitText('원본과의 차이', 180000)
  await click('갤러리')
  await sleep(1500)
  if (leaveAsked !== 1)
    throw new Error('leaving an unsaved result should ask once, asked ' + leaveAsked)
  const left = fs.readdirSync(path.join(os.tmpdir(), 'faceguard')).filter((d) => d.startsWith('j_'))
  if (left.length) throw new Error('job files left in temp: ' + left.join(', '))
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
// file:// URL — a bare C:\ path is not a valid ESM specifier on Windows
await import(pathToFileURL(path.join(HERE, '..', 'main', 'index.js')).href)
