import { app, clipboard, shell, type BrowserWindow, type Dialog, type IpcMain } from 'electron'
import { copyFile, mkdir, readFile, rm, stat, writeFile } from 'fs/promises'
import { basename, extname, join } from 'path'
import { fileURLToPath } from 'url'
import { IPC } from '../shared/ipc'
import type { PickedPhoto, ProtectRequest, ProtectResult, Result } from '../shared/types'
import type { EngineClient } from './engine'
import type { Gallery } from './gallery'

interface Deps {
  engine: EngineClient
  gallery: Gallery
  dialog: Dialog
  getWindow: () => BrowserWindow | null
}

// HEIC(아이폰)는 창에 바로 못 띄워서 엔진 /inspect가 주는 JPEG 사본(previewPath)으로 보인다
const PHOTO_EXT = ['.jpg', '.jpeg', '.png', '.heic', '.heif']
const MIME: Record<string, string> = {
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png'
}

// renderer → main 핸들러. 채널은 shared/ipc.ts의 상수로만 쓴다 (위키 architecture/frontend.md § IPC 채널).
export function registerIpc(ipcMain: IpcMain, { engine, gallery, dialog, getWindow }: Deps): void {
  ipcMain.handle(IPC.engineStatus, () => engine.health())
  ipcMain.handle(IPC.modelsStatus, () => engine.models())
  ipcMain.handle(IPC.modelsDownload, () => engine.downloadModels())

  ipcMain.handle(IPC.photoPick, async (): Promise<PickedPhoto | null> => {
    const res = await dialog.showOpenDialog({
      title: '보호할 사진 열기',
      properties: ['openFile'],
      filters: [{ name: '사진 (JPG·PNG·HEIC)', extensions: PHOTO_EXT.map((e) => e.slice(1)) }]
    })
    if (res.canceled || res.filePaths.length === 0) return null
    const path = res.filePaths[0]
    const { size } = await stat(path)
    return { path, name: basename(path), size }
  })

  // 끌어다 놓은 파일: 파일 선택 창과 같은 조건(JPG·PNG·HEIC)인지 먼저 본다. 용량·얼굴은 엔진 /inspect가 본다.
  ipcMain.handle(IPC.photoOpenPath, (_e, path: string) => openPath(path))

  // 붙여 넣기(Ctrl+V·⌘V): 탐색기·Finder에서 복사한 파일은 끌어다 놓기와 같고,
  // 캡처·"이미지 복사" 같은 그림은 임시 PNG로 만들어 연다. 갤러리에 저장할 때 원본을 복사하므로 임시 파일은 앱을 켤 때 지운다
  const pasteDir = join(app.getPath('temp'), 'faceguard-paste')
  void rm(pasteDir, { recursive: true, force: true })
  ipcMain.handle(IPC.photoPaste, async (): Promise<Result<PickedPhoto>> => {
    const file = copiedFilePath()
    if (file) return openPath(file)
    const img = clipboard.readImage()
    if (img.isEmpty()) {
      return { ok: false, error: { code: 'NO_PHOTO', message: '복사한 사진이 없어요' } }
    }
    const png = img.toPNG()
    await mkdir(pasteDir, { recursive: true })
    const path = join(pasteDir, `paste-${Date.now()}.png`)
    await writeFile(path, png)
    return { ok: true, data: { path, name: '붙여넣은 사진.png', size: png.length } }
  })

  ipcMain.handle(IPC.photoInspect, (_e, path: string) => engine.inspect(path))

  ipcMain.handle(IPC.protectStart, async (_e, req: ProtectRequest) => {
    let jobId = ''
    const send = (channel: string, ...args: unknown[]): void => {
      getWindow()?.webContents.send(channel, ...args)
    }
    const started = await engine.protect(
      req,
      (p) => send(IPC.protectProgress, jobId, p),
      (r) => send(IPC.protectDone, jobId, r)
    )
    if (started.ok) jobId = started.data
    return started
  })

  ipcMain.handle(IPC.protectCancel, (_e, jobId: string) => engine.cancelJob(jobId))
  ipcMain.handle(IPC.resultDiscard, (_e, jobId: string) => engine.deleteJob(jobId))

  // renderer가 로컬 파일을 직접 읽지 않도록 main이 읽어 data URL로 넘긴다.
  ipcMain.handle(IPC.imageLoad, async (_e, path: string): Promise<string> => {
    const mime = MIME[extname(path).toLowerCase()]
    if (!mime) throw new Error('지원하지 않는 이미지 형식입니다')
    return `data:${mime};base64,${(await readFile(path)).toString('base64')}`
  })

  ipcMain.handle(IPC.resultSave, async (_e, postedPath: string, suggestedName: string) => {
    const res = await dialog.showSaveDialog({
      title: '게시용 파일 저장',
      defaultPath: suggestedName,
      filters: [{ name: 'JPEG', extensions: ['jpg'] }]
    })
    if (res.canceled || !res.filePath) return null
    await copyFile(postedPath, res.filePath)
    return res.filePath
  })

  ipcMain.handle(IPC.resultShowInFolder, (_e, path: string) => shell.showItemInFolder(path))

  ipcMain.handle(IPC.confirmLeave, async () => {
    const opts = {
      type: 'question' as const,
      buttons: ['나가기', '취소'],
      defaultId: 1,
      cancelId: 1,
      title: '페이스가드',
      message: '저장하지 않은 결과가 사라져요',
      detail: '나갈까요? 다시 보려면 처음부터 다시 처리해야 해요.'
    }
    const win = getWindow()
    const { response } = await (win
      ? dialog.showMessageBox(win, opts)
      : dialog.showMessageBox(opts))
    return response === 0
  })

  ipcMain.handle(IPC.galleryList, () => gallery.list())

  ipcMain.handle(
    IPC.galleryAdd,
    async (
      _e,
      input: { jobId: string; originalPath: string; request: ProtectRequest; result: ProtectResult }
    ) => {
      const health = await engine.health()
      const item = await gallery.add({
        originalPath: input.originalPath,
        request: input.request,
        result: input.result,
        engineVersion: health.ok ? health.data.engineVersion : 'unknown'
      })
      // 갤러리로 복사했으니 엔진 작업 파일은 지운다 (backend.md § DELETE /jobs/{jobId})
      await engine.deleteJob(input.jobId)
      return item
    }
  )

  ipcMain.handle(IPC.galleryRemove, (_e, id: string) => gallery.remove(id))

  ipcMain.handle(IPC.devDeepfakeCheck, (_e, req) => engine.deepfakeCheck(req))
}

async function openPath(path: string): Promise<Result<PickedPhoto>> {
  if (!PHOTO_EXT.includes(extname(path).toLowerCase())) {
    return {
      ok: false,
      error: { code: 'UNSUPPORTED_FORMAT', message: 'JPG·PNG·HEIC 사진만 열 수 있어요' }
    }
  }
  try {
    const info = await stat(path)
    if (!info.isFile()) throw new Error('not a file')
    return { ok: true, data: { path, name: basename(path), size: info.size } }
  } catch {
    return { ok: false, error: { code: 'FILE_NOT_FOUND', message: '파일을 찾을 수 없어요' } }
  }
}

/** 탐색기(Windows)·Finder(맥)에서 복사한 파일의 경로. 여러 개면 첫 파일, 없으면 빈 문자열 */
function copiedFilePath(): string {
  if (process.platform === 'win32') {
    return clipboard.readBuffer('FileNameW').toString('utf16le').split('\0')[0]
  }
  if (process.platform === 'darwin') {
    const url = clipboard.read('public.file-url')
    return url ? fileURLToPath(url) : ''
  }
  return ''
}
