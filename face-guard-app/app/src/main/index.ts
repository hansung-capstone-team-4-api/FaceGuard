import { app, shell, BrowserWindow, dialog, ipcMain, screen } from 'electron'
import { join } from 'path'
import { electronApp, optimizer, is } from '@electron-toolkit/utils'
import icon from '../../resources/icon.png?asset'
import { engine, startEngine, stopEngine } from './engine'
import { createGallery } from './gallery'
import { registerIpc } from './ipc'

let mainWindow: BrowserWindow | null = null

// 화면 배율: 화면은 1200×760 크기 기준으로 만들어져 있다. 창이 그보다 커지면 같은 비율로 키워
// 큰 모니터에서도 글자·버튼이 작아 보이지 않게 한다. 작은 창은 줄이지 않는다(1배 아래로 안 간다).
const BASE_WIDTH = 1200
const BASE_HEIGHT = 760
const MAX_SCALE = 2.5

function fitScale(win: BrowserWindow): void {
  if (win.isDestroyed()) return
  const [w, h] = win.getContentSize()
  const scale = Math.min(MAX_SCALE, Math.max(1, Math.min(w / BASE_WIDTH, h / BASE_HEIGHT)))
  // 소수점이 길면 가장자리가 번진다 — 0.05 단위로 맞춘다
  win.webContents.setZoomFactor(Math.round(scale * 20) / 20)
}

function createWindow(): void {
  // 150% 배율 노트북은 작업 영역이 1280×680 안팎이라 1200×760이 화면 밖으로 넘친다.
  // 큰 모니터에서는 작업 영역의 75%×80%로 열어 배율이 함께 올라간다.
  const area = screen.getPrimaryDisplay().workAreaSize
  mainWindow = new BrowserWindow({
    width: Math.min(Math.max(BASE_WIDTH, Math.round(area.width * 0.75)), area.width),
    height: Math.min(Math.max(BASE_HEIGHT, Math.round(area.height * 0.8)), area.height),
    show: false,
    title: '페이스가드',
    autoHideMenuBar: true,
    ...(process.platform === 'linux' ? { icon } : {}),
    webPreferences: {
      preload: join(__dirname, '../preload/index.js'),
      sandbox: false,
      // 보안 규칙: renderer는 Node/Electron API에 직접 닿지 못하고 preload의 window.api만 쓴다.
      contextIsolation: true,
      nodeIntegration: false
    }
  })

  const win = mainWindow
  // 배율은 창 크기를 따른다: Ctrl +/-·핀치 확대는 끄고, 크기가 바뀔 때마다 다시 맞춘다
  win.webContents.setVisualZoomLevelLimits(1, 1)
  win.webContents.on('zoom-changed', () => fitScale(win))
  win.webContents.on('before-input-event', (event, input) => {
    const ctrl = input.control || input.meta
    if (input.type === 'keyDown' && ctrl && ['+', '-', '=', '_', '0'].includes(input.key)) {
      event.preventDefault()
    }
  })
  win.webContents.on('did-finish-load', () => fitScale(win))
  win.on('resize', () => fitScale(win))
  win.on('maximize', () => fitScale(win))
  win.on('unmaximize', () => fitScale(win))
  win.on('enter-full-screen', () => fitScale(win))
  win.on('leave-full-screen', () => fitScale(win))

  mainWindow.on('ready-to-show', () => {
    mainWindow?.show()
  })
  mainWindow.on('closed', () => {
    mainWindow = null
  })

  mainWindow.webContents.setWindowOpenHandler((details) => {
    shell.openExternal(details.url)
    return { action: 'deny' }
  })

  // HMR for renderer base on electron-vite cli.
  // Load the remote URL for development or the local html file for production.
  if (is.dev && process.env['ELECTRON_RENDERER_URL']) {
    mainWindow.loadURL(process.env['ELECTRON_RENDERER_URL'])
  } else {
    mainWindow.loadFile(join(__dirname, '../renderer/index.html'))
  }
}

// 두 번 켜면 엔진이 하나 더 떠서 첫 창의 결과 파일(엔진 임시 폴더)을 지운다 — 이미 켜진 창을 앞으로 가져온다
const firstInstance = app.requestSingleInstanceLock()
if (!firstInstance) app.quit()
app.on('second-instance', () => {
  if (!mainWindow) return
  if (mainWindow.isMinimized()) mainWindow.restore()
  mainWindow.focus()
})

// This method will be called when Electron has finished
// initialization and is ready to create browser windows.
// Some APIs can only be used after this event occurs.
app.whenReady().then(() => {
  if (!firstInstance) return
  // Set app user model id for windows
  electronApp.setAppUserModelId('kr.hansung.capstone.api.faceguard')

  // Default open or close DevTools by F12 in development
  // and ignore CommandOrControl + R in production.
  // see https://github.com/alex8088/electron-toolkit/tree/master/packages/utils
  app.on('browser-window-created', (_, window) => {
    optimizer.watchWindowShortcuts(window)
  })

  // 로컬 엔진을 켠다 (FACEGUARD_ENGINE_URL이 있으면 이미 떠 있는 엔진을 쓴다)
  void startEngine()
  const gallery = createGallery(join(app.getPath('userData'), 'gallery'))
  registerIpc(ipcMain, { engine, gallery, dialog, getWindow: () => mainWindow })
  createWindow()

  app.on('activate', function () {
    // On macOS it's common to re-create a window in the app when the
    // dock icon is clicked and there are no other windows open.
    if (BrowserWindow.getAllWindows().length === 0) createWindow()
  })
})

// Quit when all windows are closed, except on macOS. There, it's common
// for applications and their menu bar to stay active until the user quits
// explicitly with Cmd + Q.
app.on('will-quit', () => {
  stopEngine()
})

app.on('window-all-closed', () => {
  if (process.platform !== 'darwin') {
    app.quit()
  }
})
