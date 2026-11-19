import { contextBridge, ipcRenderer, webUtils, type IpcRendererEvent } from 'electron'
import { IPC, type Api } from '../shared/ipc'
import type { ProtectProgress, ProtectResult, Result } from '../shared/types'

// renderer가 main에 닿는 유일한 통로. 메서드를 추가할 때는 `shared/ipc.ts`의 `Api`부터 고친다.
const api: Api = {
  engineStatus: () => ipcRenderer.invoke(IPC.engineStatus),
  modelsStatus: () => ipcRenderer.invoke(IPC.modelsStatus),
  downloadModels: () => ipcRenderer.invoke(IPC.modelsDownload),
  pickPhoto: () => ipcRenderer.invoke(IPC.photoPick),
  pathForFile: (file) => webUtils.getPathForFile(file),
  openPhotoPath: (path) => ipcRenderer.invoke(IPC.photoOpenPath, path),
  pastePhoto: () => ipcRenderer.invoke(IPC.photoPaste),
  inspect: (path) => ipcRenderer.invoke(IPC.photoInspect, path),
  startProtect: (req) => ipcRenderer.invoke(IPC.protectStart, req),
  cancelProtect: (jobId) => ipcRenderer.invoke(IPC.protectCancel, jobId),
  discardResult: (jobId) => ipcRenderer.invoke(IPC.resultDiscard, jobId),
  onProgress: (cb) => {
    const listener = (_e: IpcRendererEvent, jobId: string, p: ProtectProgress): void => cb(jobId, p)
    ipcRenderer.on(IPC.protectProgress, listener)
    return () => {
      ipcRenderer.removeListener(IPC.protectProgress, listener)
    }
  },
  onDone: (cb) => {
    const listener = (_e: IpcRendererEvent, jobId: string, r: Result<ProtectResult>): void =>
      cb(jobId, r)
    ipcRenderer.on(IPC.protectDone, listener)
    return () => {
      ipcRenderer.removeListener(IPC.protectDone, listener)
    }
  },
  loadImage: (path) => ipcRenderer.invoke(IPC.imageLoad, path),
  saveResult: (postedPath, suggestedName) =>
    ipcRenderer.invoke(IPC.resultSave, postedPath, suggestedName),
  showInFolder: (path) => ipcRenderer.invoke(IPC.resultShowInFolder, path),
  confirmLeave: () => ipcRenderer.invoke(IPC.confirmLeave),
  galleryList: () => ipcRenderer.invoke(IPC.galleryList),
  galleryAdd: (input) => ipcRenderer.invoke(IPC.galleryAdd, input),
  galleryRemove: (id) => ipcRenderer.invoke(IPC.galleryRemove, id),
  devDeepfakeCheck: (req) => ipcRenderer.invoke(IPC.devDeepfakeCheck, req),
  zoomStep: (action) => ipcRenderer.invoke(IPC.zoomStep, action),
  zoomGet: () => ipcRenderer.invoke(IPC.zoomGet),
  onZoom: (cb) => {
    const listener = (_e: IpcRendererEvent, percent: number): void => cb(percent)
    ipcRenderer.on(IPC.zoomChanged, listener)
    return () => {
      ipcRenderer.removeListener(IPC.zoomChanged, listener)
    }
  }
}

contextBridge.exposeInMainWorld('api', api)
