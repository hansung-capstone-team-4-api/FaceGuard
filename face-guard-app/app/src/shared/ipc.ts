import type {
  DeepfakeRequest,
  DeepfakeResult,
  EngineHealth,
  GalleryItem,
  InspectResult,
  ModelStatus,
  PickedPhoto,
  ProtectProgress,
  ProtectRequest,
  ProtectResult,
  Result
} from './types'

/** IPC 채널 이름 (위키 architecture/frontend.md § IPC 채널). 문자열을 직접 적지 말고 이 상수만 쓴다. */
export const IPC = {
  // renderer → main (invoke)
  engineStatus: 'engine:status',
  modelsStatus: 'models:status',
  modelsDownload: 'models:download',
  photoPick: 'photo:pick',
  zoomStep: 'zoom:step',
  zoomGet: 'zoom:get',
  photoOpenPath: 'photo:open-path',
  photoPaste: 'photo:paste',
  photoInspect: 'photo:inspect',
  protectStart: 'protect:start',
  protectCancel: 'protect:cancel',
  resultDiscard: 'result:discard',
  imageLoad: 'image:load',
  resultSave: 'result:save',
  resultShowInFolder: 'result:show-in-folder',
  confirmLeave: 'app:confirm-leave',
  galleryList: 'gallery:list',
  galleryAdd: 'gallery:add',
  galleryRemove: 'gallery:remove',
  devDeepfakeCheck: 'dev:deepfake-check',
  // main → renderer (event)
  protectProgress: 'protect:progress',
  protectDone: 'protect:done',
  zoomChanged: 'zoom:changed'
} as const

/** preload가 `window.api`로 노출하는 타입. renderer는 이것만 쓴다. */
export interface Api {
  /** 엔진 GET /health. 엔진이 아직 안 떴으면 ok:false */
  engineStatus(): Promise<Result<EngineHealth>>
  /** 엔진 GET /models — 받을 모델 크기와 내려받기 진행 */
  modelsStatus(): Promise<Result<ModelStatus>>
  /** 없는 모델을 공식 배포처에서 받기 시작한다. 진행은 modelsStatus로 묻는다 */
  downloadModels(): Promise<Result<ModelStatus>>
  /** 파일 선택 창 (JPG·PNG·HEIC). 취소하면 null */
  pickPhoto(): Promise<PickedPhoto | null>
  /** 창에 끌어다 놓은 파일의 실제 경로 (Electron webUtils). 디스크 파일이 아니면 빈 문자열 */
  pathForFile(file: File): string
  /** 끌어다 놓은 파일이 JPG·PNG·HEIC 파일인지 확인한다 */
  openPhotoPath(path: string): Promise<Result<PickedPhoto>>
  /** 클립보드의 사진 (Ctrl+V·⌘V): 복사한 사진 파일이면 그 파일, 캡처·"이미지 복사" 그림이면 임시 PNG */
  pastePhoto(): Promise<Result<PickedPhoto>>
  inspect(path: string): Promise<Result<InspectResult>>
  /** 보호 처리를 시작한다. 진행은 onProgress, 끝은 onDone으로 온다. 반환값은 jobId */
  startProtect(req: ProtectRequest): Promise<Result<string>>
  /** 처리 중인 작업을 멈춘다. 멈추면 onDone으로 CANCELLED 오류가 온다 */
  cancelProtect(jobId: string): Promise<Result<unknown>>
  /** 저장하지 않은 결과의 엔진 작업 파일(보호 사진 사본)을 지운다 */
  discardResult(jobId: string): Promise<Result<unknown>>
  onProgress(cb: (jobId: string, p: ProtectProgress) => void): () => void
  onDone(cb: (jobId: string, r: Result<ProtectResult>) => void): () => void
  /** 로컬 이미지 파일을 화면에 띄울 data URL로 */
  loadImage(path: string): Promise<string>
  /** 저장 창을 띄우고 게시본을 복사한다. 저장한 경로, 취소하면 null */
  saveResult(postedPath: string, suggestedName: string): Promise<string | null>
  /** 저장한 파일을 탐색기·Finder에서 보인다 */
  showInFolder(path: string): Promise<void>
  /** 저장하지 않은 결과를 두고 떠날지 묻는다. 나가면 true */
  confirmLeave(): Promise<boolean>
  galleryList(): Promise<GalleryItem[]>
  /** 처리 결과를 갤러리에 등록하고(파일 복사) 엔진 작업 파일을 지운다 */
  galleryAdd(input: {
    jobId: string
    originalPath: string
    request: ProtectRequest
    result: ProtectResult
  }): Promise<GalleryItem>
  galleryRemove(id: string): Promise<void>
  devDeepfakeCheck(req: DeepfakeRequest): Promise<Result<DeepfakeResult>>
  /** 화면 배율을 한 단계 바꾼다(돋보기 버튼). 바뀐 퍼센트를 돌려준다 */
  zoomStep(action: 'in' | 'out' | 'reset'): Promise<number>
  /** 지금 사용자 배율(퍼센트) */
  zoomGet(): Promise<number>
  /** 키보드(Ctrl +/-/0)로 배율이 바뀔 때 퍼센트를 받는다 */
  onZoom(cb: (percent: number) => void): () => void
}
