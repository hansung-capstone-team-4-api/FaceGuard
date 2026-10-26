import type {
  DeepfakeRequest,
  DeepfakeResult,
  EngineHealth,
  GalleryItem,
  InspectResult,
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
  photoPick: 'photo:pick',
  photoInspect: 'photo:inspect',
  protectStart: 'protect:start',
  imageLoad: 'image:load',
  resultSave: 'result:save',
  galleryList: 'gallery:list',
  galleryAdd: 'gallery:add',
  galleryRemove: 'gallery:remove',
  devDeepfakeCheck: 'dev:deepfake-check',
  // main → renderer (event)
  protectProgress: 'protect:progress',
  protectDone: 'protect:done'
} as const

/** preload가 `window.api`로 노출하는 타입. renderer는 이것만 쓴다. */
export interface Api {
  /** 엔진 GET /health. 엔진이 아직 안 떴으면 ok:false */
  engineStatus(): Promise<Result<EngineHealth>>
  /** 파일 선택 창 (JPG·PNG). 취소하면 null */
  pickPhoto(): Promise<PickedPhoto | null>
  inspect(path: string): Promise<Result<InspectResult>>
  /** 보호 처리를 시작한다. 진행은 onProgress, 끝은 onDone으로 온다. 반환값은 jobId */
  startProtect(req: ProtectRequest): Promise<Result<string>>
  onProgress(cb: (jobId: string, p: ProtectProgress) => void): () => void
  onDone(cb: (jobId: string, r: Result<ProtectResult>) => void): () => void
  /** 로컬 이미지 파일을 화면에 띄울 data URL로 */
  loadImage(path: string): Promise<string>
  /** 저장 창을 띄우고 게시본을 복사한다. 저장한 경로, 취소하면 null */
  saveResult(postedPath: string, suggestedName: string): Promise<string | null>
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
}
