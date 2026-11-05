// main과 renderer가 함께 쓰는 계약. 엔진 API의 정본은 위키 architecture/backend.md(설명)와
// engine/openapi.json(요청·응답 모양, Swagger /docs),
// 화면·IPC의 정본은 architecture/frontend.md다. 바꾸면 위키부터 고친다.

export type Strength = 'low' | 'normal' | 'high'

export const STRENGTHS: { id: Strength; label: string }[] = [
  { id: 'low', label: '약' },
  { id: 'normal', label: '보통' },
  { id: 'high', label: '강' }
]

/** 게시 크기. null이면 원본 크기 유지 (정책: 기본 긴 변 1440px) */
export type LongSide = 1440 | null

/** 엔진 오류 (backend.md § 오류 코드) */
export interface EngineErrorInfo {
  code: string
  message: string
}

/** IPC로 오류 코드를 잃지 않도록 성공·실패를 값으로 돌려준다. */
export type Result<T> = { ok: true; data: T } | { ok: false; error: EngineErrorInfo }

export interface EngineHealth {
  status: 'ok'
  engineVersion: string
  device: 'cpu' | 'cuda'
  noise: {
    backend: 'onnx' | 'optimize' | 'none'
    generatorVersion: string | null
    sha256: string | null
  }
  devTools: boolean
  /** 첫 실행 때 받을 AI 모델이 다 있는지 (GET /models에서 자세히) */
  models: { ready: boolean }
}

/** 엔진 GET /models — 사용자 PC에 받을 모델과 내려받기 진행 */
export interface ModelStatus {
  ready: boolean
  /** 아직 없는 파일을 받는 데 필요한 바이트 수 */
  downloadBytes: number
  files: { label: string; bytes: number; present: boolean }[]
  download: {
    state: 'idle' | 'running' | 'done' | 'failed'
    doneBytes: number
    totalBytes: number
    file: string | null
    error: string | null
  }
}

export interface PickedPhoto {
  path: string
  name: string
  size: number
}

export interface Face {
  box: [number, number, number, number]
  score: number
  landmarks: [number, number][]
}

export interface InspectResult {
  image: { width: number; height: number; format: string; sizeBytes: number }
  faces: Face[]
  selected: number | null
  issues: EngineErrorInfo[]
  /** HEIC처럼 창에 바로 못 띄우는 사진의 화면용 JPEG 사본 */
  previewPath?: string
}

export interface ProtectRequest {
  path: string
  strength: Strength
  posting: { longSide: LongSide; jpegQuality: number }
}

export type Stage = 'detect' | 'noise' | 'post' | 'check'

export interface ProtectProgress {
  stage: Stage
  /** 0~1 */
  ratio: number
  message: string
}

export interface Metrics {
  psnr: number
  ssim: number
  lpips: number
  grade: 'same' | 'slight' | 'visible'
}

export const GRADE_LABEL: Record<Metrics['grade'], string> = {
  same: '거의 같음',
  slight: '약간 다름',
  visible: '눈에 띔'
}

export interface ProtectResult {
  protectedPath: string
  postedPath: string
  originalPostedPath: string
  face: { box: [number, number, number, number] }
  metrics: Metrics
  strengthUsed: Strength
  retries: number
  noise: { backend: string; seconds: number }
}

/** 갤러리 항목 하나. 파일은 앱 데이터 폴더 gallery/<id>/ 아래에 있다 */
export interface GalleryItem {
  id: string
  originalName: string
  createdAt: string
  strengthUsed: Strength
  posting: { longSide: LongSide; jpegQuality: number }
  metrics: Metrics
  engineVersion: string
  noiseBackend: string
  originalPath: string
  postedPath: string
  originalPostedPath: string
}

export interface DeepfakeRequest {
  originalPostedPath: string
  protectedPostedPath: string
  targetPath: string
}

export interface DeepfakeResult {
  model: string
  metric: string
  original: { imagePath: string; similarityToPerson: number | null }
  protected: { imagePath: string; similarityToPerson: number | null }
}
