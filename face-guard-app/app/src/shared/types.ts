import type { components } from './engine-api'

// main과 renderer가 함께 쓰는 계약. 엔진 API의 정본은 위키 architecture/backend.md(설명)와
// engine/openapi.json(요청·응답 모양, Swagger /docs),
// 화면·IPC의 정본은 architecture/frontend.md다. 바꾸면 위키부터 고친다.
// 엔진 응답 모양은 openapi.json에서 만든 engine-api.ts(pnpm gen:api)에서 가져온다 — 여기서 손으로 쓰지 않는다.
type Schemas = components['schemas']

export type Strength = NonNullable<Schemas['ProtectBody']['strength']>

export const STRENGTHS: { id: Strength; label: string }[] = [
  { id: 'low', label: '약' },
  { id: 'normal', label: '보통' },
  { id: 'high', label: '강' }
]

/** 게시 크기. null이면 원본 크기 유지 (정책: 기본 긴 변 1440px) */
export type LongSide = 1440 | null

/** 엔진 오류 (backend.md § 오류 코드) */
export type EngineErrorInfo = Schemas['ErrorInfo']

/** IPC로 오류 코드를 잃지 않도록 성공·실패를 값으로 돌려준다. */
export type Result<T> = { ok: true; data: T } | { ok: false; error: EngineErrorInfo }

export type EngineHealth = Schemas['Health']

/** 엔진 GET /models — 사용자 PC에 받을 모델과 내려받기 진행 */
export type ModelStatus = Schemas['ModelStatus']

export interface PickedPhoto {
  path: string
  name: string
  size: number
}

export type Face = Schemas['Face']

export type InspectResult = Schemas['InspectResult']

export interface ProtectRequest {
  path: string
  strength: Strength
  posting: { longSide: LongSide; jpegQuality: number }
}

export type Stage = Schemas['Progress']['stage']

export type ProtectProgress = Schemas['Progress']

export type Metrics = Schemas['Metrics']

export const GRADE_LABEL: Record<Metrics['grade'], string> = {
  same: '거의 같음',
  slight: '약간 다름',
  visible: '눈에 띔'
}

export type ProtectResult = Schemas['ProtectResult']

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

export interface SwapResult {
  imagePath: string
  similarityToPerson: number | null
  /** similarityToPerson ≥ threshold → 원래 인물로 인식됨. 얼굴을 못 찾으면 null */
  samePerson: boolean | null
}

/** 개발자 모드 전용(POST /dev/deepfake-check) — openapi.json에 없어서 손으로 쓴다. 모양은 엔진 schemas.py DeepfakeResult */
export interface DeepfakeResult {
  model: string
  metric: string
  threshold: number
  original: SwapResult
  protected: SwapResult
}
