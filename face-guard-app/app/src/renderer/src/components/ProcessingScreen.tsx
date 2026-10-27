import type { ProtectProgress, Stage } from '../../../shared/types'

const STAGES: { id: Stage; label: string }[] = [
  { id: 'detect', label: '얼굴 검출' },
  { id: 'noise', label: '보호 노이즈' },
  { id: 'post', label: '게시용 변환' },
  { id: 'check', label: '화질 검사' }
]

// 사용 시나리오 ④ — 처리 중 (위키 specs/protect)
export default function ProcessingScreen({
  progress,
  cancelling,
  onCancel
}: {
  progress: ProtectProgress | null
  cancelling: boolean
  onCancel: () => void
}): React.JSX.Element {
  const current = STAGES.findIndex((s) => s.id === progress?.stage)
  return (
    <section className="center">
      <div className="hero">
        <h2>보호하는 중</h2>
        <ol className="stages">
          {STAGES.map((s, i) => (
            <li key={s.id} className={i < current ? 'done' : i === current ? 'now' : ''}>
              {s.label}
            </li>
          ))}
        </ol>
        <progress max={1} value={progress?.ratio ?? 0} />
        <p className="muted small">
          {cancelling ? '취소하는 중' : (progress?.message ?? '엔진에 작업을 보내는 중')}
        </p>
        <div className="actions">
          <button onClick={onCancel} disabled={cancelling}>
            취소
          </button>
        </div>
      </div>
    </section>
  )
}
