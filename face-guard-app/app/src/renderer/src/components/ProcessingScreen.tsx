import type { ProtectProgress, Stage } from '../../../shared/types'
import Icon from './Icon'
import ShieldCanvas from './ShieldCanvas'

const STAGES: { id: Stage; label: string }[] = [
  { id: 'detect', label: '얼굴 검출' },
  { id: 'noise', label: '보호 노이즈' },
  { id: 'post', label: '게시용 변환' },
  { id: 'check', label: '화질 검사' }
]

// 사용 시나리오 ④ — 처리 중 (위키 specs/protect). 진행률·단계는 엔진이 보내는 실제 값이다.
export default function ProcessingScreen({
  progress,
  cancelling,
  onCancel
}: {
  progress: ProtectProgress | null
  cancelling: boolean
  onCancel: () => void
}): React.JSX.Element {
  const idx = Math.max(
    0,
    STAGES.findIndex((s) => s.id === progress?.stage)
  )
  const percent = Math.min(100, Math.max(0, (progress?.ratio ?? 0) * 100))
  return (
    <section className="page process-page">
      <div className="process-inner">
        <div className="process-visual">
          <ShieldCanvas />
        </div>
        <div className="eyebrow" style={{ marginBottom: 12 }}>
          03 / PROTECTING IMAGE
        </div>
        <h1>사진을 처리하고 있습니다.</h1>
        <p>
          {cancelling
            ? '취소하는 중입니다.'
            : (progress?.message ?? '엔진에 작업을 보내는 중입니다.')}
        </p>
        <div className="steps">
          {STAGES.map((s, i) => (
            <div key={s.id} className={i < idx ? 'step done' : i === idx ? 'step current' : 'step'}>
              <div className="step-circle">
                {i < idx ? <Icon name="check" size={14} /> : String(i + 1).padStart(2, '0')}
              </div>
              <span>{s.label}</span>
            </div>
          ))}
        </div>
        <div className="bar-wrap">
          <div className="bar-fill" style={{ width: `${percent}%` }} />
        </div>
        <div className="pct-line">
          <span>{STAGES[idx].label} 진행 중</span>
          <span>{Math.floor(percent)}%</span>
        </div>
        <button
          className="btn sm"
          style={{ marginTop: 28 }}
          onClick={onCancel}
          disabled={cancelling}
        >
          취소
        </button>
      </div>
    </section>
  )
}
