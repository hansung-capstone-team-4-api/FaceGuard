import { useEffect, useRef, useState } from 'react'
import type { DeepfakeResult, Metrics, Strength, SwapResult } from '../../../shared/types'
import { GRADE_LABEL, STRENGTHS } from '../../../shared/types'
import Icon from './Icon'

interface Props {
  title: string
  originalUrl: string
  protectedUrl: string
  metrics: Metrics
  strengthUsed: Strength
  retries?: number
  onSave: () => void
  onWeaker?: () => void
  onNew: () => void
  /** 갤러리에서 연 결과일 때만 있다 */
  onBack?: () => void
  /** 딥페이크 확인용 합성 모델이 이 PC에 있을 때만 있다(엔진 /health의 deepfakeCheck, 0.2.1) */
  devCheck?: () => Promise<{
    result: DeepfakeResult
    originalUrl: string
    protectedUrl: string
  } | null>
}

const GRADE_NOTE: Record<Metrics['grade'], string> = {
  same: '원본과 눈에 띄는 차이가 적습니다.',
  slight: '자세히 보면 차이가 보일 수 있습니다.',
  visible: '차이가 눈에 띕니다. 강도를 낮춰 다시 처리해 보세요.'
}

// 합성 결과 얼굴이 원래 인물로 인식됐는지(SFace 임계값 기준)를 한눈에 보이게 한다 — 시연용(0.2.0)
function Verdict({ r }: { r: SwapResult }): React.JSX.Element {
  if (r.samePerson === null || r.similarityToPerson === null) {
    return <span className="verdict">합성 결과에서 얼굴을 찾지 못함</span>
  }
  return (
    <span className={r.samePerson ? 'verdict same' : 'verdict different'}>
      {r.samePerson ? '원래 인물로 인식됨' : '다른 사람으로 인식됨'} · 유사도{' '}
      {r.similarityToPerson.toFixed(2)}
    </span>
  )
}

// 사용 시나리오 ⑤ — 결과 확인과 차이 지표 (위키 specs/difference-metrics, specs/deepfake-check)
export default function ResultScreen(p: Props): React.JSX.Element {
  // 0~100: 비교선의 위치. 왼쪽은 원본, 오른쪽은 보호 사진
  const [split, setSplit] = useState(50)
  const [metricOpen, setMetricOpen] = useState(false)
  const [dev, setDev] = useState<Awaited<ReturnType<NonNullable<Props['devCheck']>>>>(null)
  const [devBusy, setDevBusy] = useState(false)
  // 딥페이크 결과는 오른쪽 좁은 칸 대신 화면 가운데에 크게 띄운다(시연의 핵심 장면, 0.2.4)
  const [dfOpen, setDfOpen] = useState(false)
  const dragging = useRef(false)
  const strengthLabel = STRENGTHS.find((s) => s.id === p.strengthUsed)?.label

  async function runDev(): Promise<void> {
    if (!p.devCheck) return
    setDevBusy(true)
    try {
      const r = await p.devCheck()
      setDev(r)
      if (r) setDfOpen(true)
    } finally {
      setDevBusy(false)
    }
  }

  useEffect(() => {
    if (!dfOpen) return
    const close = (e: KeyboardEvent): void => {
      if (e.key === 'Escape') setDfOpen(false)
    }
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [dfOpen])

  function move(e: React.PointerEvent<HTMLDivElement>): void {
    const rect = e.currentTarget.getBoundingClientRect()
    setSplit(Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)))
  }

  return (
    <section className="page content-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">04 / RESULT</div>
          <h1>처리가 끝났습니다.</h1>
          <p>사진을 비교한 뒤 저장할 수 있습니다.</p>
        </div>
        <div className="flow-chip">3 / 3 · 결과 확인</div>
      </div>
      <div className="workgrid result-workgrid">
        <div className="stage">
          <div className="stage-head">
            <span>전후 비교</span>
            <span>드래그하여 비교</span>
          </div>
          <div className="photo-area">
            <div
              className="compare"
              onPointerDown={(e) => {
                dragging.current = true
                e.currentTarget.setPointerCapture(e.pointerId)
                move(e)
              }}
              onPointerMove={(e) => dragging.current && move(e)}
              onPointerUp={() => (dragging.current = false)}
              onPointerCancel={() => (dragging.current = false)}
            >
              <div className="compare-stack">
                <div className="cmp-base">
                  <img src={p.protectedUrl} alt="보호 게시본" />
                </div>
                <div className="cmp-top" style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}>
                  <img src={p.originalUrl} alt="원본 게시본" />
                </div>
                <div className="cmp-rule" style={{ left: `${split}%` }} />
                <div className="cmp-knob" style={{ left: `${split}%` }}>
                  ‹ ›
                </div>
              </div>
              <div className="cmp-label left">원본</div>
              <div className="cmp-label right">보호 사진</div>
            </div>
          </div>
          <div className="stage-foot">
            <span>원본</span>
            <input
              className="cmp-range"
              aria-label="원본과 보호 사진 비교"
              type="range"
              min={0}
              max={100}
              value={split}
              onChange={(e) => setSplit(Number(e.target.value))}
            />
            <span>보호 사진</span>
          </div>
        </div>
        <div className="settings-panel">
          <div className="panel-heading">결과</div>
          <div className="panel-sub">{p.title}</div>
          <div className={`result-grade ${p.metrics.grade}`}>
            <small>원본과의 차이</small>
            <strong>{GRADE_LABEL[p.metrics.grade]}</strong>
            <p>{GRADE_NOTE[p.metrics.grade]}</p>
          </div>
          <button className="details-toggle" onClick={() => setMetricOpen(!metricOpen)}>
            화질 지표 <Icon name="chevron" size={14} />
          </button>
          {metricOpen && (
            <>
              <div className="metric">
                <span>LPIPS</span>
                <span>{p.metrics.lpips.toFixed(3)}</span>
              </div>
              <div className="metric">
                <span>PSNR</span>
                <span>{p.metrics.psnr.toFixed(1)} dB</span>
              </div>
              <div className="metric">
                <span>SSIM</span>
                <span>{p.metrics.ssim.toFixed(3)}</span>
              </div>
              <div className="metric">
                <span>강도</span>
                <span>
                  {strengthLabel}
                  {p.retries ? ` (화질 때문에 ${p.retries}번 낮춤)` : ''}
                </span>
              </div>
              <p className="hint">
                얼굴 영역을 게시용 조건으로 바꾼 뒤 원본 게시본과 비교한 값입니다.
              </p>
            </>
          )}
          {p.devCheck && (
            <div className="panel-section dev">
              <div className="panel-title">딥페이크 확인</div>
              <button className="btn sm" onClick={runDev} disabled={devBusy}>
                {devBusy ? '합성 중…' : '합성 대상 사진 고르고 합성해 보기'}
              </button>
              {dev && (
                <div className="df-summary">
                  <div>
                    원본 사진으로 합성 <Verdict r={dev.result.original} />
                  </div>
                  <div>
                    보호 사진으로 합성 <Verdict r={dev.result.protected} />
                  </div>
                  <button className="btn sm" onClick={() => setDfOpen(true)}>
                    결과 크게 보기
                  </button>
                </div>
              )}
            </div>
          )}
          <div className="panel-bottom">
            <button className="btn primary" onClick={p.onSave}>
              <Icon name="download" size={16} /> 사진 저장
            </button>
            {p.onWeaker && (
              <button className="btn sm" onClick={p.onWeaker}>
                약하게 다시
              </button>
            )}
            {p.onBack ? (
              <button className="btn sm" onClick={p.onBack}>
                갤러리로
              </button>
            ) : (
              <button className="btn sm" onClick={p.onNew}>
                새 사진
              </button>
            )}
          </div>
        </div>
      </div>
      {dev && dfOpen && (
        <div
          className="df-overlay"
          role="dialog"
          aria-label="딥페이크 확인 결과"
          onClick={() => setDfOpen(false)}
        >
          <div className="df-modal" onClick={(e) => e.stopPropagation()}>
            <div className="df-head">
              <div>
                <div className="eyebrow">DEEPFAKE CHECK</div>
                <h2>딥페이크 확인</h2>
              </div>
              <button className="btn sm" onClick={() => setDfOpen(false)}>
                닫기
              </button>
            </div>
            <div className="df-pair">
              <figure>
                <img src={dev.originalUrl} alt="원본으로 합성" />
                <figcaption>
                  원본 사진으로 합성
                  <Verdict r={dev.result.original} />
                </figcaption>
              </figure>
              <figure>
                <img src={dev.protectedUrl} alt="보호 사진으로 합성" />
                <figcaption>
                  보호 사진으로 합성
                  <Verdict r={dev.result.protected} />
                </figcaption>
              </figure>
            </div>
            <p className="hint">
              {dev.result.model} 합성 · 얼굴 인식기(SFace) 유사도 {dev.result.threshold} 이상이면
              같은 사람으로 판정합니다. 한 장 확인이며 보호율이 아닙니다.
            </p>
          </div>
        </div>
      )}
    </section>
  )
}
