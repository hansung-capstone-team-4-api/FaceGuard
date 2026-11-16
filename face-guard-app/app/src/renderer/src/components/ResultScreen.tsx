import { useState } from 'react'
import type { DeepfakeResult, Metrics, Strength, SwapResult } from '../../../shared/types'
import { GRADE_LABEL, STRENGTHS } from '../../../shared/types'

interface Props {
  title: string
  originalUrl: string
  protectedUrl: string
  metrics: Metrics
  strengthUsed: Strength
  retries?: number
  saved: string | null
  onSave: () => void
  onWeaker?: () => void
  onNew: () => void
  onHome: () => void
  /** 저장한 뒤: 저장한 파일을 탐색기·Finder에서 보인다 */
  onOpenFolder: () => void
  /** 갤러리에서 연 결과일 때만 있다 */
  onBack?: () => void
  /** 딥페이크 확인용 합성 모델이 이 PC에 있을 때만 있다(엔진 /health의 deepfakeCheck, 0.2.1) */
  devCheck?: () => Promise<{
    result: DeepfakeResult
    originalUrl: string
    protectedUrl: string
  } | null>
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
  // 0~100: 슬라이더를 '보호 사진' 쪽(100)으로 밀수록 보호 사진이 왼쪽부터 넓어진다. 처음엔 보호 사진 전체
  const [split, setSplit] = useState(100)
  const [zoom, setZoom] = useState(false)
  const [dev, setDev] = useState<Awaited<ReturnType<NonNullable<Props['devCheck']>>>>(null)
  const [devBusy, setDevBusy] = useState(false)
  const strengthLabel = STRENGTHS.find((s) => s.id === p.strengthUsed)?.label

  async function runDev(): Promise<void> {
    if (!p.devCheck) return
    setDevBusy(true)
    try {
      setDev(await p.devCheck())
    } finally {
      setDevBusy(false)
    }
  }

  return (
    <section className="split">
      <div className="stage">
        <div className={zoom ? 'compare zoom' : 'compare'}>
          <img src={p.originalUrl} alt="원본 게시본" />
          <img
            className="over"
            src={p.protectedUrl}
            alt="보호 게시본"
            style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
          />
          <span className="divider" style={{ left: `${split}%` }} />
        </div>
        <div className="compare-tools">
          <span className="muted small">원본</span>
          <input
            type="range"
            min={0}
            max={100}
            value={split}
            onChange={(e) => setSplit(Number(e.target.value))}
            aria-label="원본과 보호 사진 비교"
          />
          <span className="muted small">보호 사진</span>
          <button onClick={() => setZoom(!zoom)}>{zoom ? '맞춤 보기' : '확대'}</button>
        </div>
      </div>
      <aside className="side">
        <h2>{p.title}</h2>
        <div className={`grade ${p.metrics.grade}`}>
          <span className="muted small">원본과의 차이</span>
          <strong>{GRADE_LABEL[p.metrics.grade]}</strong>
        </div>
        <dl className="metrics">
          <dt>LPIPS</dt>
          <dd>{p.metrics.lpips.toFixed(3)}</dd>
          <dt>PSNR</dt>
          <dd>{p.metrics.psnr.toFixed(1)} dB</dd>
          <dt>SSIM</dt>
          <dd>{p.metrics.ssim.toFixed(3)}</dd>
          <dt>강도</dt>
          <dd>
            {strengthLabel}
            {p.retries ? ` (화질 때문에 ${p.retries}번 낮춤)` : ''}
          </dd>
        </dl>
        <p className="muted small">
          얼굴 영역을 게시용 조건으로 바꾼 뒤 원본 게시본과 비교한 값이에요.
        </p>
        {p.metrics.grade === 'visible' && p.onWeaker && !p.saved && (
          <p className="notice">차이가 눈에 띄어요. 강도를 낮춰 다시 처리해 보세요.</p>
        )}
        {/* 저장하면 끝: 완료 안내와 다음 갈 곳만 보인다 */}
        {p.saved && (
          <p className="notice">
            <strong>저장했어요</strong>
            <br />
            <span className="muted small">{p.saved}</span>
          </p>
        )}
        <div className="actions">
          {p.saved ? (
            <button className="primary" onClick={p.onOpenFolder}>
              저장한 폴더 열기
            </button>
          ) : (
            <button className="primary" onClick={p.onSave}>
              저장
            </button>
          )}
          {p.onWeaker && !p.saved && <button onClick={p.onWeaker}>약하게 다시</button>}
          <button onClick={p.onNew}>새 사진</button>
          {p.onBack && <button onClick={p.onBack}>갤러리로</button>}
          <button onClick={p.onHome}>처음으로</button>
        </div>
        {p.saved && (
          <button className="ghost small" onClick={p.onSave}>
            다른 곳에 한 번 더 저장
          </button>
        )}
        {p.devCheck && (
          <div className="dev">
            <h2>딥페이크 확인</h2>
            <button onClick={runDev} disabled={devBusy}>
              {devBusy ? '합성 중…' : '합성 대상 사진 고르고 합성해 보기'}
            </button>
            {dev && (
              <>
                <div className="pair">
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
                <p className="muted small">
                  {dev.result.model} 합성 · 얼굴 인식기(SFace) 유사도 {dev.result.threshold}{' '}
                  이상이면 같은 사람으로 판정. 한 장 확인이며 보호율이 아니에요.
                </p>
              </>
            )}
          </div>
        )}
      </aside>
    </section>
  )
}
