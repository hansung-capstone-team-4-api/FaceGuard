import type { ModelStatus } from '../../../shared/types'
import Icon from './Icon'
import ShieldCanvas from './ShieldCanvas'

interface Props {
  /** 엔진 GET /models. 아직 못 받았으면 null */
  models: ModelStatus | null
  onDownload: () => void
}

const mb = (bytes: number): string => `${Math.round(bytes / 1e6)}MB`

// 사용 시나리오 ① 첫 실행 — 사용자 PC에 AI 모델이 없으면 받는다 (위키 specs/app-start)
export default function SetupScreen({ models, onDownload }: Props): React.JSX.Element {
  const d = models?.download
  const missing = models ? models.files.filter((f) => !f.present).length : 0
  const percent = d && d.totalBytes ? Math.min(100, (d.doneBytes / d.totalBytes) * 100) : 0
  return (
    <section
      className="page content-page"
      style={{ display: 'flex', alignItems: 'center', minHeight: '100%' }}
    >
      <div className="model-box">
        <div className="eyebrow">FIRST LAUNCH / MODEL SETUP</div>
        <div className="model-illus">
          <ShieldCanvas />
        </div>
        <h1>
          처음 사용할 때
          <br />
          보호 모델을 준비합니다.
        </h1>
        <p>
          얼굴 보호에 필요한 AI 모델{models ? ` ${missing}개` : ''}
          {models ? `(약 ${mb(models.downloadBytes)})` : ''}를 내려받습니다.
          <br />
          설치 후에는 사진을 외부로 전송하지 않고 이 PC 안에서만 처리합니다.
        </p>
        {models && d && (
          <>
            <div className="setup-row">
              <span>AI 보호 모델</span>
              <span>약 {mb(models.downloadBytes)}</span>
            </div>
            {d.state === 'running' ? (
              <>
                <div className="downbar">
                  <div style={{ width: `${percent}%` }} />
                </div>
                <div className="setup-progress">
                  <span>
                    다운로드 중 · {d.file} · {mb(d.doneBytes)} / {mb(d.totalBytes)}
                  </span>
                  <span>{Math.floor(percent)}%</span>
                </div>
              </>
            ) : (
              <>
                {d.state === 'failed' && <p className="setup-error">{d.error}</p>}
                <button className="btn primary" onClick={onDownload}>
                  {d.state === 'failed' ? '다시 받기' : '모델 다운로드'}{' '}
                  <Icon name="arrow" size={16} />
                </button>
              </>
            )}
          </>
        )}
        {!models && <p className="hint">모델 상태를 확인하는 중입니다.</p>}
      </div>
    </section>
  )
}
