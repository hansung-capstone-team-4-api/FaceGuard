import type { EngineHealth, ModelStatus } from '../../../shared/types'

interface Props {
  health: EngineHealth | null
  restarting: boolean
  models: ModelStatus | null
}

// 시스템 화면 — 엔진·모델 상태는 엔진 GET /health, GET /models의 실제 값이다.
export default function SettingsScreen({ health, restarting, models }: Props): React.JSX.Element {
  const engine = health ? '연결됨' : restarting ? '다시 켜는 중' : '켜는 중'
  const ready = !!health?.models.ready
  return (
    <section className="page content-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">PREFERENCES</div>
          <h1>시스템</h1>
          <p>엔진과 모델 상태를 확인할 수 있습니다.</p>
        </div>
      </div>
      <div style={{ maxWidth: 740 }}>
        <div className="setting-item">
          <div>
            <strong>AI 보호 엔진</strong>
            <p>
              {health
                ? `엔진 ${health.engineVersion} · ${
                    health.device === 'cuda'
                      ? 'GPU 사용 (사진 1장 20초 안팎)'
                      : 'CPU 사용 (사진 1장 1~3분)'
                  }`
                : '엔진이 켜질 때까지 기다리고 있습니다.'}
              {health?.devTools ? ` · 노이즈 ${health.noise.backend}` : ''}
            </p>
          </div>
          <span className="setting-tag">{engine}</span>
        </div>
        <div className="setting-item">
          <div>
            <strong>AI 모델</strong>
            <p>
              {!health
                ? '엔진이 켜지면 확인합니다.'
                : ready
                  ? '필요한 AI 모델이 모두 이 PC에 있습니다.'
                  : models
                    ? `받아야 할 모델 ${models.files.filter((f) => !f.present).length}개 · 홈 화면에서 내려받을 수 있습니다.`
                    : '모델 상태를 확인하는 중입니다.'}
            </p>
          </div>
          <span className="setting-tag">
            {!health ? '확인 전' : ready ? '준비됨' : '다운로드 필요'}
          </span>
        </div>
        <div className="setting-item">
          <div>
            <strong>처리 방식</strong>
            <p>선택한 사진을 외부로 보내지 않고 이 PC 안에서 처리합니다.</p>
          </div>
          <span className="setting-tag">로컬 처리</span>
        </div>
        {health?.deepfakeCheck && (
          <div className="setting-item">
            <div>
              <strong>딥페이크 확인</strong>
              <p>합성 모델이 이 PC에 있어 결과 화면에서 합성 확인을 할 수 있습니다.</p>
            </div>
            <span className="setting-tag">사용 가능</span>
          </div>
        )}
        <div className="setting-item">
          <div>
            <strong>버전</strong>
            <p>FACE GUARD</p>
          </div>
          <span className="setting-tag">v{__APP_VERSION__}</span>
        </div>
      </div>
    </section>
  )
}
