import Icon from './Icon'
import ShieldCanvas from './ShieldCanvas'

interface Props {
  onOpen: () => void
  onAbout: () => void
  /** 엔진이 아직 안 떴을 때 */
  busy: boolean
}

const PASTE_KEY = navigator.userAgent.includes('Mac') ? '⌘V' : 'Ctrl+V'

// 사용 시나리오 ① — 시작 화면 (위키 specs/app-start)
export default function StartScreen({ onOpen, onAbout, busy }: Props): React.JSX.Element {
  return (
    <section className="page home">
      <div className="home-hero">
        <div className="hero-copy">
          <div className="eyebrow">PHOTO PRIVACY TOOL &nbsp; / &nbsp; 01</div>
          <h1 className="hero-name">FACE GUARD</h1>
          <p className="hero-summary">사진 속 얼굴을 보호합니다.</p>
          <p className="hero-body">
            사진을 선택하고 보호 강도를 설정하세요.
            <br />
            선택한 얼굴에 보호 처리를 적용합니다.
          </p>
          <div className="home-cta">
            <button className="btn primary" onClick={onOpen} disabled={busy}>
              사진 선택 <Icon name="arrow" size={17} />
            </button>
          </div>
          <p className="drop-hint">
            사진을 이 창으로 끌어다 놓거나 {PASTE_KEY}로 붙여 넣어도 됩니다 · JPG·PNG·HEIC · 30MB
            이하 · 얼굴 1개 기준
          </p>
        </div>
        <div className="hero-object">
          <ShieldCanvas />
          <div className="hero-grid-floor" />
        </div>
      </div>
      <div className="hero-footer">
        <div className="privacy">
          <Icon name="lock" size={19} /> <span>사진은 외부로 전송되지 않습니다.</span>
        </div>
        <button className="foot-link" onClick={onAbout}>
          FACE GUARD 소개 <Icon name="up" size={15} />
        </button>
      </div>
    </section>
  )
}
