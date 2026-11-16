import Icon from './Icon'

// FACE GUARD 소개 (UI 시안 pageAbout). 설명 문구는 사실만 쓴다 — 보호 효과는 모델·환경에 따라 다르다.
export default function AboutScreen({ onHome }: { onHome: () => void }): React.JSX.Element {
  return (
    <section className="page content-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">INFORMATION / FACE GUARD</div>
          <h1>FACE GUARD 소개</h1>
          <p>딥페이크 합성에 대비한 얼굴 사진 보호 도구입니다.</p>
        </div>
      </div>
      <div className="info-grid">
        <div className="info-card">
          <div className="eyebrow">01 — PURPOSE</div>
          <h3>사진 공개 전 보호</h3>
          <p>
            사진에 눈에 잘 띄지 않는 변화를 적용해 얼굴 합성에 이용되는 것을 어렵게 만드는 기술을
            개발하고 있습니다. 보호 효과는 사용하는 모델과 환경에 따라 달라질 수 있습니다.
          </p>
        </div>
        <div className="info-card">
          <div className="eyebrow">02 — PRIVACY</div>
          <h3>사진은 외부로 전송되지 않습니다.</h3>
          <p>
            사진을 분석하고 보호하는 과정은 사용자의 PC 안에서 실행되도록 설계되어 있습니다. 처음
            실행할 때 필요한 AI 모델은 별도로 다운로드합니다.
          </p>
        </div>
        <div className="info-card">
          <div className="eyebrow">03 — WORKFLOW</div>
          <h3>사진 선택 → 보호 → 저장</h3>
          <p>
            사진을 불러온 후 얼굴을 확인하고 보호 강도와 게시 크기를 선택합니다. 결과 화면에서
            원본과 비교한 뒤 저장할 수 있습니다.
          </p>
        </div>
        <div className="info-card">
          <div className="eyebrow">04 — QUALITY</div>
          <h3>화질과 보호 강도</h3>
          <p>
            보호 강도에 따라 사진의 변화 정도가 달라질 수 있습니다. 처리 결과를 원본과 비교한 뒤
            저장할 수 있습니다.
          </p>
        </div>
      </div>
      <div style={{ marginTop: 25 }}>
        <button className="btn primary" onClick={onHome}>
          홈으로 <Icon name="arrow" size={15} />
        </button>
      </div>
    </section>
  )
}
