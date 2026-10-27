interface Props {
  onOpen: () => void
  onGallery: () => void
  busy: boolean
}

// 사용 시나리오 ① — 시작 화면 (위키 specs/app-start)
export default function StartScreen({ onOpen, onGallery, busy }: Props): React.JSX.Element {
  return (
    <section className="center">
      <div className="hero">
        <h2>공개하기 전에, 얼굴을 보호하세요</h2>
        <p className="muted">
          사진은 이 PC 밖으로 나가지 않아요. 보호한 사진으로 얼굴 합성을 하면 원래 인물 대신 가상
          인물이 나오도록 만들어요.
        </p>
        <div className="actions">
          <button className="primary" onClick={onOpen} disabled={busy}>
            사진 열기
          </button>
          <button onClick={onGallery}>갤러리</button>
        </div>
        <p className="muted small">
          사진을 이 창으로 끌어다 놓아도 돼요 · JPG·PNG · 30MB 이하 · 얼굴 1개 기준
        </p>
      </div>
    </section>
  )
}
