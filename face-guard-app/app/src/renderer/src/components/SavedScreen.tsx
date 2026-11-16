import Icon from './Icon'

interface Props {
  /** 저장한 파일 경로 */
  path: string
  onOpenFolder: () => void
  onSaveAgain: () => void
  onNew: () => void
  onGallery: () => void
}

// 사용 시나리오 ⑥ — 저장 완료 (위키 specs/save-and-gallery). 저장하면 끝: 다음 갈 곳만 보인다.
export default function SavedScreen(p: Props): React.JSX.Element {
  return (
    <section className="page content-page">
      <div className="model-box saved-box">
        <div className="saved-mark">
          <Icon name="check" size={34} />
        </div>
        <div className="eyebrow">COMPLETE / SAVED</div>
        <h1>사진을 저장했습니다.</h1>
        <p>보호한 사진을 저장하고 갤러리에 등록했습니다.</p>
        <div className="saved-path">{p.path}</div>
        <div className="saved-actions">
          <button className="btn primary" onClick={p.onOpenFolder}>
            저장한 폴더 열기 <Icon name="folder" size={16} />
          </button>
          <button className="btn" onClick={p.onNew}>
            새 사진 선택
          </button>
          <button className="btn" onClick={p.onGallery}>
            갤러리
          </button>
        </div>
        <button className="example-link" onClick={p.onSaveAgain}>
          다른 곳에 한 번 더 저장
        </button>
      </div>
    </section>
  )
}
