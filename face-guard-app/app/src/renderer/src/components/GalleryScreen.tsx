import { useEffect, useState } from 'react'
import type { GalleryItem } from '../../../shared/types'
import { GRADE_LABEL } from '../../../shared/types'

interface Props {
  items: GalleryItem[]
  onOpen: (item: GalleryItem) => void
  onRemove: (item: GalleryItem) => void
  onBack: () => void
}

// 사용 시나리오 ⑦ — 갤러리 (위키 specs/save-and-gallery)
export default function GalleryScreen({
  items,
  onOpen,
  onRemove,
  onBack
}: Props): React.JSX.Element {
  const [thumbs, setThumbs] = useState<Record<string, string>>({})

  useEffect(() => {
    let alive = true
    for (const it of items) {
      if (thumbs[it.id]) continue
      window.api.loadImage(it.postedPath).then((url) => {
        if (alive) setThumbs((t) => ({ ...t, [it.id]: url }))
      })
    }
    return () => {
      alive = false
    }
  }, [items, thumbs])

  return (
    <section className="gallery">
      <div className="gallery-head">
        <h2>갤러리</h2>
        <span className="muted small">이 PC에만 저장돼요 · {items.length}장</span>
        <button onClick={onBack}>돌아가기</button>
      </div>
      {items.length === 0 ? (
        <p className="muted">아직 보호한 사진이 없어요.</p>
      ) : (
        <ul className="grid">
          {items.map((it) => (
            <li key={it.id}>
              <button className="thumb" onClick={() => onOpen(it)}>
                {thumbs[it.id] ? <img src={thumbs[it.id]} alt={it.originalName} /> : <span />}
              </button>
              <div className="thumb-meta">
                <strong>{it.originalName}</strong>
                <span className="muted small">
                  {new Date(it.createdAt).toLocaleString('ko-KR')} · {GRADE_LABEL[it.metrics.grade]}
                </span>
              </div>
              <button className="ghost" onClick={() => onRemove(it)}>
                삭제
              </button>
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}
