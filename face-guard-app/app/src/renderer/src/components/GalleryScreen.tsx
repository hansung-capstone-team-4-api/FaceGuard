import { useEffect, useState } from 'react'
import type { GalleryItem } from '../../../shared/types'
import { GRADE_LABEL } from '../../../shared/types'
import Icon from './Icon'

interface Props {
  items: GalleryItem[]
  onOpen: (item: GalleryItem) => void
  onRemove: (item: GalleryItem) => void
  onPick: () => void
}

// 사용 시나리오 ⑦ — 갤러리 (위키 specs/save-and-gallery)
export default function GalleryScreen({
  items,
  onOpen,
  onRemove,
  onPick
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
    <section className="page content-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">LIBRARY / LOCAL</div>
          <h1>갤러리</h1>
          <p>이 PC에만 저장됩니다.</p>
        </div>
        <div className="flow-chip">{items.length}장</div>
      </div>
      {items.length === 0 ? (
        <div className="empty">
          <Icon name="images" size={44} />
          <strong>저장한 사진이 없습니다.</strong>
          <p>보호한 사진을 저장하면 이곳에서 확인할 수 있습니다.</p>
          <button className="btn primary" onClick={onPick}>
            사진 선택 <Icon name="arrow" size={16} />
          </button>
        </div>
      ) : (
        <div className="gallery-grid">
          {items.map((it) => (
            <article key={it.id} className="gallery-card">
              {thumbs[it.id] ? (
                <img src={thumbs[it.id]} alt={it.originalName} />
              ) : (
                <div className="gallery-thumb-empty" />
              )}
              <div className="gallery-meta">
                <strong>{it.originalName}</strong>
                <span>
                  {new Date(it.createdAt).toLocaleString('ko-KR')} · {GRADE_LABEL[it.metrics.grade]}
                </span>
                <div style={{ display: 'flex', gap: 8 }}>
                  <button className="btn sm" onClick={() => onOpen(it)}>
                    보기
                  </button>
                  <button className="btn sm" onClick={() => onRemove(it)}>
                    삭제
                  </button>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  )
}
