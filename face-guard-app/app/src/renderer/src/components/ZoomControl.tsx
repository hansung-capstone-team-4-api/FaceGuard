import { useEffect, useState } from 'react'

/** 상단 오른쪽 돋보기 +/−: 글자·화면을 더 키우거나 줄인다. Ctrl +/−/0과 같은 배율을 쓴다 */
export default function ZoomControl(): React.JSX.Element {
  const [percent, setPercent] = useState(100)
  useEffect(() => {
    window.api.zoomGet().then(setPercent)
    return window.api.onZoom(setPercent)
  }, [])
  const step = (action: 'in' | 'out' | 'reset'): void => {
    window.api.zoomStep(action).then(setPercent)
  }
  return (
    <div className="zoom" role="group" aria-label="화면 크기 조절">
      <svg
        className="zoom-icon"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth="1.6"
        aria-hidden="true"
      >
        <circle cx="8.5" cy="8.5" r="5.5" />
        <path d="m13 13 4.5 4.5" strokeLinecap="round" />
      </svg>
      <button type="button" onClick={() => step('out')} aria-label="작게" title="작게 (Ctrl −)">
        −
      </button>
      <button
        type="button"
        className="zoom-pct"
        onClick={() => step('reset')}
        title="원래 크기 (Ctrl 0)"
      >
        {percent}%
      </button>
      <button type="button" onClick={() => step('in')} aria-label="크게" title="크게 (Ctrl +)">
        +
      </button>
    </div>
  )
}
