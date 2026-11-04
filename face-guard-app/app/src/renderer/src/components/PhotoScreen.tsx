import type { InspectResult, LongSide, Strength } from '../../../shared/types'
import { STRENGTHS } from '../../../shared/types'

interface Props {
  name: string
  imageUrl: string
  inspect: InspectResult
  strength: Strength
  longSide: LongSide
  onStrength: (s: Strength) => void
  onLongSide: (l: LongSide) => void
  onProtect: () => void
  onBack: () => void
  onHome: () => void
}

// 사용 시나리오 ③ — 사진 확인 (위키 specs/photo-open)
export default function PhotoScreen(props: Props): React.JSX.Element {
  const { image, faces, selected, issues } = props.inspect
  return (
    <section className="split">
      <div className="stage">
        <div className="photo">
          <img src={props.imageUrl} alt={props.name} />
          <svg viewBox={`0 0 ${image.width} ${image.height}`} preserveAspectRatio="none">
            {faces.map((f, i) => (
              <rect
                key={i}
                className={i === selected ? 'face selected' : 'face'}
                x={f.box[0]}
                y={f.box[1]}
                width={f.box[2]}
                height={f.box[3]}
              />
            ))}
          </svg>
        </div>
      </div>
      <aside className="side">
        <h2>{props.name}</h2>
        <p className="muted small">
          {image.width}×{image.height} · {image.format} ·{' '}
          {(image.sizeBytes / 1024 / 1024).toFixed(1)}MB
        </p>
        {issues.map((it) => (
          <p key={it.code} className="notice">
            {it.message}
          </p>
        ))}
        <fieldset className="choice">
          <legend>보호 강도</legend>
          {STRENGTHS.map((s) => (
            <label key={s.id}>
              <input
                type="radio"
                name="strength"
                checked={props.strength === s.id}
                onChange={() => props.onStrength(s.id)}
              />
              {s.label}
            </label>
          ))}
        </fieldset>
        <fieldset className="choice">
          <legend>게시 크기</legend>
          <label>
            <input
              type="radio"
              name="size"
              checked={props.longSide === 1440}
              onChange={() => props.onLongSide(1440)}
            />
            긴 변 1,440px (권장)
          </label>
          <label>
            <input
              type="radio"
              name="size"
              checked={props.longSide === null}
              onChange={() => props.onLongSide(null)}
            />
            원본 크기 유지
          </label>
          {props.longSide === null && (
            <p className="muted small">
              보호 효과는 긴 변 1,440px 사진으로 확인했어요. 원본 크기로 올리면 효과가 다를 수
              있어요.
            </p>
          )}
        </fieldset>
        <div className="actions">
          <button className="primary" onClick={props.onProtect}>
            보호하기
          </button>
          <button onClick={props.onBack}>다른 사진</button>
          <button onClick={props.onHome}>처음으로</button>
        </div>
      </aside>
    </section>
  )
}
