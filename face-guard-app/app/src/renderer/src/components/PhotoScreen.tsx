import type { InspectResult, LongSide, Strength } from '../../../shared/types'
import { STRENGTHS } from '../../../shared/types'
import Icon from './Icon'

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
}

// 사용 시나리오 ③ — 사진 확인 (위키 specs/photo-open)
export default function PhotoScreen(props: Props): React.JSX.Element {
  const { image, faces, selected, issues } = props.inspect
  return (
    <section className="page content-page">
      <div className="page-head">
        <div>
          <div className="eyebrow">02 / PHOTO SETUP</div>
          <h1>사진 확인</h1>
          <p>얼굴 영역과 보호 옵션을 확인하세요.</p>
        </div>
        <div className="flow-chip">1 / 3 · 사진 확인</div>
      </div>
      <div className="workgrid">
        <div className="stage">
          <div className="stage-head">
            <span>사진 미리보기</span>
            <span>얼굴 {faces.length}개 검출</span>
          </div>
          <div className="photo-area">
            <div className="photo-frame">
              <img src={props.imageUrl} alt={props.name} />
              {faces.map((f, i) => (
                <div
                  key={i}
                  className={i === selected ? 'face-rect' : 'face-rect other'}
                  style={{
                    left: `${(f.box[0] / image.width) * 100}%`,
                    top: `${(f.box[1] / image.height) * 100}%`,
                    width: `${(f.box[2] / image.width) * 100}%`,
                    height: `${(f.box[3] / image.height) * 100}%`
                  }}
                >
                  {i === selected && (
                    <>
                      <i className="corner tl" />
                      <i className="corner tr" />
                      <i className="corner bl" />
                      <i className="corner br" />
                    </>
                  )}
                </div>
              ))}
            </div>
            {selected !== null && selected !== undefined && faces.length > 0 && (
              <div className="face-tag">
                <Icon name="check" size={12} /> 보호할 얼굴 선택됨
              </div>
            )}
          </div>
          <div className="stage-foot">
            <span>{props.name}</span>
            <span>선택한 얼굴</span>
          </div>
        </div>
        <div className="settings-panel">
          <div className="panel-heading">{props.name}</div>
          <div className="panel-sub">
            {image.width}×{image.height} · {image.format} ·{' '}
            {image.sizeBytes < 1024 * 1024
              ? `${Math.max(1, Math.round(image.sizeBytes / 1024))}KB`
              : `${(image.sizeBytes / 1024 / 1024).toFixed(1)}MB`}
          </div>
          {issues.map((it) => (
            <p key={it.code} className="notice">
              {it.message}
            </p>
          ))}
          <div className="panel-section">
            <div className="panel-title">보호 강도</div>
            <div className="select-row">
              {STRENGTHS.map((s) => (
                <button
                  key={s.id}
                  className={props.strength === s.id ? 'choice selected' : 'choice'}
                  onClick={() => props.onStrength(s.id)}
                >
                  {s.label}
                  {s.id === 'low' && <div className="choice-sub">기본</div>}
                </button>
              ))}
            </div>
            <p className="hint">강도를 높일수록 사진의 변화가 더 눈에 띌 수 있습니다.</p>
          </div>
          <div className="panel-section">
            <div className="panel-title">게시 크기</div>
            <label className="radio-row">
              <input
                type="radio"
                name="size"
                checked={props.longSide === 1440}
                onChange={() => props.onLongSide(1440)}
              />
              긴 변 1,440px <span className="radio-note">권장</span>
            </label>
            <label className="radio-row">
              <input
                type="radio"
                name="size"
                checked={props.longSide === null}
                onChange={() => props.onLongSide(null)}
              />
              원본 크기 유지
            </label>
            {props.longSide === null && (
              <p className="hint">
                보호 효과는 긴 변 1,440px 사진으로 확인했습니다. 원본 크기로 올리면 효과가 다를 수
                있습니다.
              </p>
            )}
          </div>
          <div className="panel-bottom">
            <button className="btn sm" onClick={props.onBack}>
              다른 사진
            </button>
            <button className="btn primary" onClick={props.onProtect}>
              보호하기 <Icon name="arrow" size={16} />
            </button>
          </div>
        </div>
      </div>
    </section>
  )
}
