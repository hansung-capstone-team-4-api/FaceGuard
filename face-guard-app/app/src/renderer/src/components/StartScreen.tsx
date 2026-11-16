import type { ModelStatus } from '../../../shared/types'

interface Props {
  onOpen: () => void
  onGallery: () => void
  busy: boolean
  /** 받을 모델이 남아 있으면 상태, 다 있으면 null */
  models: ModelStatus | null
  onDownload: () => void
}

const mb = (bytes: number): string => `${Math.round(bytes / 1e6)}MB`
const PASTE_KEY = navigator.userAgent.includes('Mac') ? '⌘V' : 'Ctrl+V'

// 사용 시나리오 ① — 시작 화면 (위키 specs/app-start). 첫 실행이면 AI 모델 받기부터.
export default function StartScreen({
  onOpen,
  onGallery,
  busy,
  models,
  onDownload
}: Props): React.JSX.Element {
  const d = models?.download
  return (
    <section className="center">
      <div className="hero">
        <h2>공개하기 전에, 얼굴을 보호하세요</h2>
        <p className="muted">
          사진은 이 PC 밖으로 나가지 않아요. 보호한 사진으로 얼굴 합성을 하면 원래 인물 대신 가상
          인물이 나오도록 만들어요.
        </p>
        {models && !models.ready && d && (
          <div className="notice">
            {d.state === 'running' ? (
              <>
                <p>
                  AI 모델 받는 중 · {d.file} · {mb(d.doneBytes)} / {mb(d.totalBytes)}
                </p>
                <progress max={d.totalBytes || 1} value={d.doneBytes} />
              </>
            ) : (
              <>
                <p>
                  처음 한 번 AI 모델 {models.files.filter((f) => !f.present).length}개(
                  {mb(models.downloadBytes)})를 받아야 해요. 받은 뒤에는 인터넷 없이 이 PC 안에서만
                  처리해요.
                </p>
                {d.state === 'failed' && <p className="small">{d.error}</p>}
                <button className="primary" onClick={onDownload}>
                  {d.state === 'failed' ? '다시 받기' : '모델 받기'}
                </button>
              </>
            )}
          </div>
        )}
        <div className="actions">
          <button className="primary" onClick={onOpen} disabled={busy}>
            사진 열기
          </button>
          <button onClick={onGallery}>갤러리</button>
        </div>
        <p className="muted small">
          사진을 이 창으로 끌어다 놓거나 {PASTE_KEY}로 붙여 넣어도 돼요 · JPG·PNG·HEIC · 30MB 이하 ·
          얼굴 1개 기준
        </p>
      </div>
    </section>
  )
}
