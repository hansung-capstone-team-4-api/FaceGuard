import { useEffect, useRef, useState } from 'react'
import fallback from '../assets/shield-fallback.png'
import { shield3D } from '../lib/shield3d'

// 3D 실드. 화면에서 사라지면 정리 함수가 그리기와 GPU 자원을 돌려준다.
// WebGL을 쓸 수 없으면 같은 모양의 대체 이미지를 보인다.
export default function ShieldCanvas(): React.JSX.Element {
  const ref = useRef<HTMLCanvasElement>(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    const canvas = ref.current
    if (!canvas) return
    const stop = shield3D(canvas)
    if (!stop) setFailed(true)
    return stop ?? undefined
  }, [])

  if (failed) {
    return (
      <img className="hero-3d-fallback" src={fallback} alt="유리와 금속으로 만든 3D 보호 실드" />
    )
  }
  return <canvas ref={ref} className="shield-canvas" aria-label="떠 있는 3D 보호 실드" />
}
