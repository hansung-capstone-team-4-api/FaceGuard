import ZoomControl from './components/ZoomControl'
import { useEffect, useRef, useState } from 'react'
import type {
  DeepfakeResult,
  EngineHealth,
  GalleryItem,
  InspectResult,
  LongSide,
  ModelStatus,
  PickedPhoto,
  ProtectProgress,
  ProtectRequest,
  ProtectResult,
  Strength
} from '../../shared/types'
import AboutScreen from './components/AboutScreen'
import GalleryScreen from './components/GalleryScreen'
import Icon, { type IconName } from './components/Icon'
import PhotoScreen from './components/PhotoScreen'
import ProcessingScreen from './components/ProcessingScreen'
import ResultScreen from './components/ResultScreen'
import SavedScreen from './components/SavedScreen'
import SettingsScreen from './components/SettingsScreen'
import SetupScreen from './components/SetupScreen'
import StartScreen from './components/StartScreen'

// 화면 흐름은 위키 specs/README.md의 사용 시나리오 ①~⑧을 따른다.
type Screen =
  'start' | 'photo' | 'processing' | 'result' | 'gallery' | 'gallery-item' | 'settings' | 'about'

// 왼쪽 메뉴: 어느 화면이 어느 메뉴에 속하는지
const NAV: { id: 'home' | 'gallery' | 'settings' | 'about'; icon: IconName; label: string }[] = [
  { id: 'home', icon: 'home', label: '홈' },
  { id: 'gallery', icon: 'images', label: '갤러리' },
  { id: 'settings', icon: 'settings', label: '설정' },
  { id: 'about', icon: 'info', label: 'FACE GUARD 소개' }
]
const WEAKER: Record<Strength, Strength | null> = { high: 'normal', normal: 'low', low: null }

function stem(name: string): string {
  return name.replace(/\.[^.]+$/, '')
}

function App(): React.JSX.Element {
  const [screen, setScreen] = useState<Screen>('start')
  const [health, setHealth] = useState<EngineHealth | null>(null)
  const [restarting, setRestarting] = useState(false)
  const [models, setModels] = useState<ModelStatus | null>(null)
  const [modelsTick, setModelsTick] = useState(0)
  const [notice, setNotice] = useState('')
  // 지금 처리 중인 사진
  const [photo, setPhoto] = useState<PickedPhoto | null>(null)
  const [photoUrl, setPhotoUrl] = useState('')
  const [inspect, setInspect] = useState<InspectResult | null>(null)
  const [strength, setStrength] = useState<Strength>('low')
  const [longSide, setLongSide] = useState<LongSide>(1440)
  const [progress, setProgress] = useState<ProtectProgress | null>(null)
  const [job, setJob] = useState<{
    id: string
    request: ProtectRequest
    result: ProtectResult
  } | null>(null)
  const [urls, setUrls] = useState<{ original: string; protected: string } | null>(null)
  const [saved, setSaved] = useState<string | null>(null)
  // 갤러리
  const [items, setItems] = useState<GalleryItem[]>([])
  const [openItem, setOpenItem] = useState<GalleryItem | null>(null)
  const [dragging, setDragging] = useState(false)
  const [cancelling, setCancelling] = useState(false)
  const jobIdRef = useRef('')
  const pendingRef = useRef<ProtectRequest | null>(null)

  // ① 앱 시작: 엔진이 뜰 때까지 상태를 묻는다 (위키 specs/app-start, 최대 2분 —
  // 설치 뒤 첫 실행은 백신이 엔진 파일을 검사해서 느린 PC에서 30초를 넘길 수 있다).
  // 뜬 뒤에도 3초마다 묻는다 — 엔진이 꺼지면 main이 다시 켜고, 그동안 "엔진 다시 켜는 중"을 보인다
  useEffect(() => {
    let up = false
    let fails = 0
    let timer: ReturnType<typeof setTimeout>
    const check = async (): Promise<void> => {
      const r = await window.api.engineStatus()
      if (r.ok) {
        up = true
        fails = 0
        setHealth(r.data)
        setRestarting(false)
      } else if (up) {
        setHealth(null)
        setRestarting(true)
        if (++fails === 20) setNotice('엔진이 멈췄어요. 앱을 다시 켜 주세요.')
      } else if (++fails >= 120) {
        return setNotice('엔진을 켜지 못했어요. 앱을 다시 켜 주세요.')
      }
      timer = setTimeout(check, up ? 3000 : 1000)
    }
    check()
    return () => clearTimeout(timer)
  }, [])

  // ① 첫 실행: 사용자 PC에 AI 모델이 없으면 받는다 (위키 specs/app-start). 받는 동안 1초마다 진행을 묻는다.
  useEffect(() => {
    if (!health || health.models.ready) return
    let timer: ReturnType<typeof setTimeout>
    const poll = async (): Promise<void> => {
      const r = await window.api.modelsStatus()
      if (!r.ok) return setNotice(r.error.message)
      setModels(r.data)
      if (r.data.ready) {
        const h = await window.api.engineStatus()
        if (h.ok) setHealth(h.data)
        return
      }
      if (r.data.download.state === 'running') timer = setTimeout(poll, 1000)
    }
    poll()
    return () => clearTimeout(timer)
  }, [health, modelsTick])

  async function downloadModels(): Promise<void> {
    setNotice('')
    const r = await window.api.downloadModels()
    if (!r.ok) return setNotice(r.error.message)
    setModels(r.data)
    setModelsTick((t) => t + 1)
  }

  // ④ 진행·완료 알림 구독
  useEffect(() => {
    const offProgress = window.api.onProgress((jobId, p) => {
      if (jobId === jobIdRef.current) setProgress(p)
    })
    const offDone = window.api.onDone(async (jobId, r) => {
      if (jobId !== jobIdRef.current) return
      if (!r.ok) {
        setNotice(r.error.message)
        setScreen('photo')
        return
      }
      const request = pendingRef.current as ProtectRequest
      setJob({ id: jobId, request, result: r.data })
      setUrls({
        original: await window.api.loadImage(r.data.originalPostedPath),
        protected: await window.api.loadImage(r.data.postedPath)
      })
      setSaved(null)
      setScreen('result')
    })
    return () => {
      offProgress()
      offDone()
    }
  }, [])

  // 저장하지 않고 결과를 떠나면 엔진 작업 파일(보호 사진 사본)을 바로 지운다. 저장했으면 갤러리로 옮기며 이미 지웠다
  function discardUnsaved(): void {
    if (job && !saved) window.api.discardResult(job.id)
    setJob(null)
  }

  // 저장하지 않은 결과를 두고 다른 화면으로 갈 때 한 번 묻는다 (처리 중에는 이동 버튼을 막는다)
  async function okToLeave(): Promise<boolean> {
    if (screen !== 'result' || !job || saved) return true
    return window.api.confirmLeave()
  }

  // 처음으로: 위쪽 "페이스가드" 제목, 사진 확인·결과 화면의 "처음으로" 버튼
  async function goHome(): Promise<void> {
    if (screen === 'processing' || !(await okToLeave())) return
    discardUnsaved()
    setNotice('')
    setScreen('start')
  }

  // 설정·소개 화면으로: 갤러리로 갈 때와 같은 조건 (처리 중에는 막고, 저장하지 않은 결과는 묻는다)
  async function goTo(next: 'settings' | 'about'): Promise<void> {
    if (screen === 'processing' || !(await okToLeave())) return
    discardUnsaved()
    setNotice('')
    setScreen(next)
  }

  async function openPicked(picked: PickedPhoto): Promise<void> {
    const r = await window.api.inspect(picked.path)
    if (!r.ok) {
      setNotice(r.error.message)
      return
    }
    discardUnsaved()
    setPhoto(picked)
    setInspect(r.data)
    setPhotoUrl(await window.api.loadImage(r.data.previewPath ?? picked.path))
    setScreen('photo')
  }

  // ②③ 사진 열기 → 검사
  async function openPhoto(): Promise<void> {
    if (!(await okToLeave())) return
    setNotice('')
    const picked = await window.api.pickPhoto()
    if (picked) await openPicked(picked)
  }

  // ② 끌어다 놓기: 처리 중이 아닐 때 창 어디에 놓아도 사진 열기와 같다 (위키 specs/photo-open)
  const canDrop = screen !== 'processing'

  async function dropPhoto(e: React.DragEvent): Promise<void> {
    e.preventDefault()
    setDragging(false)
    if (!canDrop || !(await okToLeave())) return
    setNotice('')
    const file = e.dataTransfer.files[0]
    const path = file ? window.api.pathForFile(file) : ''
    if (!path) {
      setNotice('사진 파일을 끌어다 놓아 주세요')
      return
    }
    const r = await window.api.openPhotoPath(path)
    if (!r.ok) {
      setNotice(r.error.message)
      return
    }
    await openPicked(r.data)
  }

  // ② 붙여 넣기(Ctrl+V·⌘V): 끌어다 놓기와 같은 조건. 글 입력 칸이 없어 창 어디서 눌러도 사진 붙여 넣기로 본다
  async function pastePhoto(): Promise<void> {
    if (!canDrop || !(await okToLeave())) return
    setNotice('')
    const r = await window.api.pastePhoto()
    if (!r.ok) {
      setNotice(r.error.message)
      return
    }
    await openPicked(r.data)
  }

  // 의존성 없이 매번 다시 건다 — pastePhoto가 지금 화면·결과 상태를 봐야 한다
  useEffect(() => {
    const onPaste = (e: ClipboardEvent): void => {
      e.preventDefault()
      void pastePhoto()
    }
    document.addEventListener('paste', onPaste)
    return () => document.removeEventListener('paste', onPaste)
  })

  // ④ 보호 처리
  async function protect(s: Strength = strength): Promise<void> {
    if (!photo) return
    setNotice('')
    discardUnsaved()
    const request: ProtectRequest = {
      path: photo.path,
      strength: s,
      posting: { longSide, jpegQuality: 85 }
    }
    pendingRef.current = request
    jobIdRef.current = ''
    setProgress(null)
    setCancelling(false)
    setScreen('processing')
    const r = await window.api.startProtect(request)
    if (!r.ok) {
      setNotice(r.error.message)
      setScreen('photo')
      return
    }
    jobIdRef.current = r.data
  }

  // ④ 처리 취소: 엔진이 멈추면 onDone으로 CANCELLED가 와서 사진 확인 화면으로 돌아간다
  async function cancel(): Promise<void> {
    if (!jobIdRef.current) return
    setCancelling(true)
    const r = await window.api.cancelProtect(jobIdRef.current)
    if (!r.ok) {
      setNotice(r.error.message)
      setCancelling(false)
    }
  }

  // ⑥ 저장 → 갤러리 등록
  async function save(): Promise<void> {
    if (!job || !photo) return
    const path = await window.api.saveResult(
      job.result.postedPath,
      `${stem(photo.name)}_faceguard.jpg`
    )
    if (!path) return
    setSaved(path)
    if (saved) return // 이미 갤러리에 있다 — 다른 곳에 한 번 더 저장한 것
    const item = await window.api.galleryAdd({
      jobId: job.id,
      originalPath: photo.path,
      request: job.request,
      result: job.result
    })
    // 엔진 작업 파일은 지웠으니 다시 저장·딥페이크 확인은 갤러리 사본을 쓴다
    setJob({
      ...job,
      result: {
        ...job.result,
        postedPath: item.postedPath,
        originalPostedPath: item.originalPostedPath
      }
    })
  }

  // 갤러리에서 연 결과를 다시 저장 (갤러리 사본을 복사한다)
  async function saveGalleryItem(): Promise<void> {
    if (!openItem) return
    const p = await window.api.saveResult(
      openItem.postedPath,
      `${stem(openItem.originalName)}_faceguard.jpg`
    )
    if (p) setSaved(p)
  }

  async function showGallery(): Promise<void> {
    if (screen === 'processing' || !(await okToLeave())) return
    discardUnsaved()
    setItems(await window.api.galleryList())
    setScreen('gallery')
  }

  async function openGalleryItem(it: GalleryItem): Promise<void> {
    setOpenItem(it)
    setUrls({
      original: await window.api.loadImage(it.originalPostedPath),
      protected: await window.api.loadImage(it.postedPath)
    })
    setSaved(null)
    setScreen('gallery-item')
  }

  async function removeItem(it: GalleryItem): Promise<void> {
    await window.api.galleryRemove(it.id)
    setItems(await window.api.galleryList())
  }

  // ⑧ 딥페이크 확인 (개발자 모드): 합성 대상 사진을 고르고 원본·보호 게시본으로 각각 합성
  async function devCheck(
    originalPostedPath: string,
    protectedPostedPath: string
  ): Promise<{ result: DeepfakeResult; originalUrl: string; protectedUrl: string } | null> {
    const target = await window.api.pickPhoto()
    if (!target) return null
    const r = await window.api.devDeepfakeCheck({
      originalPostedPath,
      protectedPostedPath,
      targetPath: target.path
    })
    if (!r.ok) {
      setNotice(r.error.message)
      return null
    }
    return {
      result: r.data,
      originalUrl: await window.api.loadImage(r.data.original.imagePath),
      protectedUrl: await window.api.loadImage(r.data.protected.imagePath)
    }
  }

  // 사용자에게는 처리 장치와 걸리는 시간만 보인다 (시간은 10/29 노트북·서버 실측). 노이즈 방식은 개발자 모드에서만.
  const ready = !!health?.models.ready
  const engineLabel = !health
    ? restarting
      ? '엔진 다시 켜는 중'
      : '엔진 켜는 중'
    : !ready
      ? 'AI 모델을 받아야 합니다'
      : `준비됨 · ${health.device === 'cuda' ? 'GPU 사용 (사진 1장 20초 안팎)' : 'CPU 사용 (사진 1장 1~3분)'}` +
        (health.devTools ? ` · 노이즈 ${health.noise.backend}` : '')

  const activeNav =
    screen === 'gallery' || screen === 'gallery-item'
      ? 'gallery'
      : screen === 'settings' || screen === 'about'
        ? screen
        : 'home'
  const goNav = (id: (typeof NAV)[number]['id']): void => {
    if (id === 'home') void goHome()
    else if (id === 'gallery') void showGallery()
    else void goTo(id)
  }

  return (
    <div className="app">
      <header className="top">
        <button className="brand" onClick={goHome} disabled={screen === 'processing'}>
          <svg
            className="brand-mark"
            viewBox="0 0 26 30"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.7"
          >
            <path d="M13 2 23 6v8c0 7-6 12-10 14C9 26 3 21 3 14V6Z" />
            <path d="M13 8v12m-5-6h10" strokeWidth="1.5" />
          </svg>
          <span>FACE GUARD</span>
        </button>
        <div className="top-right">
          {health?.devTools && <span className="demo-pill">개발자 모드</span>}
          <span className={ready ? 'status' : 'status wait'}>{engineLabel}</span>
          <ZoomControl />
          <span className="ver">v{__APP_VERSION__}</span>
        </div>
      </header>
      <div className="body">
        <aside className="nav">
          {NAV.map((n) => (
            <button
              key={n.id}
              title={n.label}
              className={activeNav === n.id ? 'active' : ''}
              disabled={screen === 'processing'}
              onClick={() => goNav(n.id)}
            >
              <Icon name={n.icon} /> {n.label}
            </button>
          ))}
          <div className="nav-spacer" />
          <div className="nav-bottom">
            FACE GUARD<span>Local Photo Privacy</span>
          </div>
        </aside>
        <main
          className={dragging && canDrop ? 'main dropping' : 'main'}
          onDragOver={(e) => {
            e.preventDefault()
            if (canDrop && !dragging) setDragging(true)
          }}
          onDragLeave={(e) => {
            if (e.currentTarget === e.target) setDragging(false)
          }}
          onDrop={dropPhoto}
        >
          {screen === 'start' &&
            (health && !ready ? (
              <SetupScreen models={models} onDownload={downloadModels} />
            ) : (
              <StartScreen onOpen={openPhoto} onAbout={() => goTo('about')} busy={!ready} />
            ))}
          {screen === 'photo' && photo && inspect && (
            <PhotoScreen
              name={photo.name}
              imageUrl={photoUrl}
              inspect={inspect}
              strength={strength}
              longSide={longSide}
              onStrength={setStrength}
              onLongSide={setLongSide}
              onProtect={() => protect()}
              onBack={openPhoto}
            />
          )}
          {screen === 'processing' && (
            <ProcessingScreen progress={progress} cancelling={cancelling} onCancel={cancel} />
          )}
          {screen === 'result' &&
            job &&
            urls &&
            photo &&
            (saved ? (
              <SavedScreen
                path={saved}
                onOpenFolder={() => window.api.showInFolder(saved)}
                onSaveAgain={save}
                onNew={openPhoto}
                onGallery={showGallery}
              />
            ) : (
              <ResultScreen
                title={photo.name}
                originalUrl={urls.original}
                protectedUrl={urls.protected}
                metrics={job.result.metrics}
                strengthUsed={job.result.strengthUsed}
                retries={job.result.retries}
                onSave={save}
                onWeaker={
                  WEAKER[job.result.strengthUsed]
                    ? () => protect(WEAKER[job.result.strengthUsed] as Strength)
                    : undefined
                }
                onNew={openPhoto}
                devCheck={
                  health?.deepfakeCheck
                    ? () => devCheck(job.result.originalPostedPath, job.result.postedPath)
                    : undefined
                }
              />
            ))}
          {screen === 'gallery' && (
            <GalleryScreen
              items={items}
              onOpen={openGalleryItem}
              onRemove={removeItem}
              onPick={openPhoto}
            />
          )}
          {screen === 'gallery-item' &&
            openItem &&
            urls &&
            (saved ? (
              <SavedScreen
                path={saved}
                onOpenFolder={() => window.api.showInFolder(saved)}
                onSaveAgain={saveGalleryItem}
                onNew={openPhoto}
                onGallery={showGallery}
              />
            ) : (
              <ResultScreen
                title={openItem.originalName}
                originalUrl={urls.original}
                protectedUrl={urls.protected}
                metrics={openItem.metrics}
                strengthUsed={openItem.strengthUsed}
                onSave={saveGalleryItem}
                onNew={openPhoto}
                onBack={showGallery}
              />
            ))}
          {screen === 'settings' && (
            <SettingsScreen health={health} restarting={restarting} models={models} />
          )}
          {screen === 'about' && <AboutScreen onHome={goHome} />}
        </main>
      </div>
      {notice && (
        <footer className="toast" role="status">
          {notice}
          <button className="ghost" onClick={() => setNotice('')}>
            닫기
          </button>
        </footer>
      )}
    </div>
  )
}

export default App
