// 엔진 연동 전체 흐름 QA: 사진 열기 → 보호하기 → 결과 → (딥페이크 확인) → 저장 → 갤러리
// MCP 클라이언트로 server.mjs를 띄워 도구만으로 점검하고, 결과를 JSON으로 남긴다.
//
// 환경변수
//   QA_PHOTO     (필수) 보호할 사진 경로
//   FACEGUARD_EXE  설치판 FaceGuard.exe 경로. 없으면 ../app 개발 빌드를 쓰고 엔진은 FACEGUARD_ENGINE_URL로 연결한다
//   QA_TARGET    딥페이크 확인용 합성 대상 사진. 없거나 앱에 "딥페이크 확인" 버튼이 없으면 그 단계는 SKIP
//   QA_STRENGTH  보호 강도 버튼 글자(약/보통/강). 기본은 앱 기본값
//   QA_TIMEOUT_MIN 보호 처리 대기 한도(분, 기본 15)
// 결과: ../out/qa_mcp/full_<시각>/report.json (+ 스크린샷, 저장본). 얼굴 사진 자체는 보고서에 넣지 않고 SHA-256만 남긴다.
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js'
import crypto from 'node:crypto'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const PHOTO = process.env.QA_PHOTO
const TARGET = process.env.QA_TARGET
if (!PHOTO || !fs.existsSync(PHOTO)) {
  console.error('QA_PHOTO(보호할 사진 경로)가 필요합니다.')
  process.exit(2)
}
const OUT = path.join(HERE, '..', 'out', 'qa_mcp', 'full_' + new Date().toISOString().replace(/[:.]/g, '-'))
fs.mkdirSync(OUT, { recursive: true })
const SAVE = path.join(OUT, 'protected.jpg')
const TIMEOUT_MS = Number(process.env.QA_TIMEOUT_MIN ?? 15) * 60000

const client = new Client({ name: 'qa-full', version: '0.1.0' })
await client.connect(
  new StdioClientTransport({ command: process.execPath, args: [path.join(HERE, 'server.mjs')], env: { ...process.env, QA_OUT_DIR: OUT } })
)
const call = async (name, args = {}) => {
  const r = await client.callTool({ name, arguments: args }, undefined, { timeout: TIMEOUT_MS + 120000 })
  return { err: !!r.isError, text: r.content.filter((x) => x.type === 'text').map((x) => x.text).join('\n') }
}
const snap = async () => JSON.parse((await call('snapshot')).text)
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))
const results = []
const check = (name, status, detail = '') => {
  // status: true | false | 'SKIP'
  const st = status === 'SKIP' ? 'SKIP' : status ? 'PASS' : 'FAIL'
  results.push({ name, status: st, detail })
  console.log(`${st.padEnd(4)}  ${name}${detail ? ' — ' + detail : ''}`)
}
const btn = (s, t) => s.buttons.find((b) => b.text.includes(t))
/** 조건이 참이 될 때까지 스냅샷을 반복해서 본다 */
async function until(pred, ms, every = 3000) {
  const t0 = Date.now()
  for (;;) {
    const s = await snap()
    if (pred(s)) return { s, sec: Math.round((Date.now() - t0) / 1000) }
    if (Date.now() - t0 > ms) return { s, sec: Math.round((Date.now() - t0) / 1000), timeout: true }
    await sleep(every)
  }
}

const meta = {
  at: new Date().toISOString(),
  photoSha256: crypto.createHash('sha256').update(fs.readFileSync(PHOTO)).digest('hex'),
  photoBytes: fs.statSync(PHOTO).size,
  exe: process.env.FACEGUARD_EXE ?? '(dev build ../app)',
  engineUrl: process.env.FACEGUARD_ENGINE_URL ?? '(앱 자체 엔진)',
  strength: process.env.QA_STRENGTH ?? '(기본)',
  deepfakeTarget: TARGET ? '지정됨' : '없음'
}

try {
  const l = await call('launch_app', {
    exe_path: process.env.FACEGUARD_EXE,
    persistent_data: !!process.env.FACEGUARD_EXE,
    wait_text: '준비됨',
    timeout_ms: 240000
  })
  check('앱 실행·엔진 준비됨', !l.err, l.err ? l.text.slice(0, 200) : '')
  if (l.err) throw new Error('launch failed')
  let s = await snap()
  meta.appVersion = (s.bodyText.match(/v\d+\.\d+\.\d+/) ?? ['?'])[0]
  meta.engineBadge = (s.bodyText.match(/준비됨[^\n]*/) ?? [''])[0]
  check('시작 화면, "사진 열기" 활성', s.headings.some((h) => h.includes('얼굴을 보호하세요')) && btn(s, '사진 열기')?.disabled === false)

  await call('set_dialog_paths', { open_paths: [PHOTO], save_path: SAVE })
  await call('click', { text: '사진 열기', index: 0 })
  ;({ s } = await until((x) => !!btn(x, '보호하기'), 30000, 1000))
  check('사진 확인 화면(보호하기 버튼)', !!btn(s, '보호하기'))
  check('확인 화면에 파일 정보 표시(해상도·형식)', /\d+×\d+/.test(s.bodyText), (s.bodyText.match(/\d+×\d+[^\n]*/) ?? [''])[0])
  check('보호 강도 선택지 표시', ['약', '보통', '강'].every((t) => s.bodyText.includes(t)))
  if (process.env.QA_STRENGTH) await call('click', { text: process.env.QA_STRENGTH, selector: undefined, index: 0 })
  await call('screenshot', { name: '01_confirm' })

  await call('click', { text: '보호하기' })
  const prog = await until((x) => x.headings.some((h) => h.includes('보호하는 중')), 30000, 1000)
  check('처리 중 화면 + 취소 버튼', !!btn(prog.s, '취소'), prog.s.headings.join(' | '))
  check('처리 중에는 갤러리 이동 불가', btn(prog.s, '갤러리')?.disabled === true)

  const done = await until((x) => !x.headings.some((h) => h.includes('보호하는 중')), TIMEOUT_MS, 6000)
  meta.protectSeconds = done.sec
  check('보호 처리 완료', !done.timeout, `${done.sec}초`)
  s = done.s
  check('결과 화면: 원본/보호 사진 비교', s.bodyText.includes('원본') && s.bodyText.includes('보호 사진'))
  const lp = s.bodyText.match(/LPIPS\s*\n?\s*([\d.]+)/)
  const verdict = (s.bodyText.match(/(거의 같음|조금 달라짐|많이 달라짐|[^\n]*달라[^\n]*)\n/) ?? [''])[0].trim()
  meta.result = { lpips: lp?.[1], verdict, psnr: (s.bodyText.match(/PSNR\s*\n?\s*([\d.]+)/) ?? [])[1], ssim: (s.bodyText.match(/SSIM\s*\n?\s*([\d.]+)/) ?? [])[1] }
  check('결과 화면: 화질 지표(LPIPS·PSNR·SSIM) 표시', !!(lp && meta.result.psnr && meta.result.ssim), JSON.stringify(meta.result))
  await call('screenshot', { name: '02_result' })

  // 딥페이크 확인(0.2.1+): 버튼이 있고 대상 사진이 있을 때만
  const dfBtn = btn(s, '딥페이크 확인')
  if (dfBtn && TARGET && fs.existsSync(TARGET) && !dfBtn.disabled) {
    await call('set_dialog_paths', { open_paths: [TARGET] })
    await call('click', { text: '딥페이크 확인' })
    const df = await until((x) => /원래 인물로 인식됨|다른 사람으로 인식됨/.test(x.bodyText), TIMEOUT_MS, 6000)
    check('딥페이크 확인 결과 표시', !df.timeout, `${df.sec}초 · ${(df.s.bodyText.match(/(원래 인물로 인식됨|다른 사람으로 인식됨)/g) ?? []).join(' / ')}`)
    await call('screenshot', { name: '03_deepfake' })
    s = df.s
  } else {
    check('딥페이크 확인 단계', 'SKIP', !dfBtn ? '이 버전/모델 상태에 "딥페이크 확인" 버튼이 없음' : !TARGET ? 'QA_TARGET 미지정' : '버튼 비활성')
  }

  await call('click', { text: '저장', index: 0 })
  ;({ s } = await until((x) => x.bodyText.includes('저장했어요'), 30000, 1000))
  check('저장 완료 표시', s.bodyText.includes('저장했어요'))
  const ok = fs.existsSync(SAVE) && fs.statSync(SAVE).size > 1000
  const magic = ok ? fs.readFileSync(SAVE).subarray(0, 2).toString('hex') : ''
  check('저장 파일이 실제로 생성되고 JPEG 형식', ok && magic === 'ffd8', ok ? `${fs.statSync(SAVE).size} bytes` : '파일 없음')
  if (ok) meta.savedSha256 = crypto.createHash('sha256').update(fs.readFileSync(SAVE)).digest('hex')
  check('저장 창이 정확히 1번 호출됨', JSON.parse((await call('dialog_status')).text).asked.save === 1)

  await call('click', { text: '갤러리', index: 0 })
  ;({ s } = await until((x) => x.bodyText.includes('이 PC에만 저장돼요'), 10000, 500))
  const n = Number((s.bodyText.match(/·\s*(\d+)장/) ?? [])[1])
  check('갤러리에 보호 사진 등록', n >= 1, `${n}장`)
  await call('screenshot', { name: '04_gallery' })

  const errs = (await call('console_log', { only_errors: true })).text
  check('화면 콘솔 오류 없음', errs === '(없음)', errs === '(없음)' ? '' : errs.slice(0, 400))
} catch (e) {
  check('시나리오 중단', false, String(e.message ?? e))
} finally {
  await call('close_app').catch(() => {})
  await client.close()
}
const failed = results.filter((r) => r.status === 'FAIL').length
fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify({ meta, results }, null, 2))
console.log(`\n${results.filter((r) => r.status === 'PASS').length} 통과 · ${failed} 실패 · ${results.filter((r) => r.status === 'SKIP').length} 건너뜀 · ${OUT}`)
process.exit(failed ? 1 : 0)
