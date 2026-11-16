// 엔진 없이 가능한 화면 QA 시나리오: MCP 클라이언트로 server.mjs를 띄워 도구만으로 점검하고 결과를 JSON으로 남긴다.
// 사용: node qa_offline.mjs   (결과: ../out/qa_mcp/offline_<시각>/report.json + 스크린샷)
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js'
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = path.dirname(fileURLToPath(import.meta.url))
const OUT = path.join(HERE, '..', 'out', 'qa_mcp', 'offline_' + new Date().toISOString().replace(/[:.]/g, '-'))
fs.mkdirSync(OUT, { recursive: true })
const c = new Client({ name: 'qa-offline', version: '0.1.0' })
await c.connect(new StdioClientTransport({ command: process.execPath, args: [path.join(HERE, 'server.mjs')], env: { ...process.env, QA_OUT_DIR: OUT } }))
const call = async (name, args = {}) => {
  const r = await c.callTool({ name, arguments: args }, undefined, { timeout: 120000 })
  return { err: !!r.isError, text: r.content.filter((x) => x.type === 'text').map((x) => x.text).join('\n') }
}
const snap = async () => JSON.parse((await call('snapshot')).text)
const results = []
const check = (name, ok, detail = '') => {
  results.push({ name, pass: !!ok, detail })
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ' — ' + detail : ''}`)
}
const btn = (s, t) => s.buttons.find((b) => b.text.includes(t))

try {
  const l = await call('launch_app', { wait_text: '' })
  check('앱 실행', !l.err, l.err ? l.text : '')
  let s = await snap()
  check('시작 화면 제목', s.headings.some((h) => h.includes('얼굴을 보호하세요')))
  check('엔진이 없으면 "사진 열기"가 비활성', btn(s, '사진 열기')?.disabled === true, '엔진 미기동 상태에서 비활성이어야 함')
  check('엔진 상태 표시("엔진 켜는 중")', s.bodyText.includes('엔진 켜는 중'))
  await call('screenshot', { name: '01_start' })

  await call('click', { text: '갤러리', index: 1 })
  s = await snap()
  check('갤러리 화면: 빈 상태 안내', s.bodyText.includes('아직 보호한 사진이 없어요'))
  check('갤러리 화면: 0장 표시', s.bodyText.includes('0장'))
  await call('screenshot', { name: '02_gallery' })
  await call('click', { text: '돌아가기' })
  s = await snap()
  check('갤러리 → 돌아가기로 시작 화면 복귀', s.headings.some((h) => h.includes('얼굴을 보호하세요')))

  // "시스템"은 화면 이동이 아니라 테마 전환 버튼이다(시스템 → 라이트 → 다크 순환). 눌러도 같은 화면에 머물러야 한다
  await call('click', { text: '시스템' })
  s = await snap()
  check('테마 버튼: 시스템 → 라이트로 바뀜', !!btn(s, '라이트') && !btn(s, '시스템'), s.buttons.map((b) => b.text).join(' | '))
  check('테마를 바꿔도 시작 화면 유지', s.headings.some((h) => h.includes('얼굴을 보호하세요')))
  await call('screenshot', { name: '03_theme_light' })
  await call('click', { text: '라이트' })
  s = await snap()
  check('테마 버튼: 라이트 → 다음 단계로 바뀜', !btn(s, '라이트'), s.buttons.map((b) => b.text).join(' | '))
  await call('screenshot', { name: '04_theme_next' })

  const bad = await call('drop_file', { path: path.join(HERE, 'package.json'), expect_ok: false })
  check('사진 아닌 파일은 거부(UNSUPPORTED_FORMAT)', !bad.err && bad.text.includes('UNSUPPORTED_FORMAT'), bad.text.replace(/\s+/g, ' ').slice(0, 160))
  const miss = await call('drop_file', { path: path.join(HERE, 'no_such.png') })
  check('없는 파일은 도구가 오류로 알림', miss.err)

  const errs = (await call('console_log', { only_errors: true })).text
  check('화면 콘솔 오류 없음', errs === '(없음)', errs === '(없음)' ? '' : errs.slice(0, 400))
  const d = JSON.parse((await call('dialog_status')).text)
  check('엔진 없이는 열기·저장 창이 뜨지 않음', d.asked.open === 0 && d.asked.save === 0)
} catch (e) {
  check('시나리오 실행 중 예외', false, String(e.message ?? e))
} finally {
  await call('close_app').catch(() => {})
  await c.close()
}
fs.writeFileSync(path.join(OUT, 'report.json'), JSON.stringify({ at: new Date().toISOString(), scope: 'engine-less UI QA', results }, null, 2))
const failed = results.filter((r) => !r.pass).length
console.log(`\n${results.length - failed}/${results.length} 통과 · 결과: ${OUT}`)
process.exit(failed ? 1 : 0)
