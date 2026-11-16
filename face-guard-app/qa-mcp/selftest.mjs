// MCP 클라이언트로 서버를 띄워 도구 목록·앱 실행·스냅샷·스크린샷·종료를 확인한다.
// 사용: node selftest.mjs [wait_text]   (엔진 없이 화면만 보려면 wait_text에 시작 화면 글 하나를 준다)
import { Client } from '@modelcontextprotocol/sdk/client/index.js'
import { StdioClientTransport } from '@modelcontextprotocol/sdk/client/stdio.js'
const client = new Client({ name: 'selftest', version: '0.0.0' })
await client.connect(new StdioClientTransport({ command: process.execPath, args: ['server.mjs'], env: process.env }))
const call = async (name, args = {}) => {
  const r = await client.callTool({ name, arguments: args }, undefined, { timeout: 300000 })
  const t = r.content.filter((c) => c.type === 'text').map((c) => c.text).join('\n')
  console.log(`\n## ${name}${r.isError ? ' (ERROR)' : ''}\n${t.slice(0, 1500)}`)
  return r
}
console.log((await client.listTools()).tools.map((t) => t.name).join(', '))
const r = await call('launch_app', { wait_text: process.argv[2] ?? '', timeout_ms: 60000 })
if (!r.isError) {
  await call('snapshot')
  await call('screenshot', { name: 'selftest' })
  await call('console_log', { only_errors: true })
  await call('dialog_status')
  await call('close_app')
}
await client.close()
