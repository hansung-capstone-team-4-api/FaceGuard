// 직접 만든 WebGL 3D 실드. 외부 라이브러리·원격 자원 없이 이 PC 안에서만 그린다.
// 기하 형상(surfaceShape·tube)·셰이더·움직임은 UI 시안(shield.js)을 그대로 옮겼다.
// WebGL을 쓸 수 없으면 null을 돌려준다(호출한 쪽이 대체 이미지를 보인다).
type V3 = [number, number, number]
type V2 = [number, number]
interface Mesh {
  v: number[]
  n: number[]
  ix: number[]
}
interface Part {
  v: WebGLBuffer
  n: WebGLBuffer
  ix: WebGLBuffer
  count: number
  base: V3
  type: number
}

const VERTEX = `attribute vec3 aPos;attribute vec3 aNor;uniform mat4 uMVP;uniform mat4 uModel;varying vec3 vPos;varying vec3 vNor;void main(){vec4 p=uModel*vec4(aPos,1.);vPos=p.xyz;vNor=mat3(uModel)*aNor;gl_Position=uMVP*vec4(aPos,1.);}`
const FRAGMENT = `precision highp float;varying vec3 vPos;varying vec3 vNor;uniform vec3 uBase;uniform float uType;void main(){vec3 N=normalize(vNor);vec3 V=normalize(vec3(0.,0.,7.)-vPos);vec3 L1=normalize(vec3(-.58,.86,1.));vec3 L2=normalize(vec3(.8,.08,.6));float diff=max(dot(N,L1),0.);float diff2=max(dot(N,L2),0.);float fres=pow(1.0-max(dot(N,V),0.),3.0);float sp=pow(max(dot(reflect(-L1,N),V),0.),80.);float sp2=pow(max(dot(reflect(-L2,N),V),0.),115.);vec3 col=uBase*(.52+diff*.50+diff2*.21);col+=vec3(.82,.88,.94)*sp*.88+vec3(.39,.47,.55)*sp2*.45;col+=vec3(.36,.45,.55)*fres*.43;float alpha=1.0;if(uType>1.5&&uType<2.5){col=uBase*(.72+diff*.28)+vec3(.67,.76,.87)*sp*1.4+vec3(.4,.55,.73)*fres*.32;alpha=.68;}if(uType>2.5){col=uBase*(.63+diff*.52)+vec3(.75,.85,.94)*sp*1.5+vec3(.23,.37,.55)*fres*.26;}gl_FragColor=vec4(col,alpha);}`

const make = (): Mesh => ({ v: [], n: [], ix: [] })

function vert(mesh: Mesh, p: number[], n: number[]): number {
  mesh.v.push(...p)
  mesh.n.push(...n)
  return mesh.v.length / 3 - 1
}

function tri(m: Mesh, p: number[], q: number[], r: number[], n: number[]): void {
  const i = vert(m, p, n)
  const j = vert(m, q, n)
  const k = vert(m, r, n)
  m.ix.push(i, j, k)
}

function surfaceShape(scale = 1, depth = 0): { pts: V2[]; front: Mesh; side: Mesh; back: Mesh } {
  const pts: V2[] = []
  const bz = (p0: V2, p1: V2, p2: V2, p3: V2, count: number): void => {
    for (let i = 0; i < count; i++) {
      const t = i / count
      const s = 1 - t
      pts.push([
        s * s * s * p0[0] + 3 * s * s * t * p1[0] + 3 * s * t * t * p2[0] + t * t * t * p3[0],
        s * s * s * p0[1] + 3 * s * s * t * p1[1] + 3 * s * t * t * p2[1] + t * t * t * p3[1]
      ])
    }
  }
  bz([0, 1.15], [0.39, 1.07], [0.72, 0.97], [0.9, 0.84], 14)
  bz([0.9, 0.84], [0.98, 0.26], [0.91, -0.52], [0.66, -0.85], 18)
  bz([0.66, -0.85], [0.47, -1.05], [0.23, -1.22], [0, -1.36], 12)
  bz([0, -1.36], [-0.23, -1.22], [-0.47, -1.05], [-0.66, -0.85], 12)
  bz([-0.66, -0.85], [-0.91, -0.52], [-0.98, 0.26], [-0.9, 0.84], 18)
  bz([-0.9, 0.84], [-0.72, 0.97], [-0.39, 1.07], [0, 1.15], 14)

  const n = pts.length
  const front = make()
  const back = make()
  const side = make()
  const rings = 22
  const zF = (r: number): number => depth + 0.12 + 0.145 * (1 - r * r)
  for (let k = 0; k < rings; k++) {
    const r0 = k / rings
    const r1 = (k + 1) / rings
    for (let i = 0; i < n; i++) {
      const j = (i + 1) % n
      const P = (ind: number, r: number, z: number): V3 => [
        pts[ind][0] * scale * r,
        pts[ind][1] * scale * r,
        z
      ]
      const a = P(i, r0, zF(r0))
      const b = P(j, r0, zF(r0))
      const c = P(i, r1, zF(r1))
      const d = P(j, r1, zF(r1))
      const nx = ((pts[i][0] + pts[j][0]) / 2) * 0.28
      const ny = ((pts[i][1] + pts[j][1]) / 2) * 0.22
      const no = [nx, ny, 1]
      tri(front, a, c, d, no)
      tri(front, a, d, b, no)
    }
  }
  for (let i = 0; i < n; i++) {
    const j = (i + 1) % n
    const a: V3 = [pts[i][0] * scale, pts[i][1] * scale, depth - 0.18]
    const b: V3 = [pts[j][0] * scale, pts[j][1] * scale, depth - 0.18]
    const c: V3 = [pts[i][0] * scale, pts[i][1] * scale, zF(1)]
    const d: V3 = [pts[j][0] * scale, pts[j][1] * scale, zF(1)]
    tri(side, a, b, d, [pts[i][0], pts[i][1], 0.1])
    tri(side, a, d, c, [pts[i][0], pts[i][1], 0.1])
    tri(back, [0, 0, depth - 0.18], a, b, [0, 0, -1])
  }
  return { pts, front, side, back }
}

function tube(path: V3[], radius = 0.015, radial = 8): Mesh {
  const m = make()
  for (let i = 0; i < path.length - 1; i++) {
    const a = path[i]
    const b = path[i + 1]
    const dx = b[0] - a[0]
    const dy = b[1] - a[1]
    const dz = b[2] - a[2]
    const l = Math.hypot(dx, dy, dz) || 1
    const nx = dy / l
    const ny = -dx / l
    const nz = 0
    const raw: V3 = [(-dy * dz) / l, (dx * dz) / l, (dx * dx + dy * dy) / l]
    const len = Math.hypot(...raw) || 1
    const zz: V3 = [raw[0] / len, raw[1] / len, raw[2] / len]
    for (let s = 0; s < radial; s++) {
      const ang = (s / radial) * 2 * Math.PI
      const ang2 = ((s + 1) / radial) * 2 * Math.PI
      const ofs = (t: number): V3 => [
        radius * (Math.cos(t) * nx + Math.sin(t) * zz[0]),
        radius * (Math.cos(t) * ny + Math.sin(t) * zz[1]),
        radius * (Math.cos(t) * nz + Math.sin(t) * zz[2])
      ]
      const n1 = ofs(ang)
      const n2 = ofs(ang2)
      const add = (p: V3, o: V3): V3 => [p[0] + o[0], p[1] + o[1], p[2] + o[2]]
      tri(m, add(a, n1), add(b, n1), add(b, n2), [n1[0] / radius, n1[1] / radius, n1[2] / radius])
      tri(m, add(a, n1), add(b, n2), add(a, n2), [n2[0] / radius, n2[1] / radius, n2[2] / radius])
    }
  }
  return m
}

type Mat = Float32Array
const ident = (): Mat => new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])

function mul(A: Mat, B: Mat): Mat {
  const C = new Float32Array(16)
  for (let c = 0; c < 4; c++)
    for (let r = 0; r < 4; r++)
      for (let k = 0; k < 4; k++) C[c * 4 + r] += A[k * 4 + r] * B[c * 4 + k]
  return C
}

function rotY(a: number): Mat {
  const m = ident()
  m[0] = Math.cos(a)
  m[8] = Math.sin(a)
  m[2] = -Math.sin(a)
  m[10] = Math.cos(a)
  return m
}

function rotX(a: number): Mat {
  const m = ident()
  m[5] = Math.cos(a)
  m[9] = -Math.sin(a)
  m[6] = Math.sin(a)
  m[10] = Math.cos(a)
  return m
}

function trans(x: number, y: number, z: number): Mat {
  const m = ident()
  m[12] = x
  m[13] = y
  m[14] = z
  return m
}

function perspective(fov: number, asp: number, n: number, f: number): Mat {
  const q = 1 / Math.tan(fov / 2)
  const m = new Float32Array(16)
  m[0] = q / asp
  m[5] = q
  m[10] = (f + n) / (n - f)
  m[11] = -1
  m[14] = (2 * f * n) / (n - f)
  return m
}

/** 캔버스에 실드를 그리기 시작하고 정리 함수를 돌려준다. WebGL을 못 쓰면 null. */
export function shield3D(canvas: HTMLCanvasElement): (() => void) | null {
  let gl: WebGLRenderingContext | null = null
  try {
    gl = canvas.getContext('webgl', {
      alpha: true,
      antialias: true,
      depth: true,
      premultipliedAlpha: false
    })
  } catch {
    gl = null
  }
  if (!gl) return null
  const ctx = gl

  const shader = (type: number, source: string): WebGLShader => {
    const sh = ctx.createShader(type) as WebGLShader
    ctx.shaderSource(sh, source)
    ctx.compileShader(sh)
    return sh
  }
  const prog = ctx.createProgram() as WebGLProgram
  ctx.attachShader(prog, shader(ctx.VERTEX_SHADER, VERTEX))
  ctx.attachShader(prog, shader(ctx.FRAGMENT_SHADER, FRAGMENT))
  ctx.linkProgram(prog)
  ctx.useProgram(prog)
  const al = ctx.getAttribLocation(prog, 'aPos')
  const an = ctx.getAttribLocation(prog, 'aNor')
  const mvpLoc = ctx.getUniformLocation(prog, 'uMVP')
  const modLoc = ctx.getUniformLocation(prog, 'uModel')
  const baseLoc = ctx.getUniformLocation(prog, 'uBase')
  const typeLoc = ctx.getUniformLocation(prog, 'uType')

  const parts: Part[] = []
  const geo = (mesh: Mesh, base: V3, type: number): void => {
    const v = ctx.createBuffer() as WebGLBuffer
    ctx.bindBuffer(ctx.ARRAY_BUFFER, v)
    ctx.bufferData(ctx.ARRAY_BUFFER, new Float32Array(mesh.v), ctx.STATIC_DRAW)
    const n = ctx.createBuffer() as WebGLBuffer
    ctx.bindBuffer(ctx.ARRAY_BUFFER, n)
    ctx.bufferData(ctx.ARRAY_BUFFER, new Float32Array(mesh.n), ctx.STATIC_DRAW)
    const ix = ctx.createBuffer() as WebGLBuffer
    ctx.bindBuffer(ctx.ELEMENT_ARRAY_BUFFER, ix)
    ctx.bufferData(ctx.ELEMENT_ARRAY_BUFFER, new Uint16Array(mesh.ix), ctx.STATIC_DRAW)
    parts.push({ v, n, ix, count: mesh.ix.length, base, type })
  }

  const main = surfaceShape(1, 0)
  const rear = surfaceShape(0.91, -0.4)
  geo(rear.side, [0.19, 0.23, 0.29], 0)
  geo(rear.front, [0.16, 0.2, 0.27], 2)
  geo(main.back, [0.09, 0.12, 0.17], 0)
  geo(main.side, [0.3, 0.35, 0.42], 0)
  geo(main.front, [0.18, 0.25, 0.33], 2)
  const rim = (k: number, z: number): V3[] => [
    ...main.pts.map(([x, y]): V3 => [x * k, y * k, z]),
    [main.pts[0][0] * k, main.pts[0][1] * k, z]
  ]
  geo(tube(rim(1, 0.135), 0.033, 9), [0.45, 0.51, 0.58], 0)
  geo(tube(rim(0.94, 0.17), 0.008, 6), [0.48, 0.62, 0.78], 3)

  // 실드 둘레를 도는 은색 궤도
  const orbit: V3[] = []
  for (let i = 0; i <= 180; i++) {
    const t = (i / 180) * Math.PI * 2
    orbit.push([1.3 * Math.cos(t), 0.35 * Math.sin(t) - 0.08, 0.11 + 0.38 * Math.sin(t)])
  }
  geo(tube(orbit, 0.009, 7), [0.38, 0.45, 0.54], 0)

  // 실드 앞면에 새긴 얼굴 틀 모서리와 사람 윤곽
  const z = 0.36
  const line = (points: V2[], r: number, col: V3): void =>
    geo(
      tube(
        points.map(([x, y]): V3 => [x, y, z]),
        r,
        7
      ),
      col,
      3
    )
  const corner: V3 = [0.55, 0.65, 0.74]
  line(
    [
      [-0.4, 0.35],
      [-0.4, 0.49],
      [-0.25, 0.49]
    ],
    0.013,
    corner
  )
  line(
    [
      [0.25, 0.49],
      [0.4, 0.49],
      [0.4, 0.35]
    ],
    0.013,
    corner
  )
  line(
    [
      [-0.4, -0.34],
      [-0.4, -0.48],
      [-0.25, -0.48]
    ],
    0.013,
    corner
  )
  line(
    [
      [0.25, -0.48],
      [0.4, -0.48],
      [0.4, -0.34]
    ],
    0.013,
    corner
  )
  const head: V2[] = []
  for (let i = 0; i <= 48; i++) {
    const a = (i / 48) * Math.PI * 2
    head.push([0.125 * Math.cos(a), 0.12 + 0.125 * Math.sin(a)])
  }
  line(head, 0.008, [0.49, 0.58, 0.67])
  const bust: V2[] = []
  for (let i = 0; i <= 35; i++) {
    const t = (i / 35) * Math.PI
    bust.push([0.26 * Math.cos(t), -0.17 + 0.21 * Math.sin(t) - 0.16])
  }
  line(bust, 0.01, [0.5, 0.59, 0.68])

  let stop = false
  let raf = 0
  const t0 = performance.now()
  const draw = (): void => {
    if (stop) return
    const rect = canvas.getBoundingClientRect()
    const w = Math.max(2, Math.min(1300, Math.round(rect.width * devicePixelRatio)))
    const h = Math.max(2, Math.min(1300, Math.round(rect.height * devicePixelRatio)))
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w
      canvas.height = h
      ctx.viewport(0, 0, w, h)
    }
    ctx.clearColor(0, 0, 0, 0)
    ctx.clear(ctx.COLOR_BUFFER_BIT | ctx.DEPTH_BUFFER_BIT)
    ctx.enable(ctx.DEPTH_TEST)
    ctx.enable(ctx.BLEND)
    ctx.blendFunc(ctx.SRC_ALPHA, ctx.ONE_MINUS_SRC_ALPHA)
    ctx.disable(ctx.CULL_FACE)
    const t = (performance.now() - t0) * 0.001
    const moving = window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 1
    const yaw = 0.17 + Math.sin(t * 0.41) * 0.13 * moving
    const roll = Math.sin(t * 0.27) * 0.03 * moving
    const mod = mul(trans(0.08, 0, -0.5), mul(rotY(yaw), rotX(-0.06 + roll)))
    const proj = perspective((38 * Math.PI) / 180, w / h, 0.1, 50)
    const view = trans(0, 0, -5.6)
    const mvp = mul(proj, mul(view, mod))
    ctx.uniformMatrix4fv(modLoc, false, mod)
    ctx.uniformMatrix4fv(mvpLoc, false, mvp)
    for (const g of parts) {
      ctx.bindBuffer(ctx.ARRAY_BUFFER, g.v)
      ctx.enableVertexAttribArray(al)
      ctx.vertexAttribPointer(al, 3, ctx.FLOAT, false, 0, 0)
      ctx.bindBuffer(ctx.ARRAY_BUFFER, g.n)
      ctx.enableVertexAttribArray(an)
      ctx.vertexAttribPointer(an, 3, ctx.FLOAT, false, 0, 0)
      ctx.bindBuffer(ctx.ELEMENT_ARRAY_BUFFER, g.ix)
      ctx.uniform3fv(baseLoc, g.base)
      ctx.uniform1f(typeLoc, g.type)
      ctx.drawElements(ctx.TRIANGLES, g.count, ctx.UNSIGNED_SHORT, 0)
    }
    raf = requestAnimationFrame(draw)
  }
  draw()

  // 화면을 떠날 때: 그리기를 멈추고 GPU 자원과 컨텍스트를 돌려준다
  return () => {
    stop = true
    cancelAnimationFrame(raf)
    for (const g of parts) {
      ctx.deleteBuffer(g.v)
      ctx.deleteBuffer(g.n)
      ctx.deleteBuffer(g.ix)
    }
    ctx.deleteProgram(prog)
    ctx.getExtension('WEBGL_lose_context')?.loseContext()
  }
}
