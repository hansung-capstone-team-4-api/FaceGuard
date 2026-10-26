import { randomUUID } from 'crypto'
import { copyFile, mkdir, readdir, readFile, rm, writeFile } from 'fs/promises'
import { basename, extname, join } from 'path'
import type { GalleryItem, ProtectRequest, ProtectResult } from '../shared/types'

// 갤러리 저장소 (위키 architecture/frontend.md § 갤러리 저장소). 사용자 PC의 앱 데이터 폴더에만 둔다.
//   gallery/<id>/ original.<jpg|png> · posted.jpg · original_posted.jpg · meta.json
const ID = /^[0-9a-f-]{36}$/

type Meta = Omit<GalleryItem, 'originalPath' | 'postedPath' | 'originalPostedPath'> & {
  originalFile: string
}

export interface Gallery {
  root: string
  list(): Promise<GalleryItem[]>
  add(input: {
    originalPath: string
    request: ProtectRequest
    result: ProtectResult
    engineVersion: string
  }): Promise<GalleryItem>
  remove(id: string): Promise<void>
}

export function createGallery(root: string): Gallery {
  function withPaths(meta: Meta): GalleryItem {
    const dir = join(root, meta.id)
    const { originalFile, ...rest } = meta
    return {
      ...rest,
      originalPath: join(dir, originalFile),
      postedPath: join(dir, 'posted.jpg'),
      originalPostedPath: join(dir, 'original_posted.jpg')
    }
  }

  return {
    root,

    async list(): Promise<GalleryItem[]> {
      await mkdir(root, { recursive: true })
      const items: GalleryItem[] = []
      for (const id of await readdir(root)) {
        if (!ID.test(id)) continue
        try {
          const meta = JSON.parse(await readFile(join(root, id, 'meta.json'), 'utf8')) as Meta
          items.push(withPaths(meta))
        } catch {
          // 쓰다 만 항목은 건너뛴다
        }
      }
      return items.sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    },

    async add(input: {
      originalPath: string
      request: ProtectRequest
      result: ProtectResult
      engineVersion: string
    }): Promise<GalleryItem> {
      const id = randomUUID()
      const dir = join(root, id)
      await mkdir(dir, { recursive: true })
      const ext = extname(input.originalPath).toLowerCase() === '.png' ? '.png' : '.jpg'
      const originalFile = `original${ext}`
      await copyFile(input.originalPath, join(dir, originalFile))
      await copyFile(input.result.postedPath, join(dir, 'posted.jpg'))
      await copyFile(input.result.originalPostedPath, join(dir, 'original_posted.jpg'))
      const meta: Meta = {
        id,
        originalName: basename(input.originalPath),
        createdAt: new Date().toISOString(),
        strengthUsed: input.result.strengthUsed,
        posting: input.request.posting,
        metrics: input.result.metrics,
        engineVersion: input.engineVersion,
        noiseBackend: input.result.noise.backend,
        originalFile
      }
      await writeFile(join(dir, 'meta.json'), JSON.stringify(meta, null, 2))
      return withPaths(meta)
    },

    async remove(id: string): Promise<void> {
      if (!ID.test(id)) throw new Error('잘못된 갤러리 항목입니다')
      await rm(join(root, id), { recursive: true, force: true })
    }
  }
}
