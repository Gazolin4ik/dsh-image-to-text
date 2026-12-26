/** Convert images to text for text-only model routes, and expose a `see_image` tool. */
import { execFile } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, dirname, extname, join } from 'node:path'
import { promisify } from 'node:util'
import z from '@deepseek-ai/schemastery'
import { defineTool, ToolArgsError, ToolContextUnavailableError } from '@deepseek-ai/dsh-tools'

export const name = 'image-to-text'
export const inject = ['tools', 'fs', 'workingDirectory', 'attachments', 'llm', 'systemPrompt', 'agents']

const execFileAsync = promisify(execFile)

export const Config = z.object({
  visionProvider: z.string().default('apinet'),
  visionModel: z.string().default('deepseek-flash'),
  textOnlyProviders: z.array(z.string()).default(['compute-cheap']),
  maxTokens: z.number().default(8192),
  reasoningEffort: z.string().default('off'),
  concurrency: z.number().default(8),
})

const CACHE_LIMIT = 500
const placeholderCache = new Map()

function cacheFile() {
  const home = process.env.DSH_HOME || join(homedir(), '.dsh')
  return join(home, 'cache', 'image-to-text', 'cache.json')
}

function loadCache() {
  try {
    const file = cacheFile()
    if (!existsSync(file)) return new Map()
    const parsed = JSON.parse(readFileSync(file, 'utf8'))
    if (parsed !== null && typeof parsed === 'object' && parsed.entries !== null && typeof parsed.entries === 'object') {
      return new Map(Object.entries(parsed.entries))
    }
  } catch {}
  return new Map()
}

function saveCache(cache) {
  try {
    const file = cacheFile()
    mkdirSync(dirname(file), { recursive: true })
    writeFileSync(file, JSON.stringify({ version: 1, entries: Object.fromEntries(cache) }), 'utf8')
  } catch {}
}

function cacheKey(config, ref, question) {
  return `${ref.attachmentId}\u0000${config.visionProvider}/${config.visionModel}\u0000${question?.trim() ?? ''}`
}

const IMAGE_EXTENSIONS = {
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.gif': 'image/gif',
}

/** Identify a supported image from its magic bytes. */
function sniffImageMediaType(data) {
  if (data.length >= 8
    && data[0] === 0x89 && data[1] === 0x50 && data[2] === 0x4e && data[3] === 0x47
    && data[4] === 0x0d && data[5] === 0x0a && data[6] === 0x1a && data[7] === 0x0a) {
    return 'image/png'
  }
  if (data.length >= 3 && data[0] === 0xff && data[1] === 0xd8 && data[2] === 0xff) {
    return 'image/jpeg'
  }
  if (data.length >= 6) {
    const ascii = String.fromCharCode(...data.slice(0, 6))
    if (ascii === 'GIF87a' || ascii === 'GIF89a') return 'image/gif'
  }
  if (data.length >= 12) {
    const riff = String.fromCharCode(...data.slice(0, 4))
    const webp = String.fromCharCode(...data.slice(8, 12))
    if (riff === 'RIFF' && webp === 'WEBP') return 'image/webp'
  }
  return undefined
}

function imageMediaTypeForPath(path) {
  return IMAGE_EXTENSIONS[extname(path).toLowerCase()]
}

function promptFor(question) {
  const q = question?.trim()
  return [
    'Ты — зрительный помощник. Опиши изображение подробно и точно, на русском языке.',
    'Перечисли весь читаемый текст, элементы интерфейса, подписи, числа, ошибки и важные детали.',
    'Не выдумывай то, чего не видно; если что-то неразборчиво, скажи об этом.',
    q ? `Вопрос пользователя: ${q}` : 'Задача: дай подробное описание изображения.',
  ].join('\n')
}

/** Text placeholder that keeps the normalized image path available to the model. */
function placeholderFor(ctx, ref, ocrText) {
  const key = `${ref.attachmentId}\u0000${ocrText ?? ''}`
  const cached = placeholderCache.get(key)
  if (cached !== undefined) return cached
  const hostPath = ctx.attachments.imageHostPath(ref)
  const readonlyPath = hostPath === undefined ? undefined : ctx.fs.processPathFromHostPath(hostPath)
  const name = ref.name ?? String(ref.attachmentId)
  const ocrPart = ocrText !== undefined && ocrText.trim().length > 0
    ? ` OCR: ${JSON.stringify(ocrText.trim())}.`
    : ''
  const pathText = readonlyPath === undefined
    ? 'Путь к нормализованной копии недоступен; попроси пользователя прикрепить изображение ещё раз.'
    : `Нормализованная копия: ${JSON.stringify(readonlyPath)}. Если OCR достаточно, ответь по нему; если нужны визуальные детали или OCR неполный, вызови see_image с этим путём и вопросом пользователя (для нескольких картинок — see_images со всеми путями).`
  const result = `[Изображение ${JSON.stringify(name)} (${ref.width}x${ref.height}, ${ref.mediaType}).${ocrPart} ${pathText}]`
  placeholderCache.set(key, result)
  while (placeholderCache.size > CACHE_LIMIT) {
    const oldest = placeholderCache.keys().next().value
    if (oldest === undefined) break
    placeholderCache.delete(oldest)
  }
  return result
}

/** Run the local Windows OCR skill over attached images; failures are non-fatal. */
async function runOcrForImages(ctx, refs) {
  const result = new Map()
  const home = process.env.DSH_HOME || join(homedir(), '.dsh')
  const script = join(home, 'skills', 'image-batch-ocr', 'scripts', 'ocr_windows.ps1')
  if (!existsSync(script)) return result
  const base = join(home, 'cache', 'image-to-text', 'ocr-tmp')
  let dir
  try {
    mkdirSync(base, { recursive: true })
    dir = mkdtempSync(join(base, 'run-'))
    const byFile = new Map()
    let fileIndex = 0
    for (const ref of refs) {
      if (byFile.has(ref.attachmentId)) continue
      const stored = await ctx.attachments.readImage(ref)
      const name = `${fileIndex++}.png`
      writeFileSync(join(dir, name), stored.data)
      byFile.set(ref.attachmentId, name)
    }
    if (byFile.size === 0) return result
    const output = join(dir, 'ocr.json')
    await execFileAsync(
      'powershell.exe',
      ['-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', script, '-InputDir', dir, '-OutputJson', output, '-Lang', 'auto'],
      { timeout: 120000, windowsHide: true },
    )
    const json = JSON.parse(readFileSync(output, 'utf8'))
    for (const [attachmentId, file] of byFile) {
      const entry = json[file]
      if (entry !== undefined && typeof entry.text === 'string' && entry.text.trim().length > 0) {
        result.set(attachmentId, entry.text.trim())
      }
    }
  } catch (error) {
    ctx.logger?.warn?.(`image-to-text: OCR failed: ${String(error)}`)
  } finally {
    if (dir !== undefined) {
      try { rmSync(dir, { recursive: true, force: true }) } catch {}
    }
  }
  return result
}

const ocrCache = new Map()

/** Replace image blocks with text only for the provider request; the session log keeps the image. */
async function transformMessages(ctx, messages) {
  const imageMessages = new Set()
  const missing = []
  const seen = new Set()
  for (let index = 0; index < messages.length; index++) {
    const message = messages[index]
    // Assistant messages are text/tool-call output from a text-only route; the
    // image blocks that need projection live in user, system, and tool messages.
    if (message.role === 'assistant') continue
    for (const block of message.content) {
      if (block.type !== 'image' || block.attachment === undefined) continue
      imageMessages.add(index)
      const id = block.attachment.attachmentId
      if (seen.has(id)) continue
      seen.add(id)
      if (!ocrCache.has(id)) missing.push(block.attachment)
    }
  }
  if (imageMessages.size === 0) return messages
  if (missing.length > 0) {
    const results = await runOcrForImages(ctx, missing)
    for (const ref of missing) {
      ocrCache.set(ref.attachmentId, results.get(ref.attachmentId) ?? '')
    }
  }
  return messages.map((message, index) => {
    if (!imageMessages.has(index)) return message
    return {
      ...message,
      content: message.content.map((block) => (
        block.type === 'image' && block.attachment !== undefined
          ? {
              type: 'text',
              text: placeholderFor(ctx, block.attachment, ocrCache.get(block.attachment.attachmentId)),
            }
          : block
      )),
    }
  })
}

async function describeImage(ctx, config, ref, question, signal, cache, persist = true) {
  const key = cacheKey(config, ref, question)
  const cached = cache.get(key)
  if (cached !== undefined) return cached
  const options = {
    provider: config.visionProvider,
    model: config.visionModel,
    reasoningEffort: config.reasoningEffort,
    messages: [{
      role: 'user',
      content: [
        { type: 'text', text: promptFor(question) },
        { type: 'image', attachment: ref },
      ],
    }],
    maxTokens: config.maxTokens,
    signal,
  }
  let text = ''
  for await (const chunk of ctx.llm.stream(options)) {
    if (chunk.type === 'text-delta') {
      text += chunk.text
    } else if (chunk.type === 'finish' && (chunk.reason.kind === 'error' || chunk.reason.kind === 'aborted')) {
      throw new Error(chunk.reason.failure.message)
    }
  }
  const result = text.trim()
  if (result.length === 0) throw new Error('vision model returned no text')
  cache.set(key, result)
  while (cache.size > CACHE_LIMIT) {
    const oldest = cache.keys().next().value
    if (oldest === undefined) break
    cache.delete(oldest)
  }
  if (persist) saveCache(cache)
  return result
}

async function loadImage(ctx, path, exec) {
  if (exec.agent === undefined) {
    throw new ToolContextUnavailableError('image tools require an agent session')
  }
  const cwd = await ctx.workingDirectory.ensure(exec.agent, exec.signal)
  const target = await ctx.fs.resolve(path, { cwd, signal: exec.signal })
  const info = await ctx.fs.stat(target, exec.signal)
  if (info === undefined) throw new ToolArgsError([`image file not found: ${path}`])
  if (info.type !== 'file') throw new ToolArgsError([`not a regular file: ${path}`])
  const data = await ctx.fs.readBytes(target, exec.signal, 50 * 1024 * 1024)
  const mediaType = sniffImageMediaType(data) ?? imageMediaTypeForPath(path)
  if (mediaType === undefined) throw new ToolArgsError([`unsupported image format: ${path}`])
  return await ctx.attachments.saveImage({ data, mediaType, name: basename(path) })
}

async function mapLimit(items, limit, fn) {
  const results = new Array(items.length)
  let next = 0
  async function worker() {
    while (next < items.length) {
      const index = next++
      results[index] = await fn(items[index], index)
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, () => worker()))
  return results
}

export function apply(ctx, config) {
  const textOnlyProviders = new Set(config.textOnlyProviders)
  const cache = loadCache()

  ctx.tools.register(defineTool({
    name: 'see_image',
    description: 'Convert an image file into a detailed text description using a vision model. '
      + 'Use this to see screenshots, photos, diagrams, or any PNG/JPEG/WebP/GIF file. '
      + 'Pass the image path and, when the user asked something specific, the question. '
      + 'Returns text only, so it works with text-only models.',
    parameters: {
      path: {
        type: 'string',
        required: true,
        description: 'Path to the image file. Relative paths use the session working directory.',
      },
      question: {
        type: 'string',
        description: 'Optional question about the image. Omit for a full description.',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    async execute(args, exec) {
      const ref = await loadImage(ctx, args.path, exec)
      return await describeImage(ctx, config, ref, args.question, exec.signal, cache)
    },
  }))

  ctx.tools.register(defineTool({
    name: 'see_images',
    description: 'Convert several image files into detailed text descriptions in one call. '
      + 'Use this for a PDF/Word page set or a batch of screenshots; returns one text block with a section per image. '
      + 'For a single image, see_image is fine.',
    parameters: {
      paths: {
        type: 'array',
        required: true,
        description: 'Image file paths. Relative paths use the session working directory.',
        items: { type: 'string' },
      },
      question: {
        type: 'string',
        description: 'Optional question applied to every image. Omit for full descriptions.',
      },
    },
    output: {
      schema: { type: 'string' },
      render: (_args, value) => [{ type: 'text', text: value }],
    },
    async execute(args, exec) {
      if (exec.agent === undefined) {
        throw new ToolContextUnavailableError('see_images requires an agent session')
      }
      if (!Array.isArray(args.paths) || args.paths.length === 0) {
        throw new ToolArgsError(['see_images requires at least one image path'])
      }
      if (args.paths.length > 50) {
        throw new ToolArgsError(['see_images accepts at most 50 images per call'])
      }
      const sections = await mapLimit(args.paths, Math.max(1, config.concurrency), async (path) => {
        try {
          const ref = await loadImage(ctx, path, exec)
          const text = await describeImage(ctx, config, ref, args.question, exec.signal, cache, false)
          return `## ${path}\n\n${text}`
        } catch (error) {
          const message = error instanceof Error ? error.message : String(error)
          return `## ${path}\n\n[see_images failed: ${message}]`
        }
      })
      saveCache(cache)
      return sections.join('\n\n')
    },
  }))

  ctx.systemPrompt.section({
    name: 'image-to-text',
    order: 100,
    text: 'When a message contains one image placeholder with a normalized copy path, call see_image with that path and the user\'s question (if any). When it contains several placeholders, call see_images once with all paths. If the placeholder already includes OCR text and it is sufficient, answer from it; otherwise call see_image/see_images for visual details. Prefer see_image/see_images over read_image when the current model is text-only.',
  })

  // The host admits an image prompt only when the selected model reports image
  // input. Report image capability for the configured text-only routes; the
  // request wrapper below replaces the image with text before the provider
  // call, so the provider still receives text only.
  const llm = ctx.llm
  const originalResolveModelInfo = llm.resolveModelInfo
  const originalPrepareCall = llm.prepareCall
  const originalStream = llm.stream
  llm.resolveModelInfo = async function (provider, model, signal) {
    const info = await originalResolveModelInfo.call(this, provider, model, signal)
    if (info !== undefined && textOnlyProviders.has(provider)) {
      const modalities = info.inputModalities ?? []
      if (!modalities.includes('image')) {
        return { ...info, inputModalities: [...modalities, 'image'] }
      }
    }
    return info
  }
  llm.prepareCall = async function (config, signal, configure) {
    const prepared = await originalPrepareCall.call(this, config, signal, configure)
    if (!textOnlyProviders.has(prepared.config.provider)) return prepared
    return {
      ...prepared,
      stream: (options) => (async function* () {
        const messages = await transformMessages(ctx, options.messages)
        yield* prepared.stream({ ...options, messages })
      })(),
    }
  }
  llm.stream = async function* (options) {
    if (textOnlyProviders.has(options.provider)) {
      const messages = await transformMessages(ctx, options.messages)
      yield* originalStream.call(this, { ...options, messages })
    } else {
      yield* originalStream.call(this, options)
    }
  }
  ctx.effect(() => () => {
    llm.resolveModelInfo = originalResolveModelInfo
    llm.prepareCall = originalPrepareCall
    llm.stream = originalStream
  })

  // A text-only route cannot execute read_image (its gate requires image
  // input), so hide it from those agents and leave see_image as the image tool.
  ctx.on('agent/created', ({ agent }) => {
    const provider = agent.model.current()?.provider ?? agent.options.provider
    if (provider !== undefined && textOnlyProviders.has(provider)) {
      agent.ctx.tools.restrict({ deny: ['read_image'] })
    }
  })
  // Apply the same restriction to agents that already existed when this
  // plugin was installed or reloaded.
  for (const agent of ctx.agents.list()) {
    const provider = agent.model.current()?.provider ?? agent.options.provider
    if (provider !== undefined && textOnlyProviders.has(provider)) {
      agent.ctx.tools.restrict({ deny: ['read_image'] })
    }
  }

  // Tool results (for example read_image) may also carry image blocks. Replace
  // them with text before the result is committed, so the text-only adapter
  // receives a plain text result.
  ctx.on('tools/post-execute', async (exec, result, next) => {
    const decision = await next()
    if (decision.kind !== 'accept') return decision
    const provider = exec.agent?.model.current()?.provider ?? exec.agent?.options.provider
    if (provider === undefined || !textOnlyProviders.has(provider)) return decision
    const baseContent = decision.content ?? result.content
    if (!Array.isArray(baseContent) || !baseContent.some((block) => block.type === 'image')) return decision
    const content = baseContent.map((block) => (
      block.type === 'image'
        ? { type: 'text', text: placeholderFor(ctx, block.attachment) }
        : block
    ))
    return { ...decision, content }
  })
}
