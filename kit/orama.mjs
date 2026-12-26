import { createReadStream, createWriteStream, statSync } from 'node:fs'
import { open, rename, writeFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { createInterface } from 'node:readline'
import { once } from 'node:events'
import { setImmediate } from 'node:timers/promises'
import { count, create, getByID, insert, remove } from '@orama/orama'
import { persistToFile, restoreFromFile } from '@orama/plugin-data-persistence/server'

const [mode, index, port] = process.argv.slice(2)
const snapshot = join(index, 'orama.mpk')
const staging = join(index, 'orama.next')
const schema = { text: 'string', base: 'enum', file: 'enum' }
const tokenizer = { language: 'english', normalizationCache: new Map(),
  tokenize: input => input ? input.split(' ') : [] }
const make = (schema) => create({ schema, sort: { enabled: false }, components: { tokenizer } })
let db = make(mode === 'vector' ? { embedding: 'vector[1024]' } : schema)

async function syncFile(path) {
  const file = await open(path, 'r')
  try { await file.sync() } finally { await file.close() }
}

async function save(hold) {
  const begin = performance.now()
  await persistToFile(db, 'binary', staging)
  await syncFile(staging)
  if (hold) {
    await writeFile(hold, 'snapshot fsynced; rename pending\n')
    await new Promise(() => {})
  }
  await rename(staging, snapshot)
  await syncFile(index)
  return { seconds: (performance.now() - begin) / 1000, bytes: statSync(snapshot).size }
}

function insertRow(row) {
  insert(db, { ...row, id: String(row.id) })
}

async function loadRows(path) {
  const lines = createInterface({ input: createReadStream(path), crlfDelay: Infinity })
  for await (const line of lines) insertRow(JSON.parse(line))
  return count(db)
}

async function exportLive(path) {
  const file = createWriteStream(path)
  for (const row of Object.values(db.data.docs.docs)) {
    if (!file.write(JSON.stringify(row) + '\n')) await once(file, 'drain')
  }
  file.end()
  await once(file, 'finish')
}

if (mode === 'open') {
  db = await restoreFromFile('binary', snapshot)
  // The plugin restores component data and language, but the caller supplies its tokenizer and schema.
  db.tokenizer = tokenizer
  db.schema = schema
}

function filter(where) {
  return db.index.searchByWhereClause(db.data.index, db.tokenizer, where, 'english')
}

function lookup(term, bases, limit) {
  const ids = bases ? filter({ base: { in: bases } }) : undefined
  const scored = db.index.search(db.data.index, term, db.tokenizer, 'english', ['text'],
    true, 0, {}, { k: 1.2, b: .75, d: 0 }, count(db), ids, 1)
  return scored.slice(0, limit).map(([internal, score]) => [
    Number(db.internalDocumentIDStore.internalIdToId[internal - 1]), score
  ])
}

async function dispatch({ action, ...p }) {
  switch (action) {
    case 'health':
      return { docs: count(db) }
    case 'load':
      return { docs: await loadRows(p.path) }
    case 'query':
      return lookup(p.term, p.bases, p.limit ?? 150)
    case 'countFiles':
      return { rows: filter({ file: { in: p.files } }).size }
    case 'delete': {
      let removed = 0
      for (const id of p.ids) removed += Number(remove(db, String(id)))
      return { removed }
    }
    case 'insert': {
      for (const row of p.rows) {
        insertRow(row)
        await setImmediate()
      }
      return { docs: count(db) }
    }
    case 'snapshot':
      return save(p.hold)
    case 'exportLive':
      await exportLive(p.path)
      return { docs: count(db) }
    case 'stored':
      return getByID(db, String(p.id)) ?? null
    case 'loadVectors': {
      const file = await open(p.path, 'r')
      const bytes = Buffer.alloc(1024 * 4 * 1000)
      try {
        for (let offset = 0; offset < p.size; offset += 1000) {
          const length = Math.min(1000, p.size - offset) * 1024 * 4
          let loaded = 0
          while (loaded < length) {
            const { bytesRead } = await file.read(bytes, loaded, length - loaded, null)
            if (bytesRead === 0) throw new Error('short vector file')
            loaded += bytesRead
          }
          for (let i = 0; i < length / (1024 * 4); i++) {
            const floats = new Float32Array(bytes.buffer, bytes.byteOffset + i * 1024 * 4, 1024)
            insert(db, { id: String(offset + i), embedding: Array.from(floats) })
          }
        }
      } finally {
        await file.close()
      }
      return { docs: count(db) }
    }
    case 'vectorQuery': {
      const vector = db.data.index.vectorIndexes.embedding.node
      const scored = vector.find(Float32Array.from(p.vector), -1.01)
      scored.sort((a, b) => b[1] - a[1])
      return scored.slice(0, 150).map(([internal]) =>
        Number(db.internalDocumentIDStore.internalIdToId[internal - 1]))
    }
    default:
      throw new Error('unknown request')
  }
}

const server = createServer(async (req, res) => {
  try {
    let body = ''
    for await (const chunk of req) body += chunk
    const value = await dispatch(body ? JSON.parse(body) : { action: 'health' })
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify(value))
  } catch (error) {
    console.error(error)
    res.writeHead(500, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ error: String(error) }))
  }
})
server.listen(Number(port), '127.0.0.1')
