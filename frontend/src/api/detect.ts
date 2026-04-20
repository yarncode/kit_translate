export interface BBox {
  x: number
  y: number
  w: number
  h: number
}

export interface Polygon {
  points: [number, number][]
}

export interface RecognizedText {
  text: string
  confidence: number
  rotated: boolean
}

export interface Detection {
  bbox: BBox
  polygon: Polygon
  score: number
  text?: RecognizedText
  translation?: string
}

export interface DetectResponse {
  width: number
  height: number
  detect_ms: number
  ocr_ms: number
  ocr_enabled: boolean
  detections: Detection[]
}

export interface TranslateResponse {
  translate_ms: number
  translated: number
  detections: Detection[]
}

export async function detect(file: File, ocr: boolean): Promise<DetectResponse> {
  const fd = new FormData()
  fd.append('image', file)
  const url = `/api/detect?ocr=${ocr}`
  const res = await fetch(url, { method: 'POST', body: fd })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`detect failed (${res.status}): ${text}`)
  }
  return (await res.json()) as DetectResponse
}

export async function translate(detections: Detection[]): Promise<TranslateResponse> {
  const res = await fetch('/api/translate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ detections }),
  })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`translate failed (${res.status}): ${text}`)
  }
  return (await res.json()) as TranslateResponse
}

export async function render(file: File, detections: Detection[]): Promise<Blob> {
  const fd = new FormData()
  fd.append('image', file)
  fd.append('detections', JSON.stringify(detections))
  const res = await fetch('/api/render', { method: 'POST', body: fd })
  if (!res.ok) {
    const text = await res.text()
    throw new Error(`render failed (${res.status}): ${text}`)
  }
  return await res.blob()
}
