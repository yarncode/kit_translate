<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue'
import { ElMessage, ElMessageBox, type UploadFile } from 'element-plus'
import {
  UploadFilled,
  Picture,
  Refresh,
  CopyDocument,
  MagicStick,
  Download,
  Files,
} from '@element-plus/icons-vue'
import {
  detect,
  translate,
  render,
  type Detection,
  type DetectResponse,
} from '../api/detect'

const imageUrl = ref<string | null>(null)
const imageEl = shallowRef<HTMLImageElement | null>(null)
const naturalSize = ref({ w: 0, h: 0 })
const lastFile = shallowRef<File | null>(null)

const result = ref<DetectResponse | null>(null)
const loading = ref(false)
const error = ref<string | null>(null)
const translating = ref(false)
const rendering = ref(false)

const showBoxes = ref(true)
const showPolygons = ref(true)
const showLabels = ref(true)
const enableOcr = ref(true)
const minScore = ref(0)
const hoverIdx = ref<number | null>(null)

const renderedUrl = ref<string | null>(null)
const tabView = ref<'plate' | 'rendered'>('plate')
const translateTimeMs = ref<number | null>(null)

const filtered = computed<{ det: Detection; idx: number }[]>(() => {
  if (!result.value) return []
  return result.value.detections
    .map((det, idx) => ({ det, idx }))
    .filter(({ det }) => det.score >= minScore.value)
})

const translatableCount = computed(() =>
  (result.value?.detections ?? []).filter(
    (d) => d.text?.text && d.text.text.trim().length > 0,
  ).length,
)

const translatedCount = computed(() =>
  (result.value?.detections ?? []).filter((d) => !!d.translation).length,
)

function onUploadChange(file: UploadFile) {
  const raw = file.raw
  if (!raw) return
  if (!raw.type.startsWith('image/')) {
    ElMessage.error('Vui lòng chọn file ảnh.')
    return
  }
  lastFile.value = raw
  void runDetect(raw)
}

async function runDetect(file: File) {
  error.value = null
  loading.value = true
  clearRendered()
  result.value = null
  translateTimeMs.value = null

  if (imageUrl.value) URL.revokeObjectURL(imageUrl.value)
  imageUrl.value = URL.createObjectURL(file)

  try {
    result.value = await detect(file, enableOcr.value)
  } catch (e: any) {
    error.value = e?.message ?? String(e)
    ElMessage.error(error.value || 'Detect failed')
  } finally {
    loading.value = false
  }
}

async function runTranslate() {
  if (!result.value) return
  if (translatableCount.value === 0) {
    ElMessage.info('Không có text nào để dịch.')
    return
  }
  translating.value = true
  try {
    const res = await translate(result.value.detections)
    // Merge translations back into state.
    result.value = { ...result.value, detections: res.detections }
    translateTimeMs.value = res.translate_ms
    ElMessage.success(`Đã dịch ${res.translated} / ${translatableCount.value} khung.`)
  } catch (e: any) {
    const msg = e?.message ?? String(e)
    if (msg.includes('503')) {
      ElMessageBox.alert(
        'LLM chưa sẵn sàng. Hãy đảm bảo Ollama đang chạy và đã pull model đã cấu hình.',
        'Không thể dịch',
        { type: 'warning' },
      )
    } else {
      ElMessage.error(msg)
    }
  } finally {
    translating.value = false
  }
}

async function runRender() {
  if (!result.value || !lastFile.value) return
  if (translatedCount.value === 0) {
    const confirmed = await ElMessageBox.confirm(
      'Chưa có dòng nào được dịch. Render sẽ chỉ xoá text gốc (inpaint), không vẽ text mới. Tiếp tục?',
      'Render chưa có text',
      { type: 'warning', confirmButtonText: 'Render', cancelButtonText: 'Huỷ' },
    ).catch(() => false)
    if (!confirmed) return
  }
  rendering.value = true
  try {
    const blob = await render(lastFile.value, result.value.detections)
    clearRendered()
    renderedUrl.value = URL.createObjectURL(blob)
    tabView.value = 'rendered'
  } catch (e: any) {
    ElMessage.error(e?.message ?? String(e))
  } finally {
    rendering.value = false
  }
}

function clearRendered() {
  if (renderedUrl.value) URL.revokeObjectURL(renderedUrl.value)
  renderedUrl.value = null
  if (tabView.value === 'rendered') tabView.value = 'plate'
}

function downloadRendered() {
  if (!renderedUrl.value) return
  const a = document.createElement('a')
  a.href = renderedUrl.value
  a.download = 'kit_translate_rendered.png'
  a.click()
}

function onImageLoad() {
  if (!imageEl.value) return
  naturalSize.value = {
    w: imageEl.value.naturalWidth,
    h: imageEl.value.naturalHeight,
  }
}

const viewBox = computed(() => `0 0 ${naturalSize.value.w} ${naturalSize.value.h}`)

function polygonPoints(d: Detection): string {
  return d.polygon.points.map(([x, y]) => `${x},${y}`).join(' ')
}

function reset() {
  if (imageUrl.value) URL.revokeObjectURL(imageUrl.value)
  imageUrl.value = null
  result.value = null
  error.value = null
  lastFile.value = null
  naturalSize.value = { w: 0, h: 0 }
  clearRendered()
  translateTimeMs.value = null
}

async function copyAllTranscript() {
  if (!result.value) return
  const text = filtered.value
    .map(({ det }) => det.text?.text ?? '')
    .filter(Boolean)
    .join('\n')
  if (!text) {
    ElMessage.info('Chưa có text để copy.')
    return
  }
  await navigator.clipboard.writeText(text)
  ElMessage.success(`Đã copy ${text.split('\n').length} dòng.`)
}

async function copyAllTranslations() {
  if (!result.value) return
  const text = filtered.value
    .map(({ det }) => det.translation ?? '')
    .filter(Boolean)
    .join('\n')
  if (!text) {
    ElMessage.info('Chưa có bản dịch.')
    return
  }
  await navigator.clipboard.writeText(text)
  ElMessage.success(`Đã copy ${text.split('\n').length} dòng dịch.`)
}

async function copyOne(text: string) {
  await navigator.clipboard.writeText(text)
  ElMessage.success('Đã copy.')
}

watch(enableOcr, () => {
  if (lastFile.value) void runDetect(lastFile.value)
})
watch(imageUrl, (v) => {
  if (!v) naturalSize.value = { w: 0, h: 0 }
})
</script>

<template>
  <el-row :gutter="16" class="layout">
    <!-- LEFT COLUMN -->
    <el-col :xs="24" :sm="24" :md="6" :lg="5" :xl="5">
      <el-space direction="vertical" :size="16" fill class="side">
        <el-card shadow="never">
          <template #header>
            <div class="card-header"><span>Upload</span></div>
          </template>
          <el-upload
            drag
            :auto-upload="false"
            :show-file-list="false"
            :on-change="onUploadChange"
            accept="image/*"
          >
            <el-icon class="el-icon--upload"><UploadFilled /></el-icon>
            <div class="el-upload__text">
              Kéo thả ảnh hoặc <em>bấm chọn</em>
            </div>
            <template #tip>
              <div class="el-upload__tip">PNG / JPG — trang manga đơn</div>
            </template>
          </el-upload>

          <el-button
            v-if="imageUrl"
            :icon="Refresh"
            size="small"
            plain
            class="reset-btn"
            @click="reset"
          >Đổi ảnh</el-button>
        </el-card>

        <el-card shadow="never">
          <template #header>
            <div class="card-header"><span>Pipeline</span></div>
          </template>
          <el-form label-position="left" label-width="auto" size="default">
            <el-form-item label="OCR (bước 2)">
              <el-switch v-model="enableOcr" />
            </el-form-item>
            <el-form-item label="Bounding boxes">
              <el-switch v-model="showBoxes" />
            </el-form-item>
            <el-form-item label="Polygon contours">
              <el-switch v-model="showPolygons" />
            </el-form-item>
            <el-form-item label="Nhãn">
              <el-switch v-model="showLabels" />
            </el-form-item>
            <el-form-item label="Score tối thiểu">
              <el-slider v-model="minScore" :min="0" :max="1" :step="0.01" />
            </el-form-item>
          </el-form>
        </el-card>

        <el-card v-if="result" shadow="never">
          <template #header>
            <div class="card-header"><span>Actions</span></div>
          </template>
          <el-space direction="vertical" fill :size="8" style="width:100%">
            <el-button
              :icon="MagicStick"
              :loading="translating"
              :disabled="translatableCount === 0"
              type="primary"
              plain
              style="width:100%"
              @click="runTranslate"
            >
              Dịch {{ translatableCount }} khung (bước 3)
            </el-button>
            <el-button
              :icon="Files"
              :loading="rendering"
              :disabled="!result"
              type="success"
              plain
              style="width:100%"
              @click="runRender"
            >
              Inpaint + Render (bước 4)
            </el-button>
          </el-space>
        </el-card>

        <el-card v-if="result" shadow="never">
          <template #header>
            <div class="card-header"><span>Telemetry</span></div>
          </template>
          <el-descriptions :column="1" size="small" border>
            <el-descriptions-item label="Dimensions">
              {{ result.width }} × {{ result.height }}
            </el-descriptions-item>
            <el-descriptions-item label="Detect">{{ result.detect_ms }} ms</el-descriptions-item>
            <el-descriptions-item v-if="result.ocr_enabled" label="OCR">
              {{ result.ocr_ms }} ms
            </el-descriptions-item>
            <el-descriptions-item v-if="translateTimeMs != null" label="Translate">
              {{ translateTimeMs }} ms
            </el-descriptions-item>
            <el-descriptions-item label="Regions">
              {{ filtered.length }} / {{ result.detections.length }}
            </el-descriptions-item>
            <el-descriptions-item v-if="translatedCount > 0" label="Translated">
              {{ translatedCount }} / {{ translatableCount }}
            </el-descriptions-item>
          </el-descriptions>
        </el-card>
      </el-space>
    </el-col>

    <!-- CANVAS -->
    <el-col :xs="24" :sm="24" :md="12" :lg="13" :xl="13">
      <el-card shadow="never" class="canvas-card">
        <template #header>
          <div class="card-header">
            <el-radio-group v-model="tabView" size="small">
              <el-radio-button label="plate">Plate</el-radio-button>
              <el-radio-button label="rendered" :disabled="!renderedUrl">
                Rendered
              </el-radio-button>
            </el-radio-group>
            <div class="header-actions">
              <el-tag v-if="result" size="small" type="info" effect="plain">
                {{ filtered.length }} region{{ filtered.length === 1 ? '' : 's' }}
              </el-tag>
              <el-button
                v-if="tabView === 'rendered' && renderedUrl"
                size="small"
                :icon="Download"
                type="primary"
                @click="downloadRendered"
              >
                Download
              </el-button>
            </div>
          </div>
        </template>

        <!-- PLATE VIEW: source + overlay -->
        <div v-show="tabView === 'plate'">
          <div v-if="!imageUrl" class="plate plate-empty">
            <el-empty description="Chưa có ảnh — upload ở panel bên trái">
              <template #image><el-icon :size="56"><Picture /></el-icon></template>
            </el-empty>
          </div>

          <div
            v-else
            class="plate"
            v-loading="loading"
            element-loading-text="Đang xử lý..."
          >
            <div class="plate-inner">
              <img
                ref="imageEl"
                :src="imageUrl"
                class="plate-img"
                @load="onImageLoad"
                alt="input"
              />
              <svg
                v-if="naturalSize.w > 0"
                class="plate-overlay"
                :viewBox="viewBox"
                preserveAspectRatio="none"
              >
                <template v-for="{ det, idx } in filtered" :key="idx">
                  <polygon
                    v-if="showPolygons"
                    :points="polygonPoints(det)"
                    class="poly"
                    :class="{ hot: hoverIdx === idx }"
                  />
                  <rect
                    v-if="showBoxes"
                    :x="det.bbox.x"
                    :y="det.bbox.y"
                    :width="det.bbox.w"
                    :height="det.bbox.h"
                    class="box"
                    :class="{ hot: hoverIdx === idx }"
                  />
                  <text
                    v-if="showLabels"
                    :x="det.bbox.x + 4"
                    :y="Math.max(12, det.bbox.y - 4)"
                    class="lbl"
                  >#{{ idx + 1 }} · {{ det.score.toFixed(2) }}</text>
                </template>
              </svg>
            </div>
          </div>
        </div>

        <!-- RENDERED VIEW -->
        <div v-show="tabView === 'rendered'">
          <div v-if="!renderedUrl" class="plate plate-empty">
            <el-empty description="Nhấn “Inpaint + Render” để sinh ảnh đã dịch." />
          </div>
          <div v-else class="plate" v-loading="rendering" element-loading-text="Đang render...">
            <div class="plate-inner">
              <img :src="renderedUrl" class="plate-img" alt="rendered" />
            </div>
          </div>
        </div>

        <el-alert
          v-if="error"
          type="error"
          :title="error"
          show-icon
          :closable="false"
          class="err-alert"
        />
      </el-card>
    </el-col>

    <!-- RIGHT COLUMN -->
    <el-col :xs="24" :sm="24" :md="6" :lg="6" :xl="6">
      <el-card shadow="never">
        <template #header>
          <div class="card-header">
            <span>Transcript</span>
            <el-space :size="6">
              <el-button
                size="small"
                :icon="CopyDocument"
                :disabled="!result?.ocr_enabled || filtered.length === 0"
                @click="copyAllTranscript"
              >OCR</el-button>
              <el-button
                size="small"
                :icon="CopyDocument"
                :disabled="translatedCount === 0"
                type="primary"
                plain
                @click="copyAllTranslations"
              >Dịch</el-button>
            </el-space>
          </div>
        </template>

        <el-empty v-if="!result" :image-size="60" description="Upload ảnh để bắt đầu." />
        <el-empty v-else-if="!result.ocr_enabled" :image-size="60" description="OCR đang tắt." />
        <el-empty v-else-if="filtered.length === 0" :image-size="60" description="Không phát hiện text." />

        <div v-else class="rec-list">
          <div
            v-for="{ det, idx } in filtered"
            :key="idx"
            class="rec-item"
            :class="{ hot: hoverIdx === idx }"
            @mouseenter="hoverIdx = idx"
            @mouseleave="hoverIdx = null"
          >
            <div class="rec-head">
              <el-tag size="small" type="primary" effect="dark">#{{ idx + 1 }}</el-tag>
              <el-tag v-if="det.text?.rotated" size="small" type="warning">vertical</el-tag>
              <el-tag size="small" type="info" effect="plain">det {{ det.score.toFixed(2) }}</el-tag>
              <el-tag v-if="det.text" size="small" type="info" effect="plain">
                ocr {{ det.text.confidence.toFixed(2) }}
              </el-tag>
              <el-button
                v-if="det.text?.text"
                size="small"
                text
                :icon="CopyDocument"
                class="rec-copy"
                @click="copyOne(det.text!.text)"
              />
            </div>
            <div class="rec-text" :class="{ empty: !det.text?.text }">
              {{ det.text?.text || '(không nhận diện)' }}
            </div>
            <div v-if="det.translation" class="rec-tr">
              <span class="rec-tr-arrow">→</span>
              <span class="rec-tr-text">{{ det.translation }}</span>
              <el-button
                size="small"
                text
                :icon="CopyDocument"
                class="rec-copy"
                @click="copyOne(det.translation!)"
              />
            </div>
          </div>
        </div>
      </el-card>
    </el-col>
  </el-row>
</template>

<style scoped>
.layout { margin: 0; }
.side :deep(.el-space__item) { width: 100%; }

.card-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
  font-weight: 600;
}
.header-actions { display: flex; gap: 8px; align-items: center; }

.reset-btn { margin-top: 12px; width: 100%; }

:deep(.el-form-item) { margin-bottom: 12px; }
:deep(.el-form-item:last-child) { margin-bottom: 0; }

.canvas-card :deep(.el-card__body) { padding: 0; }

.plate {
  display: flex;
  align-items: center;
  justify-content: center;
  min-height: 60vh;
  padding: 16px;
  background: var(--el-fill-color-lighter);
}
.plate-empty { min-height: 60vh; }
.plate-inner { position: relative; display: inline-block; max-width: 100%; }
.plate-img { display: block; max-width: 100%; max-height: 78vh; height: auto; }
.plate-overlay {
  position: absolute; inset: 0;
  width: 100%; height: 100%;
  pointer-events: none;
}

.poly {
  fill: rgba(64, 158, 255, 0.15);
  stroke: var(--el-color-primary);
  stroke-width: 2;
  vector-effect: non-scaling-stroke;
}
.poly.hot { fill: rgba(64, 158, 255, 0.35); stroke-width: 3; }
.box {
  fill: none;
  stroke: var(--el-color-danger);
  stroke-width: 2;
  stroke-dasharray: 4 3;
  vector-effect: non-scaling-stroke;
}
.box.hot { stroke-dasharray: none; stroke-width: 3; }
.lbl {
  fill: var(--el-color-danger);
  font: 600 12px ui-monospace, monospace;
  paint-order: stroke;
  stroke: #fff;
  stroke-width: 3;
  stroke-linejoin: round;
}

.err-alert { margin: 12px; }

.rec-list {
  display: flex;
  flex-direction: column;
  gap: 8px;
  max-height: 72vh;
  overflow-y: auto;
}
.rec-item {
  border: 1px solid var(--el-border-color-lighter);
  border-radius: var(--el-border-radius-base);
  padding: 8px 10px;
  transition: background-color 0.15s, border-color 0.15s;
}
.rec-item:hover, .rec-item.hot {
  background: var(--el-fill-color-light);
  border-color: var(--el-color-primary-light-5);
}
.rec-head {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  margin-bottom: 6px;
}
.rec-copy { margin-left: auto; }
.rec-text {
  font-size: 14px;
  line-height: 1.5;
  color: var(--el-text-color-primary);
  word-break: break-word;
}
.rec-text.empty {
  font-style: italic;
  color: var(--el-text-color-secondary);
  font-size: 12px;
}
.rec-tr {
  display: flex;
  align-items: flex-start;
  gap: 6px;
  margin-top: 6px;
  padding-top: 6px;
  border-top: 1px dashed var(--el-border-color-lighter);
  font-size: 14px;
  line-height: 1.5;
  color: var(--el-color-primary);
}
.rec-tr-arrow { color: var(--el-color-success); font-weight: 700; }
.rec-tr-text { flex: 1; word-break: break-word; }
</style>
