<script setup lang="ts">
import TextDetector from './components/TextDetector.vue'
</script>

<template>
  <el-container class="app">
    <el-header class="app-header" height="auto">
      <div class="header-row">
        <div class="brand">
          <span class="brand-name">kit_translate</span>
          <el-tag size="small" type="info" effect="plain" round>local</el-tag>
        </div>

        <el-steps
          :active="1"
          finish-status="success"
          process-status="process"
          simple
          class="pipeline-steps"
        >
          <el-step title="Detect" />
          <el-step title="Recognize" />
          <el-step title="Translate" />
          <el-step title="Render" />
        </el-steps>
      </div>
    </el-header>

    <el-main class="app-main">
      <TextDetector />
    </el-main>
  </el-container>
</template>

<style scoped>
.app { min-height: 100vh; }

.app-header {
  padding: 12px 20px;
  background: var(--el-bg-color);
  border-bottom: 1px solid var(--el-border-color);
}

.header-row {
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
}

.brand {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-right: 10px;
}
.brand-name {
  font-size: 16px;
  font-weight: 600;
  color: var(--el-text-color-primary);
}

.pipeline-steps {
  flex: 1;
  min-width: 420px;
  max-width: 760px;
}

.app-main { padding: 16px; }
</style>
