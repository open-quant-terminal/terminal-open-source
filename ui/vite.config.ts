import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  // Texts are translated where JSX is created: see src/jsx.ts.
  resolve: { alias: [{ find: /^react\/jsx-runtime$/, replacement: fileURLToPath(new URL('./src/jsx.ts', import.meta.url)) }] },
  build: { outDir: '../openterminal/static', emptyOutDir: true, chunkSizeWarningLimit: 900,
    // Libraries and English texts apart, so that no file grows past what the leak guard accepts.
    rollupOptions: { output: { manualChunks: id => id.includes('node_modules') ? 'libraries' : /\/src\/en[-\w]*\.ts$/.test(id) ? 'english' : undefined } } },
  server: { proxy: { '/api': { target: 'http://127.0.0.1:8765', changeOrigin: false } } },
})
