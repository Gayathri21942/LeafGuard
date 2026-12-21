import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// In dev, forward API calls to the FastAPI backend on :8000.
// In production the backend serves the built frontend, so calls are same-origin.
const backend = 'http://localhost:8000'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/predict': backend,
      '/health': backend,
      '/classes': backend,
    },
  },
})
