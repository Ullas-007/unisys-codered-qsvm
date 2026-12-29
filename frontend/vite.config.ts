import type { ServerResponse } from 'node:http'
import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  base: process.env.VITE_BASE_PATH || '/',
  plugins: [react(), tailwindcss()],
  server: {
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
        configure: (proxy) => {
          proxy.on('error', (_err, _req, res) => {
            if (res && 'writeHead' in res) {
              const httpRes = res as ServerResponse
              if (!httpRes.headersSent) {
                httpRes.writeHead(503, { 'Content-Type': 'application/json' })
              }
              httpRes.end(JSON.stringify({ status: 'offline' }))
            }
          })
        },
      },
    },
  },
})
