import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  base: '/adam/analytical-os/',
  plugins: [react()],
  resolve: {
    alias: {
      '@skins': path.resolve(__dirname, '../assets/skins'),
      '@cartridges': path.resolve(__dirname, '../assets/cartridges'),
    },
  },
  server: {
    fs: {
      allow: [path.resolve(__dirname, '..')],
    },
  },
});
