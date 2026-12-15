import { defineConfig } from 'vite';

export default defineConfig({
  base: '/bayesian-markov-sandbox/',
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
});
