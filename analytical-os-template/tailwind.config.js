/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        app: 'var(--bg-app)',
        surface: 'var(--bg-surface)',
        elevated: 'var(--bg-elevated)',
        inset: 'var(--bg-inset)',
        primary: 'var(--text-primary)',
        muted: 'var(--text-muted)',
        border: 'var(--border-color)',
        accent: 'var(--accent-primary)',
        accent2: 'var(--accent-secondary)',
        warn: 'var(--accent-warn)',
        danger: 'var(--accent-danger)',
      },
      fontFamily: {
        ui: ['var(--font-ui)'],
        mono: ['var(--font-mono)'],
        serif: ['var(--font-serif)'],
      },
      borderRadius: {
        panel: 'var(--radius-panel)',
      },
    },
  },
  plugins: [],
};
