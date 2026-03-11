/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./app/**/*.{js,ts,jsx,tsx}",
    "./components/**/*.{js,ts,jsx,tsx}"
  ],
  theme: {
    extend: {
      colors: {
        "traffic-bg": "#050816",
        "traffic-card": "#0f172a",
        "traffic-accent": "#38bdf8",
        "traffic-danger": "#ef4444",
        "traffic-success": "#22c55e"
      }
    }
  },
  plugins: []
};

