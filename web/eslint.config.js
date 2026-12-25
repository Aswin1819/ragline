import js from "@eslint/js";
import globals from "globals";

// The UI source lives in the Python package (src/ragline/web/static). Run from the repo root:
//   npx --prefix web eslint -c web/eslint.config.js src/ragline/web/static web
export default [
  { ignores: ["web/node_modules/**", "docs/**", "**/*.min.js"] },
  js.configs.recommended,
  {
    files: ["src/ragline/web/static/**/*.js", "web/**/*.js", "web/**/*.mjs"],
    languageOptions: { ecmaVersion: 2023, sourceType: "module", globals: { ...globals.browser, ...globals.node } },
    rules: {
      "no-unused-vars": ["error", { argsIgnorePattern: "^_" }],
      eqeqeq: ["error", "always"],
      "prefer-const": "error",
      "no-var": "error",
    },
  },
];
