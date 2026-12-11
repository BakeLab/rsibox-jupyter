// ESLint flat config: type-aware, bug-oriented rules for the JupyterLab frontend.
import eslint from '@eslint/js';
import { defineConfig } from 'eslint/config';
import tseslint from 'typescript-eslint';

export default defineConfig(
  {
    ignores: [
      'lib/**',
      '.venv/**',
      'dist/**',
      'build/**',
      'node_modules/**',
      'rsibox_jupyter/labextension/**',
      'style/**',
      'eslint.config.mjs'
    ]
  },
  eslint.configs.recommended,
  tseslint.configs.strictTypeChecked,
  {
    files: ['src/**/*.ts'],
    languageOptions: {
      parserOptions: {
        projectService: true,
        tsconfigRootDir: import.meta.dirname
      }
    },
    rules: {
      '@typescript-eslint/no-floating-promises': 'error',
      '@typescript-eslint/no-misused-promises': 'error',
      '@typescript-eslint/switch-exhaustiveness-check': 'error',
      '@typescript-eslint/no-unnecessary-condition': 'error',
      '@typescript-eslint/no-unsafe-argument': 'error',
      '@typescript-eslint/no-unsafe-assignment': 'error',
      '@typescript-eslint/no-unsafe-call': 'error',
      '@typescript-eslint/no-unsafe-member-access': 'error',
      '@typescript-eslint/no-unsafe-return': 'error',
      '@typescript-eslint/restrict-template-expressions': [
        'error',
        { allowNumber: true }
      ],
      '@typescript-eslint/strict-boolean-expressions': [
        'error',
        { allowString: true, allowNullableString: true, allowNullableBoolean: true }
      ],
      'no-restricted-properties': [
        'error',
        {
          property: 'innerHTML',
          message: 'Use textContent / DOM APIs; never inject server data as HTML.'
        },
        {
          property: 'outerHTML',
          message: 'Use textContent / DOM APIs; never inject server data as HTML.'
        }
      ],
      'no-restricted-syntax': [
        'error',
        {
          selector: "CallExpression[callee.property.name='insertAdjacentHTML']",
          message: 'Use DOM APIs; never inject server data as HTML.'
        }
      ],
      eqeqeq: ['error', 'always']
    }
  }
);
