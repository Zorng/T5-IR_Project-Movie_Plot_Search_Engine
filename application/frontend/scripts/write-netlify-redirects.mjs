import { writeFile } from 'node:fs/promises'

// The hostname is public configuration, never an API credential.
const value = process.env.RENDER_API_ORIGIN
if (!value) {
  throw new Error('Set RENDER_API_ORIGIN to your Render service URL in Netlify build settings.')
}

let url
try {
  url = new URL(value)
} catch {
  throw new Error('RENDER_API_ORIGIN must be a valid HTTPS origin, e.g. https://example.onrender.com')
}
if (
  value.trim() !== value ||
  url.protocol !== 'https:' ||
  url.username || url.password ||
  url.pathname !== '/' || url.search || url.hash
) {
  throw new Error('RENDER_API_ORIGIN must be an HTTPS origin without credentials, a path, query or fragment.')
}

await writeFile('dist/_redirects', `/api/*  ${url.origin}/api/:splat  200\n`, 'utf8')
console.log(`Netlify API proxy configured for ${url.origin}`)
