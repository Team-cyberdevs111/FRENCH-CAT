import { env } from 'node:process';

const backend = env.BACKEND_ORIGIN?.replace(/\/+$/, '');
if (!backend || !/^https:\/\/[a-z0-9-]+\.onrender\.com$/.test(backend)) {
  throw new Error('Set BACKEND_ORIGIN to the HTTPS origin of your Render service.');
}

export const config = {
  framework: 'vite',
  installCommand: 'npm ci',
  buildCommand: 'npm run build',
  outputDirectory: 'dist',
  rewrites: [
    { source: '/api/:path*', destination: `${backend}/:path*` },
    { source: '/auth/oauth/:path*', destination: `${backend}/auth/oauth/:path*` },
    { source: '/(.*)', destination: '/index.html' },
  ],
};
