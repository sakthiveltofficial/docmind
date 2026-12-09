/** @type {import('next').NextConfig} */

// Local development (backend running on the host, not in Docker): Next.js proxies the API
// prefixes the same way the nginx gateway does in Docker. Unset in Docker builds, where
// nginx owns /api/* and these rewrites are never reached.
const INGEST = process.env.DEV_INGEST_API; // e.g. http://127.0.0.1:8001
const QUERY = process.env.DEV_QUERY_API; //   e.g. http://127.0.0.1:8002

const nextConfig = {
  output: "standalone",
  reactStrictMode: true,
  poweredByHeader: false,
  // Without this, gzip buffers the SSE streams through the dev proxy.
  compress: !(INGEST || QUERY),
  async rewrites() {
    if (!INGEST || !QUERY) return [];
    return [
      { source: "/api/ingest/:path*", destination: `${INGEST}/:path*` },
      { source: "/api/query/:path*", destination: `${QUERY}/:path*` },
    ];
  },
};

export default nextConfig;
