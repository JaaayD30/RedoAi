/** @type {import('next').NextConfig} */
const nextConfig = {
  // 1. Existing configuration
  reactStrictMode: true,

  webpack: (config, { isServer }) => {
    if (!isServer) {
      config.resolve.fallback = {
        ...config.resolve.fallback,
        fs: false,
        net: false,
        tls: false,
      };
    }
    return config;
  },

  // 2. CRITICAL FIX: Add the asynchronous rewrites function for the proxy
  async rewrites() {
    return [
      {
        // Source: Matches all requests starting with /api/
        source: '/api/:path*',
        // Destination: Forwards the request to your FastAPI server running on port 8000.
        // The :path* ensures /api/process and /api/copyright-check are correctly forwarded.
        destination: 'http://localhost:8000/api/:path*',
      },
    ];
  },
};

export default nextConfig;