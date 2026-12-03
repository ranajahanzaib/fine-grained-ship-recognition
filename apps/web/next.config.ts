import type { NextConfig } from "next";
const nextConfig: NextConfig = {
  reactStrictMode: true,
  distDir: process.env.NEXT_DIST_DIR ?? ".next",
  webpack(config) {
    config.watchOptions = {
      ...config.watchOptions,
      ignored: [
        "**/node_modules/**",
        "**/.venv/**",
        "**/target/**",
        "**/.git/**",
        "**/data/**",
        "**/artifacts/**",
        "**/playwright-build/**",
      ],
    };
    return config;
  },
};
export default nextConfig;
