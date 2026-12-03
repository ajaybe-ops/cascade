# syntax=docker/dockerfile:1.7

# ---------------------------------------------------------------------------
# Build stage: compile TypeScript and install dev dependencies.
# ---------------------------------------------------------------------------
FROM node:24-bookworm-slim AS build

WORKDIR /app

ENV NPM_CONFIG_UPDATE_NOTIFIER=false \
    NPM_CONFIG_FUND=false

# better-sqlite3 is native. Keep a compiler in the build stages so `npm ci`
# works even when no prebuilt binary exists for the target platform.
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 make g++ \
    && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json ./
RUN npm ci

COPY tsconfig.json ./
COPY src ./src
RUN npm run build

# ---------------------------------------------------------------------------
# Production dependencies: keep native build tools out of the runtime image.
# ---------------------------------------------------------------------------
FROM node:24-bookworm-slim AS prod-deps

WORKDIR /app

ENV NPM_CONFIG_UPDATE_NOTIFIER=false \
    NPM_CONFIG_FUND=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 make g++ \
    && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json ./
RUN npm ci --omit=dev \
    && npm rebuild better-sqlite3 \
    && npm cache clean --force

# ---------------------------------------------------------------------------
# Runtime: non-root, tini as PID 1, no compiler toolchain.
# ---------------------------------------------------------------------------
FROM node:24-bookworm-slim AS runtime

WORKDIR /app

ENV NODE_ENV=production \
    NPM_CONFIG_UPDATE_NOTIFIER=false \
    NPM_CONFIG_FUND=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends tini ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY package.json package-lock.json ./
COPY --from=prod-deps /app/node_modules ./node_modules
COPY --from=build /app/dist ./dist
COPY .env.example ./.env.example

# The orchestrator writes SQLite here. The named volume in compose inherits
# this ownership the first time it is mounted.
RUN mkdir -p /app/data \
    && chown -R node:node /app

USER node

EXPOSE 8080

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["node", "dist/orchestrator.js"]
