# Pinned, multi-architecture (linux/amd64, linux/arm64) replication container
# for AILEE Trust Layer v11.0.0 empirical verification.
#
# Build: docker build -t ailee-repro:v11.0.0 .
# Run offline: docker run --rm --network=none ailee-repro:v11.0.0

FROM ubuntu:24.04@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ARG TARGETARCH
ENV DEBIAN_FRONTEND=noninteractive \
    TZ=UTC \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:/usr/local/cargo/bin:/usr/local/bin:${PATH}" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 1. System toolchain (Python 3.12 from Ubuntu 24.04, CMake, C++, OpenSSL)
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
      xz-utils \
      unzip \
      python3 \
      python3-pip \
      python3-venv \
      python3-dev \
      build-essential \
      cmake \
      openssl \
      pkg-config \
    && rm -rf /var/lib/apt/lists/*

# 2. Pinned Z3 4.16.0 official release (SHA-256 verified)
RUN set -eux; \
    ARCH="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "${ARCH}" in \
      amd64) Z3_ASSET="z3-4.16.0-x64-glibc-2.39.zip"; Z3_SHA256="7288c49a5bd6dbafd7b0b0d1f65956b91672da24b08f09242919af159be3418e" ;; \
      arm64) Z3_ASSET="z3-4.16.0-arm64-glibc-2.38.zip"; Z3_SHA256="87fcd963d3eecb0f12cf1c3ef0ad74e84a3a7bd3caed5d94445645ef94ae6274" ;; \
      *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://github.com/Z3Prover/z3/releases/download/z3-4.16.0/${Z3_ASSET}" -o /tmp/z3.zip; \
    echo "${Z3_SHA256}  /tmp/z3.zip" | sha256sum -c -; \
    unzip -q /tmp/z3.zip -d /tmp/z3; \
    Z3_BIN="$(find /tmp/z3 -type f -name z3 | head -n 1)"; \
    install -m 0755 "${Z3_BIN}" /usr/local/bin/z3; \
    rm -rf /tmp/z3 /tmp/z3.zip; \
    z3 -version | grep -q "4.16.0"

# 3. Pinned Node.js v24.3.0 official release (SHA-256 verified)
RUN set -eux; \
    ARCH="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "${ARCH}" in \
      amd64) NODE_ASSET="node-v24.3.0-linux-x64.tar.xz"; NODE_SHA256="a962afadaa8b94bae8bff87ddd6c11f7aae621032424ef05c0a4fe2537fa4de0" ;; \
      arm64) NODE_ASSET="node-v24.3.0-linux-arm64.tar.xz"; NODE_SHA256="9729d0ecc69fad6591e4e19b46854881e8cc9d865cf03fc951a8abc567854f5e" ;; \
      *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://nodejs.org/dist/v24.3.0/${NODE_ASSET}" -o /tmp/node.tar.xz; \
    echo "${NODE_SHA256}  /tmp/node.tar.xz" | sha256sum -c -; \
    tar -xJf /tmp/node.tar.xz -C /usr/local --strip-components=1; \
    rm -f /tmp/node.tar.xz; \
    node --version | grep -q "^v24\.3\.0$"

# 4. Pinned Bitcoin Core v30.2 official release (SHA-256 verified; offline regtest only)
RUN set -eux; \
    ARCH="${TARGETARCH:-$(dpkg --print-architecture)}"; \
    case "${ARCH}" in \
      amd64) BTC_ASSET="bitcoin-30.2-x86_64-linux-gnu.tar.gz"; BTC_SHA256="6aa7bb4feb699c4c6262dd23e4004191f6df7f373b5d5978b5bcdd4bb72f75d8" ;; \
      arm64) BTC_ASSET="bitcoin-30.2-aarch64-linux-gnu.tar.gz"; BTC_SHA256="73e76c14edc79808a0511c744d102ffbb494807ee90cbcba176568243254b532" ;; \
      *) echo "Unsupported arch: ${ARCH}" >&2; exit 1 ;; \
    esac; \
    curl -fsSL "https://bitcoincore.org/bin/bitcoin-core-30.2/${BTC_ASSET}" -o /tmp/bitcoin.tar.gz; \
    echo "${BTC_SHA256}  /tmp/bitcoin.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/bitcoin.tar.gz -C /tmp; \
    install -m 0755 /tmp/bitcoin-30.2/bin/bitcoind /usr/local/bin/bitcoind; \
    install -m 0755 /tmp/bitcoin-30.2/bin/bitcoin-cli /usr/local/bin/bitcoin-cli; \
    rm -rf /tmp/bitcoin-30.2 /tmp/bitcoin.tar.gz; \
    bitcoind -version | head -n 1 | grep -q "30\.2\.0"

# 5. Pinned Rust 1.93.1 toolchain
RUN curl -fsSL https://sh.rustup.rs | sh -s -- \
      -y --no-modify-path --default-toolchain 1.93.1 --profile minimal --component rustfmt,clippy \
    && rustc --version | grep -q "1\.93\.1"

# 6. Pinned Python environment
COPY requirements-repro.txt /tmp/requirements-repro.txt
COPY requirements-research.txt /tmp/requirements-research.txt
RUN python3 -m venv "${VIRTUAL_ENV}" \
    && python3 -m pip install --no-cache-dir --upgrade "pip>=24.0" \
    && python3 -m pip install --no-cache-dir -r /tmp/requirements-repro.txt -r /tmp/requirements-research.txt \
    && python3 -m pip check \
    && rm -f /tmp/requirements-repro.txt /tmp/requirements-research.txt

# 7. Pinned OpenSSL 3.5.0 CLI (FIPS 204 ML-DSA / FIPS 205 SLH-DSA; isolated prefix)
RUN set -eux; \
    curl -fsSL "https://github.com/openssl/openssl/releases/download/openssl-3.5.0/openssl-3.5.0.tar.gz" -o /tmp/openssl-3.5.0.tar.gz; \
    echo "344d0a79f1a9b08029b0744e2cc401a43f9c90acd1044d09a530b4885a8e9fc0  /tmp/openssl-3.5.0.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/openssl-3.5.0.tar.gz -C /tmp; \
    cd /tmp/openssl-3.5.0; \
    ./Configure --prefix=/usr/local/openssl-3.5 --openssldir=/usr/local/openssl-3.5 --libdir=lib -Wl,-rpath,/usr/local/openssl-3.5/lib no-tests no-docs; \
    make -j"$(nproc)"; \
    make install_sw; \
    cd /; \
    rm -rf /tmp/openssl-3.5.0 /tmp/openssl-3.5.0.tar.gz; \
    /usr/local/openssl-3.5/bin/openssl list -signature-algorithms | grep -q "SLH-DSA-SHA2-128s"

ENV OPENSSL_BIN=/usr/local/openssl-3.5/bin/openssl

# 8. Unprivileged execution user and staged offline workspace
# Git history stays excluded; optionally record the exact source revision at build time.
ARG AILEE_SOURCE_COMMIT=""
ENV AILEE_SOURCE_COMMIT=${AILEE_SOURCE_COMMIT}
RUN useradd -m -s /bin/bash ailee \
    && chown -R ailee:ailee /usr/local/cargo /usr/local/rustup /opt/venv

WORKDIR /workspace
COPY . /workspace
RUN chown -R ailee:ailee /workspace
USER ailee

RUN python3 -m pip install --no-cache-dir --no-deps --no-build-isolation -e . \
    && npm ci --prefix packages/ailee-ts \
    && cargo fetch --locked \
    && cargo build --bin ailee_commitment_check --locked

CMD ["./scripts/reproduce_empirical.sh", "--require-bitcoind", "--require-ts", "--require-cpp"]
