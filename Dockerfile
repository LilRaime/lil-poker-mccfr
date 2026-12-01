FROM rust:1-slim AS builder

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    && rm -rf /var/lib/apt/lists/*

COPY Cargo.toml Cargo.lock ./

RUN mkdir -p src/bin benches && \
    printf 'pub fn _dummy() {}\n' > src/lib.rs && \
    printf 'fn main() {}\n' > src/bin/play_live.rs && \
    printf 'fn main() {}\n' > benches/hot_paths.rs && \
    cargo build --release --bin play_live && \
    rm -rf src benches

COPY src ./src
COPY benches ./benches
RUN touch src/lib.rs src/bin/play_live.rs && \
    cargo build --release --bin play_live

COPY models /app/models
RUN chmod -R u=rwX,go=rX /app/models && \
    chmod a+w /app/models && \
    if [ -f /app/models/opponent_profiles.json ]; then chmod a+w /app/models/opponent_profiles.json; fi

FROM gcr.io/distroless/cc-debian12

WORKDIR /app

COPY --from=builder /app/target/release/play_live /usr/local/bin/play_live
COPY --from=builder /app/models ./models

ENTRYPOINT ["/usr/local/bin/play_live"]
