FROM rust:1-trixie AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates/api/Cargo.toml crates/api/Cargo.toml
COPY crates/api/src crates/api/src
RUN cargo build --release --locked -p sar-platform-api

FROM debian:trixie-slim AS runtime
RUN useradd --system --uid 10001 --create-home apiuser && apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=build --chown=apiuser:apiuser /src/target/release/sar-platform-api /app/sar-platform-api
USER apiuser
ENV API_ADDR=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["/app/sar-platform-api"]
