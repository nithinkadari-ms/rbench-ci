# Production-like image of the harness for the portability workflow (not pushed anywhere).
#
# Build context: the source checkout (the workflow runs `docker build -f _ci/portability/Dockerfile .`
# from it); Dockerfile.dockerignore next to this file keeps .git, target, .models and the CI
# checkout out of the context except _ci/portability.
#
# Runtime: Debian 13 slim with Python 3.12, a non-root user, the worker, the Office renderers and
# the `contextual` wheel. Models are mounted read-only at /models (not baked: 690 MB that change
# with models/manifest.json, not with the code). Run it with a read-only root filesystem, a tmpfs
# on /tmp and a writable volume on /data (the blob store):
#
#   docker run --read-only --tmpfs /tmp --memory=6g -v models:/models:ro -v data:/data \
#     -e CONTEXTUAL_TEST_POSTGRES_URL=postgres://... contextual-portability:ci python3 your_app.py
#
# Built on the same Debian release it runs on: binaries linked on a newer glibc can need symbol
# versions the runtime image lacks. Debian 13 is the oldest Debian that links: ONNX Runtime 1.31's
# prebuilt static library (ort-sys) needs GCC 13's libstdc++ (GLIBCXX_3.4.31, _M_replace_cold),
# and Debian 12 has GCC 12's.

FROM rust:1-trixie AS build
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv binutils \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
# rust-toolchain.toml pins the compiler; install it explicitly (rustup no longer installs on use).
RUN rustup toolchain install && rustc --version
RUN cargo build --release --locked -p contextual-worker --bin contextual-worker --example e2e
RUN python3 -m venv /opt/maturin \
 && /opt/maturin/bin/pip install --quiet maturin==1.8.3 \
 && /opt/maturin/bin/maturin build --release --locked -m crates/contextual-py/Cargo.toml -o /wheels
RUN python3 _ci/portability/build_renderers.py --dest /renderers --work /tmp/renderers \
      --patch scripts/patch_renderers_zip9.py \
 && rm -rf /tmp/renderers
RUN mkdir -p /out/bin \
 && cp target/release/contextual-worker target/release/examples/e2e /renderers/wordcraft-cli /renderers/deckcraft-cli /out/bin/ \
 && strip /out/bin/contextual-worker /out/bin/e2e \
 && python3 _ci/portability/platform_info.py --meta /out/build-info.json --platform docker-build \
      --binary /out/bin/contextual-worker --binary /out/bin/wordcraft-cli --binary /out/bin/deckcraft-cli

FROM python:3.12-slim-trixie
# Fonts: docling.rs draws PDF text in non-embedded fonts (the standard 14) with the host's
# faces; without any, glyphs become outlined boxes and the layout model sees a different page.
# Liberation and DejaVu are what the ubuntu CI runner has.
RUN apt-get update \
 && apt-get install -y --no-install-recommends fonts-liberation fonts-dejavu-core \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --uid 10001 --create-home --home-dir /home/app --shell /usr/sbin/nologin app \
 && mkdir -p /data /models \
 && chown app:app /data
COPY --from=build /wheels /tmp/wheels
RUN pip install --no-cache-dir /tmp/wheels/*.whl && rm -rf /tmp/wheels
COPY --from=build /out/bin/ /app/bin/
COPY --from=build /out/build-info.json /app/build-info.json
COPY _ci/portability/*.py /app/portability/
ENV HOME=/home/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CONTEXTUAL_MODELS_DIR=/models
WORKDIR /app
VOLUME ["/data"]
USER 10001:10001
CMD ["python3", "-c", "import contextual; print(sorted(t['name'] for t in contextual.tool_definitions()))"]
