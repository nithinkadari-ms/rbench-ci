FROM ubuntu:22.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates curl g++-10 gcc-10 git lld make m4 pkg-config python3 unzip zip zlib1g-dev \
    && update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-10 30 \
    && update-alternatives --install /usr/bin/g++ g++ /usr/bin/g++-10 30 \
    && update-alternatives --install /usr/bin/cc cc /usr/bin/gcc 30 \
    && update-alternatives --install /usr/bin/c++ c++ /usr/bin/g++ 30
RUN curl -fsSL --retry 3 \
    https://github.com/bazelbuild/bazel/releases/download/6.2.0/bazel-6.2.0-linux-x86_64 \
    -o /usr/local/bin/bazel && chmod 0755 /usr/local/bin/bazel
WORKDIR /src
COPY . .
RUN test "$(cat .bazelversion)" = 6.2.0 \
    && bazel build -c opt --jobs=3 --local_ram_resources=11000 \
       @com_google_protobuf//:protobuf_headers @com_google_protobuf//:protobuf_lite \
       @com_google_protobuf//:protobuf @com_google_protobuf//:protoc \
    && bazel build -c opt --jobs=3 --local_ram_resources=11000 --strip=always \
       --define='TYPESENSE_VERSION="107fca9"' //:typesense-server \
    && install -m 0755 bazel-bin/typesense-server /server

FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /server /opt/server
ENTRYPOINT ["/opt/server"]
