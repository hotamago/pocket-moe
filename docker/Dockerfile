# Image chạy llama-server + proxy omp bằng chính scripts/run.sh của repo.
#
# Dựng KHÔNG cần mạng trong lúc build (nhiều máy chủ có Docker nhưng container không ra được internet):
# mọi thứ được tải và kiểm SHA-256 sẵn trên máy chủ bằng
#     bash scripts/download.sh --docker
# rồi COPY vào: bin/ (llama.cpp + thư viện CUDA của bản build đã chọn) và gói libgomp1 (.deb) trong downloads/.
# Model KHÔNG nằm trong image: compose.yaml gắn thư mục models/ (chỉ đọc) vào /models.
#
# Base Debian trixie có sẵn Python cho proxy. Driver NVIDIA (libcuda) do NVIDIA Container Toolkit gắn vào lúc chạy.
FROM python:3.13.17-slim-trixie

ARG LIBGOMP1_DEB=libgomp1_14.2.0-19_amd64.deb
ARG LIBGOMP1_SHA256=72b7a1a33c48f3195efeb044111b34ae684b1e640bb6495c832443b798601cd5

COPY downloads/${LIBGOMP1_DEB} /tmp/libgomp1.deb
RUN set -eux; \
    echo "${LIBGOMP1_SHA256}  /tmp/libgomp1.deb" | sha256sum -c -; \
    dpkg -i /tmp/libgomp1.deb; \
    rm /tmp/libgomp1.deb

WORKDIR /app
COPY bin/ /app/bin/
# Thiếu thư viện nào (trừ libcuda do runtime gắn vào) thì dừng build ngay
RUN set -eux; \
    test -x /app/bin/llama-server; \
    ! LD_LIBRARY_PATH=/app/bin ldd /app/bin/llama-server /app/bin/libggml-cuda.so 2>/dev/null | grep 'not found' | grep -v 'libcuda.so'

COPY config.example.env /app/
COPY scripts/ /app/scripts/
COPY docker/entrypoint.sh /app/docker/entrypoint.sh

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["bash", "/app/docker/entrypoint.sh"]
