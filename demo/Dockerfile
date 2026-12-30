# The demo page as a container. Build from the root of the repository:
#
#     docker build -f demo/Dockerfile -t ts-detection-demo .
#     docker run -p 8765:8765 ts-detection-demo
#
# The image holds the package, the weights of the repository and the example series; nothing is downloaded at run time.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app

# The CPU build of torch first: the default Linux wheel brings several GB of CUDA libraries.
RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.5"

# The package in place (editable), so that it finds weights/ next to it.
COPY pyproject.toml README.md MANIFEST.in ./
COPY third_party ./third_party
COPY tsdetect ./tsdetect
# psycopg: only for ratings kept in PostgreSQL (DATABASE_URL); it is not loaded otherwise.
RUN pip install -e . fastapi uvicorn openpyxl defusedxml xlrd pyarrow "psycopg[binary]"

COPY weights ./weights
COPY examples ./examples
COPY demo ./demo

EXPOSE 8765
# A hosting platform gives the port in PORT.
CMD ["sh", "-c", "exec python demo/app.py --host 0.0.0.0 --port ${PORT:-8765}"]
