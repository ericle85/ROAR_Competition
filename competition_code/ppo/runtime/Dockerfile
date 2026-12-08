FROM ubuntu:22.04
RUN apt-get update && apt-get install -y --no-install-recommends python3-pip \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir numpy==1.24.4 gymnasium==0.29.1 numba==0.59.1 \
    && pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
WORKDIR /app
COPY requirements.txt ./
RUN pip3 install --no-cache-dir -r requirements.txt
COPY runtime ./runtime
COPY STUDENT_POLICY.pt ./
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
CMD ["python3", "-u", "runtime/shadow.py"]
