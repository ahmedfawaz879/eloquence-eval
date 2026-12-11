# GPU environment for training and evaluation.
#   docker build -t eloquence-eval .
#   docker run --gpus all -v /data:/data -v $PWD/outputs:/app/outputs eloquence-eval run -c configs/default.yaml \
#       --set paths.pub_release_dir=/data/pub_release --set paths.brats_root=/data/brats2024
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[models,registration]"
COPY configs ./configs
COPY results ./results

ENTRYPOINT ["eloquence-eval"]
CMD ["--help"]
