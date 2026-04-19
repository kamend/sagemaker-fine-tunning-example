"""Shared configuration for locally-run tutorial scripts.

Values are loaded from the project-root .env file. See .env.example for
the full list of tunables and their defaults.

Scripts that run inside SageMaker (training/sagemaker/*.py) do NOT use
this module — they receive hyperparameters via CLI args and read paths
from SM_* environment variables.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

# AWS
REGION = os.getenv("REGION", "us-east-1")
ROLE_NAME = os.getenv("ROLE_NAME", "KamendSageMakerExecutionRole")

# Model
MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")

# SageMaker
TRAINING_INSTANCE = os.getenv("TRAINING_INSTANCE", "ml.g5.2xlarge")
INFERENCE_INSTANCE = os.getenv("INFERENCE_INSTANCE", "ml.g5.xlarge")
ENDPOINT_NAME = os.getenv("ENDPOINT_NAME", "qwen-3b-review")

# S3
S3_PREFIX = os.getenv("S3_PREFIX", "review-finetune")

# HuggingFace container versions
TRANSFORMERS_VERSION = os.getenv("TRANSFORMERS_VERSION", "4.49.0")
TRAINING_PYTORCH_VERSION = os.getenv("TRAINING_PYTORCH_VERSION", "2.5.1")
TRAINING_PY_VERSION = os.getenv("TRAINING_PY_VERSION", "py311")
INFERENCE_PYTORCH_VERSION = os.getenv("INFERENCE_PYTORCH_VERSION", "2.6.0")
INFERENCE_PY_VERSION = os.getenv("INFERENCE_PY_VERSION", "py312")
