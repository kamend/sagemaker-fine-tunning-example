"""Local launcher: uploads data to S3 and starts a SageMaker training job."""

import os
from pathlib import Path

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFace

from config import (
    MODEL_ID,
    REGION,
    ROLE_NAME,
    S3_PREFIX,
    TRAINING_INSTANCE,
    TRAINING_PY_VERSION,
    TRAINING_PYTORCH_VERSION,
    TRANSFORMERS_VERSION,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
SAGEMAKER_SCRIPTS_DIR = Path(__file__).resolve().parent / "sagemaker"


def get_role_arn(role_name: str) -> str:
    iam = boto3.client("iam", region_name=REGION)
    role = iam.get_role(RoleName=role_name)
    return role["Role"]["Arn"]


def main():
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("HF_TOKEN not found. Set it in .env file.")

    boto_session = boto3.Session(region_name=REGION)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)
    role_arn = get_role_arn(ROLE_NAME)
    bucket = sagemaker_session.default_bucket()

    train_s3 = sagemaker_session.upload_data(
        path=str(DATA_DIR / "train.jsonl"),
        bucket=bucket,
        key_prefix=f"{S3_PREFIX}/data/train",
    )
    valid_s3 = sagemaker_session.upload_data(
        path=str(DATA_DIR / "valid.jsonl"),
        bucket=bucket,
        key_prefix=f"{S3_PREFIX}/data/validation",
    )
    print(f"Training data: {train_s3}")
    print(f"Validation data: {valid_s3}")

    hyperparameters = {
        "model_id": MODEL_ID,
        "epochs": 3,
        "batch_size": 4,
        "gradient_accumulation_steps": 4,
        "learning_rate": 2e-4,
        "max_seq_length": 1024,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "warmup_ratio": 0.1,
    }

    estimator = HuggingFace(
        entry_point="train.py",
        source_dir=str(SAGEMAKER_SCRIPTS_DIR),
        role=role_arn,
        instance_type=TRAINING_INSTANCE,
        instance_count=1,
        transformers_version=TRANSFORMERS_VERSION,
        pytorch_version=TRAINING_PYTORCH_VERSION,
        py_version=TRAINING_PY_VERSION,
        hyperparameters=hyperparameters,
        environment={"HF_TOKEN": hf_token},
        sagemaker_session=sagemaker_session,
    )

    estimator.fit({"train": train_s3, "validation": valid_s3})

    print("\nTraining complete!")
    print(f"Model artifact: {estimator.model_data}")


if __name__ == "__main__":
    main()
