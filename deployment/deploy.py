"""Deploy a trained model to a SageMaker endpoint."""

import argparse

import boto3
import sagemaker
from sagemaker.huggingface import HuggingFaceModel

from config import (
    ENDPOINT_NAME,
    INFERENCE_INSTANCE,
    INFERENCE_PY_VERSION,
    INFERENCE_PYTORCH_VERSION,
    REGION,
    ROLE_NAME,
    TRANSFORMERS_VERSION,
)


def get_role_arn(role_name: str) -> str:
    iam = boto3.client("iam", region_name=REGION)
    role = iam.get_role(RoleName=role_name)
    return role["Role"]["Arn"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-data", type=str, required=True, help="S3 URI of model.tar.gz")
    args = parser.parse_args()

    boto_session = boto3.Session(region_name=REGION)
    sagemaker_session = sagemaker.Session(boto_session=boto_session)
    role_arn = get_role_arn(ROLE_NAME)

    model = HuggingFaceModel(
        model_data=args.model_data,
        role=role_arn,
        transformers_version=TRANSFORMERS_VERSION,
        pytorch_version=INFERENCE_PYTORCH_VERSION,
        py_version=INFERENCE_PY_VERSION,
        sagemaker_session=sagemaker_session,
        env={"HF_TASK": "text-generation"},
    )

    print(f"Deploying to {INFERENCE_INSTANCE} as endpoint '{ENDPOINT_NAME}'...")
    predictor = model.deploy(
        initial_instance_count=1,
        instance_type=INFERENCE_INSTANCE,
        endpoint_name=ENDPOINT_NAME,
    )

    print(f"\nEndpoint deployed: {predictor.endpoint_name}")


if __name__ == "__main__":
    main()
