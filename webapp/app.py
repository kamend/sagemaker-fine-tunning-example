"""Web UI for testing the restaurant review analyzer endpoint."""

import json

import boto3
from flask import Flask, jsonify, render_template, request

from config import ENDPOINT_NAME, REGION

app = Flask(__name__)

runtime = boto3.client("sagemaker-runtime", region_name=REGION)

SYSTEM_PROMPT = (
    "You are a restaurant review analyzer. "
    "Extract structured information from the review and return valid JSON."
)


def invoke_endpoint(review_text):
    """Call the SageMaker endpoint with a review and return the raw response."""
    payload = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": review_text},
        ],
        "parameters": {"max_new_tokens": 256, "temperature": 0.1},
    }

    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Accept="application/json",
        Body=json.dumps(payload),
    )

    body = response["Body"].read().decode("utf-8")
    result = json.loads(body)

    if isinstance(result, list):
        result = result[0]
    if isinstance(result, str):
        result = json.loads(result)

    return result.get("generated_text", str(result))


def parse_model_response(raw_text):
    """Parse the model's raw text response into a structured dict."""
    if not raw_text:
        return None

    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        pass

    text = raw_text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

    start = raw_text.find("{")
    end = raw_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(raw_text[start:end + 1])
        except json.JSONDecodeError:
            pass

    return None


@app.route("/")
def index():
    return render_template("index.html", endpoint_name=ENDPOINT_NAME)


@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    review = data.get("review", "").strip()

    if not review:
        return jsonify({"error": "No review text provided"}), 400

    try:
        raw_text = invoke_endpoint(review)
        parsed = parse_model_response(raw_text)
        return jsonify({"raw": raw_text, "parsed": parsed})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)
