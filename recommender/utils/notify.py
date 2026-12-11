import json
import os
import urllib.error
import urllib.request

from dotenv import load_dotenv

load_dotenv()


def send_slack_message(text: str) -> None:
    webhook_url = os.environ.get("SLACK_WEBHOOK_URL")
    if not webhook_url:
        raise OSError("SLACK_WEBHOOK_URL is not set in environment variables.")

    payload = {"text": text}
    data = json.dumps(payload).encode("utf-8")

    request = urllib.request.Request(
        webhook_url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(request) as response:
        if response.status != 200:
            raise urllib.error.HTTPError(
                webhook_url,
                response.status,
                f"Slack webhook returned HTTP {response.status}",
                response.headers,
                None,
            )
