"""The one v1 consumer: subscribe to validated calls and surface them to coaches.

Scoreboard overlay and broadcast JSON feed are future consumers on the SAME bus —
they subscribe to the same topic with their own subscriptions, no producer change.
This file is both a library (``handle_message``) and a runnable subscriber.
"""

from __future__ import annotations

import json

from vra.config import settings
from vra.report.schema import ValidatedCall


def handle_message(data: bytes) -> ValidatedCall:
    """Parse a Pub/Sub message body into a ValidatedCall and render it.

    Pure + testable: no network. The subscriber loop calls this per message.
    """
    call = ValidatedCall.model_validate_json(data)
    d = call.draft
    cite = d.citations[0] if d.citations else None
    print(
        f"📣 COACH ALERT — {d.foul_type.value.upper()} ({call.verdict.value}) "
        f"@ {d.timestamp_s:.1f}s | confidence {d.confidence:.0%} | "
        f"rule {cite.rule_id if cite else 'n/a'} | ref {call.ref_id}"
    )
    return call


def run_subscriber(subscription: str = "vra-coaches-view") -> None:  # pragma: no cover
    """Block and consume validated calls. Requires the ``cloud`` extra + creds."""
    from google.cloud import pubsub_v1

    subscriber = pubsub_v1.SubscriberClient()
    sub_path = subscriber.subscription_path(settings.gcp_project, subscription)

    def _cb(message) -> None:
        try:
            handle_message(message.data)
            message.ack()
        except (json.JSONDecodeError, ValueError) as exc:
            print(f"⚠️ bad message, nacking: {exc}")
            message.nack()

    print(f"Listening on {sub_path} …")
    future = subscriber.subscribe(sub_path, callback=_cb)
    future.result()


if __name__ == "__main__":  # pragma: no cover
    run_subscriber()
