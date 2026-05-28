"""Publish a ``ValidatedCall`` to GCP Pub/Sub.

The validated call serializes straight to JSON (pydantic), which is the message
body. ``google-cloud-pubsub`` lives in the ``cloud`` extra and is imported lazily,
so this module imports fine in CI; publishing just requires the extra + creds.
"""

from __future__ import annotations

from vra.config import settings
from vra.report.schema import ValidatedCall


def publish_call(call: ValidatedCall, topic: str | None = None) -> str:
    """Publish and return the Pub/Sub message id. No-op-safe guardrails:
    only actionable (approved/amended) calls should reach here."""
    if not call.is_actionable:
        raise ValueError("refusing to publish a non-actionable (rejected) call")

    from google.cloud import pubsub_v1

    topic = topic or settings.pubsub_topic
    publisher = pubsub_v1.PublisherClient()
    topic_path = publisher.topic_path(settings.gcp_project, topic)
    data = call.model_dump_json().encode("utf-8")
    future = publisher.publish(
        topic_path,
        data,
        foul_type=call.draft.foul_type.value,
        verdict=call.verdict.value,
    )
    return future.result()
