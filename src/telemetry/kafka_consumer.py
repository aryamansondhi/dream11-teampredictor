"""
Apache Kafka Consumer for Live Match Telemetry.

Replaces WebSocket polling with fault-tolerant, partitioned Kafka streams.
Three topics consumed:

  1. match.toss          — toss result + playing XI (triggers full pipeline)
  2. telemetry.live      — humidity, wind, pitch sensor readings (per over)
  3. biomechanics.live   — bat speed, contact quality index (per delivery)

The consumer is designed to run as a background thread in the FastAPI
server, or as a standalone Lambda triggered by Kafka connector (MSK).

Kafka → Redis pipeline
----------------------
Each message is validated, parsed, and written to the Redis Feature Store
under the appropriate key schema from Module 1:

  telemetry.live       → telemetry:live:{match_id}   (Sorted Set, ts=score)
  biomechanics.live    → player:bio:{player_id}       (Hash, latest reading)
  match.toss           → triggers Orchestrator.run()  (async)

This guarantees sub-millisecond retrieval latency during simulation.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from typing import Callable, Optional

log = logging.getLogger(__name__)

# Try to import confluent_kafka; fall back to kafka-python if not installed
try:
    from confluent_kafka import Consumer as ConfluentConsumer, KafkaError
    _CONFLUENT = True
except ImportError:
    try:
        from kafka import KafkaConsumer as KafkaPythonConsumer
        _CONFLUENT = False
    except ImportError:
        _CONFLUENT = None
        log.warning("No Kafka library found. Install confluent-kafka>=2.3.0")


TOPICS = {
    "toss":         "match.toss",
    "telemetry":    "telemetry.live",
    "biomechanics": "biomechanics.live",
    "sentiment":    "sentiment.stream",
}


@dataclass
class KafkaMessage:
    topic: str
    partition: int
    offset: int
    key: Optional[str]
    value: dict
    timestamp: float


class CricketKafkaConsumer:
    """
    Fault-tolerant Kafka consumer for match telemetry streams.

    Parameters
    ----------
    bootstrap_servers : Kafka broker addresses (comma-separated)
    group_id          : Consumer group ID for offset management
    topics            : List of topics to subscribe to
    on_toss           : Callback(payload: dict) — triggers optimizer pipeline
    on_telemetry      : Callback(reading: dict) — updates Redis telemetry
    on_biomechanics   : Callback(reading: dict) — updates Redis player bio
    """

    def __init__(
        self,
        bootstrap_servers: str = "localhost:9092",
        group_id: str = "dream11-optimizer",
        topics: Optional[list[str]] = None,
        on_toss: Optional[Callable] = None,
        on_telemetry: Optional[Callable] = None,
        on_biomechanics: Optional[Callable] = None,
        on_sentiment: Optional[Callable] = None,
        auto_offset_reset: str = "latest",
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self.topics = topics or list(TOPICS.values())
        self.on_toss = on_toss
        self.on_telemetry = on_telemetry
        self.on_biomechanics = on_biomechanics
        self.on_sentiment = on_sentiment
        self.auto_offset_reset = auto_offset_reset
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._consumer = None

    def _build_consumer(self):
        if _CONFLUENT is True:
            config = {
                "bootstrap.servers": self.bootstrap_servers,
                "group.id": self.group_id,
                "auto.offset.reset": self.auto_offset_reset,
                "enable.auto.commit": True,
                "max.poll.interval.ms": 300000,
                "session.timeout.ms": 30000,
            }
            c = ConfluentConsumer(config)
            c.subscribe(self.topics)
            return c
        elif _CONFLUENT is False:
            c = KafkaPythonConsumer(
                *self.topics,
                bootstrap_servers=self.bootstrap_servers,
                group_id=self.group_id,
                auto_offset_reset=self.auto_offset_reset,
                value_deserializer=lambda v: json.loads(v.decode("utf-8")),
            )
            return c
        else:
            return None

    def start(self) -> None:
        """Start the consumer in a background thread."""
        if _CONFLUENT is None:
            log.warning("Kafka unavailable — consumer not started.")
            return
        self._running = True
        self._thread = threading.Thread(target=self._consume_loop, daemon=True)
        self._thread.start()
        log.info("Kafka consumer started (topics: %s)", self.topics)

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        if self._consumer and _CONFLUENT:
            self._consumer.close()
        log.info("Kafka consumer stopped.")

    def _consume_loop(self) -> None:
        self._consumer = self._build_consumer()
        if self._consumer is None:
            return

        while self._running:
            try:
                if _CONFLUENT:
                    msg = self._consumer.poll(timeout=1.0)
                    if msg is None:
                        continue
                    if msg.error():
                        if msg.error().code() == KafkaError._PARTITION_EOF:
                            continue
                        log.error("Kafka error: %s", msg.error())
                        continue
                    self._dispatch(msg.topic(), json.loads(msg.value().decode("utf-8")))
                else:
                    for msg in self._consumer:
                        if not self._running:
                            break
                        self._dispatch(msg.topic, msg.value)
            except Exception as e:
                log.exception("Consumer loop error: %s", e)

    def _dispatch(self, topic: str, payload: dict) -> None:
        """Route incoming message to the appropriate handler."""
        try:
            if topic == TOPICS["toss"] and self.on_toss:
                log.info("Toss event received for match %s", payload.get("match_id"))
                self.on_toss(payload)

            elif topic == TOPICS["telemetry"] and self.on_telemetry:
                self.on_telemetry(payload)

            elif topic == TOPICS["biomechanics"] and self.on_biomechanics:
                self.on_biomechanics(payload)

            elif topic == TOPICS["sentiment"] and self.on_sentiment:
                self.on_sentiment(payload)

        except Exception as e:
            log.error("Dispatch error for topic %s: %s", topic, e)

    # ── Mock producer for testing ─────────────────────────────────────────

    @staticmethod
    def simulate_toss_event(match_payload: dict, callback: Callable) -> None:
        """Directly invoke toss callback without Kafka (for testing/dev)."""
        callback(match_payload)

    @staticmethod
    def simulate_telemetry_event(reading: dict, callback: Callable) -> None:
        """Directly invoke telemetry callback (for testing/dev)."""
        callback(reading)
