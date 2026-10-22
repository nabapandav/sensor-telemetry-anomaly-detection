

import json
import random
import time
from datetime import datetime, timezone

from kafka import KafkaProducer
from kafka.errors import KafkaError

KAFKA_SERVER = "localhost:9092"
TOPIC = "sensor-telemetry"

producer = KafkaProducer(
    bootstrap_servers=KAFKA_SERVER,
    value_serializer=lambda value: json.dumps(value).encode("utf-8"),
    acks="all",
    retries=5,
    request_timeout_ms=30000,
)

def on_send_success(record_metadata):
    print(
        f"Delivered to {record_metadata.topic}, "
        f"partition={record_metadata.partition}, "
        f"offset={record_metadata.offset}"
    )

def on_send_error(exception):
    print(f"Kafka delivery failed: {exception}")

print("Sensor producer started. Sending readings to Kafka...")
print("Press Ctrl+C to stop.")

try:
    while True:
        reading = {
            "sensor_id": f"S{random.randint(1, 5):03d}",
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "temperature": round(random.uniform(24.0, 35.0), 2),
            "vibration": round(random.uniform(0.05, 1.20), 3),
        }

        future = producer.send(TOPIC, value=reading)
        future.add_callback(on_send_success)
        future.add_errback(on_send_error)

        print(f"Queued: {json.dumps(reading)}")
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping sensor producer...")

finally:
    try:
        producer.flush(timeout=30)
    except KafkaError as exc:
        print(f"Error while flushing messages: {exc}")
    finally:
        producer.close()
        print("Producer closed.")
