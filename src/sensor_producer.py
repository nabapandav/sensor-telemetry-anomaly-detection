
import json
import random
import time
from datetime import datetime, timezone

from kafka import KafkaProducer

KAFKA_SERVER = "localhost:9092"
TOPIC = "sensor-telemetry"

producer = KafkaProducer(
    bootstrap_servers=KAFKA_SERVER,
    value_serializer=lambda value: json.dumps(value).encode("utf-8"),
)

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

        producer.send(TOPIC, value=reading)
        producer.flush()

        print(json.dumps(reading))
        time.sleep(1)

except KeyboardInterrupt:
    print("\nStopping sensor producer...")

finally:
    producer.close()
    print("Producer closed.")
