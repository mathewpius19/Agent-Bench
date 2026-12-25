# Kafka consumer processing guide

Status: active
Revision: demo-v1

Order events are consumed with at-least-once delivery. Consumers commit the
offset only after a record has been fully processed.

If a consumer crashes after processing a record but before committing the
offset, the record is redelivered after the consumer group rebalances, and it
is processed a second time. Handlers must therefore be idempotent.

Every event carries an event_id. Consumers record processed event IDs in the
dedupe table and skip any event_id already present. Dedupe entries are kept
for 7 days.

The consumer max.poll.interval.ms is 300000 (five minutes). A handler that
blocks longer than this is removed from the group and its partitions are
reassigned.
