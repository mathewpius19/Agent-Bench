# Synthetic inventory service fixture

Revision: demo-v1

The inventory service permits three total attempts for retryable reads.
Writes require an idempotency key before retries are allowed.
