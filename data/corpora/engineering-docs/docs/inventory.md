# Synthetic inventory service fixture

Status: active
Revision: demo-v1

The inventory service permits three total attempts for retryable reads.
Writes require an idempotency key before retries are allowed.
