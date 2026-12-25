# Orders triage runbook

Status: active
Revision: demo-v1

When the orders error rate is above 5%, check the payments service first.
If payments p95 latency is above 800 ms, the most likely cause is payments
degradation: orders calls are timing out at the 2-second limit and the
payments circuit breaker is opening.

If payments is healthy but inventory error rate is above 2%, the most likely
cause is failed stock reservations in the inventory service.

Do not restart the orders service as a first response. Restarting does not
clear a downstream dependency failure.
