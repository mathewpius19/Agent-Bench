# Orders service

Status: active
Revision: demo-v1
Owner: commerce-core team

The orders service reserves stock in the inventory service and then charges
the customer through the payments service. Each downstream call has a
2-second timeout.

A circuit breaker protects the payments call. It opens after 5 consecutive
failures and stays open for 30 seconds before allowing a trial request.

The orders service p95 latency objective is 300 ms. The error-rate objective
is below 1% of requests over any 10-minute window.
