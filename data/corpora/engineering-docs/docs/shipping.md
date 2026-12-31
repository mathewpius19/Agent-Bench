# Shipping service

Status: active
Revision: demo-v1

The shipping service calls the carrier API with a 5-second timeout. Label
generation is retried for a maximum of 3 total attempts.

Orders confirmed before 14:00 UTC are dispatched the same day. Orders
confirmed after the cutoff are dispatched the next business day.
