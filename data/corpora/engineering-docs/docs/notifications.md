# Notifications service

Status: active
Revision: demo-v1

The notifications service sends order emails and SMS messages. Failed sends
are retried with exponential backoff of 1, 2, 4 and 8 seconds, for a maximum
of 5 total attempts. After the fifth failed attempt the message is moved to
the notifications dead-letter queue.

The SMS provider enforces a rate limit of 50 messages per second. Messages
above the limit are queued, not dropped.
