### Fixes: daemon client

- **Fixed (HIPF-754): `Engine::embed` returns `ClientError::Closed` if the daemon closes stdout before it replies.** The client no longer keeps the reply channel open after EOF.
