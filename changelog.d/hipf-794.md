### Fixes: G12 engine loop

- **Fixed: cancellation during the final speculative advance.** The engine cancels the request instead of reporting normal completion when the advance stops before it attests the state.
