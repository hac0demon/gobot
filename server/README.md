# Local server compatibility notes

Anthropic responses preserve local model reasoning in `thinking` content blocks.
These blocks are unsigned: the server does not generate Anthropic provider
signatures, and clients that require signed extended-thinking blocks may reject
them. The server does not fabricate a signature to imply provider validation.
