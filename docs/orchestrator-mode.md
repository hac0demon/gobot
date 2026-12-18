# Orchestrator mode

Orchestrator mode is Gobot's Fusion runtime in an explicit first-class form: the
main loop plans, inspects, and delegates through `fusion_delegate`, while
workers own independent history and cannot delegate further. Fusion remains
opt-in; enabling it requires configured providers.

## Enabling

| Surface | How |
| --- | --- |
| Interactive | `--orchestrator` at startup, `GOBOT_ORCHESTRATOR=1`, or `/fusion on` / `/orchestrator on` |
| Headless | `gobot exec --fusion` or `gobot exec --orchestrator`, or `GOBOT_ORCHESTRATOR=1` |
| Status | `/fusion status` or its alias `/orchestrator status` |

`--orchestrator` and `GOBOT_ORCHESTRATOR` fail closed when Fusion providers are
not configured; they do not silently fall back to the ordinary loop. `/fusion`
commands are safe-point queued like other prompt commands.

## Providers

| Provider | Required | Optional |
| --- | --- | --- |
| HTTP orchestrator | `GOBOT_FUSION_ORCHESTRATOR_ENDPOINT`, `_MODEL`, `_CONTEXT_LENGTH` | `_API_KEY`, `_DIALECT` |
| ACP orchestrator | `GOBOT_FUSION_ORCHESTRATOR_ACP_COMMAND` | `_ACP_ARGS` (JSON array), `_DIALECT` unused |
| Worker | `GOBOT_FUSION_WORKER_ENDPOINT`, `_MODEL`, `_CONTEXT_LENGTH` | `_API_KEY`, `_DIALECT` |

`_DIALECT` is `openai` (default) or `anthropic`, resolved independently for
each role. Configure either the HTTP orchestrator or the ACP command, not both.
Workers run serially because the local MLX worker is serialized; worker approvals
fail closed and the selected security mode applies to workers.

An orchestrator may inspect and delegate. Unknown tools, MCP tools, `ask_user`,
`experience`, handoff, and delegation tools stay denied until reviewed in
`pkg/agent/fusion.go`.

Headless delegation cannot answer a human prompt, so `exec --fusion|--orchestrator`
installs a narrow approval policy: Gobot's internal `fusion_delegate` dispatch is
allowed once, and every other dangerous operation still fails closed. Worker
tool calls keep their own security guard.

## Delegated agents run under ai-jail

External agents Gobot launches (ACP handoff, `/claude`, `/claude-plan`, the
plan-loop fallback, and the Fusion ACP orchestrator) are wrapped by
[ai-jail](https://aijail.io/) by default. Gobot's own tools and shell sandbox are
unchanged.

Default `models.json` block:

```json
"agent_sandbox": {
  "enabled": true,
  "command": "ai-jail",
  "args": ["--exec", "--network", "--"]
}
```

| Variable | Effect |
| --- | --- |
| `GOBOT_AGENT_SANDBOX=0\|1` | Explicitly disable or enable the wrapper; any other value fails |
| `GOBOT_AGENT_SANDBOX_COMMAND` | Replace the launcher |
| `GOBOT_AGENT_SANDBOX_ARGS` | JSON string array replacing launcher arguments |

`--exec` avoids a nested PTY and status bar. `--network` keeps the delegated
agent's model API reachable because ai-jail's network posture is off by default;
tighten it by replacing the args, for example
`'["--exec","--allow-host","api.anthropic.com","--"]'` (ai-jail refuses
`--network` together with `--allow-host`). The final `--` keeps an agent flag
such as `-p` from being parsed by ai-jail.

When the launcher is absent from `PATH`, Gobot falls back to the unwrapped
command rather than failing delegation; startup and `/status` report which
posture is active. The first ai-jail run for an unknown command may use
restricted defaults and save nothing; run `ai-jail configure <harness>` once
if the delegated agent needs saved access.
