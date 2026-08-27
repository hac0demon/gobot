Based on the provided workspace structure, this is a high-performance AI Agent framework written in Go, implementing the **Model Context Protocol (MCP)** and a modular tool/skill system.

Here is the production-grade `AGENT.md` file designed to onboard any developer agent or human engineer into the project.

***

# AGENT.md: Gobot Developer Instructions

## 🤖 Project Overview
**Gobot** is a modular AI Agent framework built in Go. It is designed to act as an autonomous operator capable of interacting with the local system, the web, and external data sources via a structured Tool/Skill architecture and the Model Context Protocol (MCP).

The project follows a "Brain-Hands-Memory" architecture:
- **Brain:** Prompt management (`pkg/prompts`) and Context handling (`pkg/context`).
- **Hands:** A comprehensive tool registry (`pkg/tools`) and extensible skills (`pkg/skills`).
- **Memory:** Experience storage and injection (`pkg/experience`).

## 🛠 Tech Stack
- **Language:** Go (Golang)
- **Protocol:** MCP (Model Context Protocol)
- **Configuration:** Model-based config (`pkg/config`)
- **Prompts:** Markdown-based system prompts (`/prompts`)

## 🏗 Architecture Map

### Core Flow
`Main Entry (cmd/gobot)` $\rightarrow$ `Router` $\rightarrow$ `Context Manager` $\rightarrow$ `MCP Manager` $\rightarrow$ `Tool Registry` $\rightarrow$ `Execution` $\rightarrow$ `Experience Store`.

### Module Breakdown
| Package | Responsibility | Key Files |
| :--- | :--- | :--- |
| `cmd/gobot` | Application entry point and request routing. | `main.go`, `router.go` |
| `pkg/agent` | Core agent logic and high-privilege execution. | `dangerous.go` |
| `pkg/context` | Manages the state, session, and communication protocols. | `manager.go`, `protocol.go` |
| `pkg/mcp` | Implementation of Model Context Protocol for LLM interoperability. | `mcp.go`, `manager.go` |
| `pkg/tools` | The "Hands". Atomic functions for OS, Web, and File interaction. | `registry.go`, `terminal_tools.go` |
| `pkg/skills` | Higher-level compositions of tools to achieve complex goals. | `skill.go`, `loader.go` |
| `pkg/experience` | Long-term memory; stores and injects past interactions. | `store.go`, `injector.go` |
| `pkg/prompts` | Logic for loading system instructions from `/prompts`. | `loader.go` |

## 🚀 Development Workflow

### Build & Run
```bash
# Install dependencies
go mod tidy

# Run the agent locally
go run cmd/gobot/main.go

# Build the binary
go build -o gobot ./cmd/gobot
```

### Testing
```bash
# Run all tests in the workspace
go test ./...

# Run specific package tests (e.g., tools)
go test ./pkg/tools/...
```

## 📏 Key Conventions & Guidelines

### 1. Tool Implementation
When adding a new tool in `pkg/tools`:
- Implement the `Tool` interface defined in `pkg/tools/tool.go`.
- Register the tool in `pkg/tools/registry.go`.
- Ensure tools are atomic; complex logic should be moved to `pkg/skills`.

### 2. Prompt Management
- **Do not hardcode prompts** in Go files.
- All system instructions must reside in the `/prompts` directory as `.md` files.
- Use `pkg/prompts/loader.go` to fetch these at runtime.

### 3. Safety & "Dangerous" Operations
- Code that interacts with the shell, deletes files, or modifies system state must be isolated within `pkg/agent/dangerous.go` or specific tool categories (e.g., `sys_tools.go`).
- Always implement validation checks before executing terminal commands.

### 4. Context & State
- Use `pkg/context` to pass state between the router and the tools.
- Avoid global variables; prefer dependency injection via the `manager.go` patterns.

## 📂 Directory Reference for Agents
- **Adding a new capability?** $\rightarrow$ `pkg/tools/` (Atomic) or `pkg/skills/` (Composite).
- **Changing agent behavior?** $\rightarrow$ `/prompts/default_system.md`.
- **Modifying how the LLM sees data?** $\rightarrow$ `pkg/mcp/` or `pkg/context/`.
- **Improving memory/learning?** $\rightarrow$ `pkg/experience/`.

## ⚠️ Critical Warnings
- **Terminal Access:** The agent has access to `terminal_tools.go`. Be extremely cautious when modifying the execution pipeline to prevent accidental recursive loops or destructive commands.
- **MCP Compliance:** Ensure any changes to `pkg/mcp` maintain compatibility with the Model Context Protocol specification.

- **Fixing Import/Type Errors**: When types are moved to `pkg/agent/types.go`, import `"gobot/pkg/agent"` in the target file and prefix types as `agent.Type` (e.g., `agent.Message`, `agent.ToolCall`).
