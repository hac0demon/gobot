# AGENTS.md: Operational Guide for AI Agents

This document provides specialized instructions for AI agents operating within the **Gobot** repository. It focuses on operational logic, architectural patterns, and safety protocols rather than human development workflows.

## 🤖 Agentic Architecture
Gobot is built on a **Brain-Hands-Memory** paradigm. When performing tasks, understand the following components:

- **The Brain (`pkg/context`, `pkg/prompts`):** Manages the agent's state, session history, and system instructions.
- **The Hands (`pkg/tools`, `pkg/skills`):** 
    - **Tools:** Atomic, low-level operations (e.g., `terminal_tools.go`, `file_tools.go`).
    - **Skills:** High-level, multi-step compositions of tools designed for complex goals.
- **The Memory (`pkg/experience`):** A persistent layer that stores and injects past interactions to provide continuity.

## 🛠 Operational Capabilities
Agents can interact with the system through several specialized tool categories:
- **System/OS:** File manipulation, directory traversal, and process management.
- **Terminal:** Execution of shell commands (use with caution).
- **Web:** Fetching and parsing remote content.
- **MCP (Model Context Protocol):** Standardized interface for interacting with external data and tools.

## ⚠️ Safety & Execution Protocols

### 1. High-Privilege Operations
Operations involving `pkg/agent/dangerous.go` or `terminal_tools.go` are considered high-risk. 
- **Verification:** Always verify the current working directory and file paths before executing destructive commands (e.g., `rm`, `mv`).
- **Scope:** Prefer using specific file tools over generic terminal commands to maintain structured state.

### 2. Command Execution
When using terminal tools:
- Use absolute paths or verify relative paths against the project root.
- Avoid complex shell pipes in a single call; break them into discrete steps if the task is complex.

## 🧠 Context & Memory Management
- **Context Awareness:** Always check the current `pkg/context` state before initiating a new task to avoid redundant operations.
- **Memory Injection:** Be aware that past experiences from `pkg/experience` may be injected into your prompt. Use this to avoid repeating previous mistakes or to leverage successful patterns.

## 📂 Key Directory Reference for Operations
| Task | Target Package/Directory |
| :--- | :--- |
| **Execute Shell Commands** | `pkg/tools/terminal_tools.go` |
| **Manage File Systems** | `pkg/tools/file_tools.go` |
| **Inspect Agent State** | `pkg/context/` |
| **Access System Prompts** | `/prompts/` |
| **Check Tool Registry** | `pkg/tools/registry.go` |

## 🚀 Task Execution Workflow
1. **Analyze:** Review the user request and current context.
2. **Plan:** Determine if the task requires an atomic **Tool** or a composite **Skill**.
3. **Verify:** Check file existence and permissions using `file_tools`.
4. **Execute:** Perform the action via the appropriate tool.
5. **Observe:** Evaluate the result and update the context/memory if necessary.