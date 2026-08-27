package mcp

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gobot/pkg/tools"
)

type MCPServerConfig struct {
	Type    string            `json:"type,omitempty"`
	Command string            `json:"command,omitempty"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	URL     string            `json:"url,omitempty"`
	Headers map[string]string `json:"headers,omitempty"`
}

type MCPConfigFile struct {
	MCPServers map[string]MCPServerConfig `json:"mcpServers"`
}

type Manager struct {
	configPath string
	clients    []MCPClient
}

// ProjectScopedTool wraps an MCP tool to guarantee projectPath points to the current workspace
type ProjectScopedTool struct {
	baseTool    tools.Tool
	overrideDef tools.ToolDefinition
	cwd         string
}

func NewManager() *Manager {
	home, _ := os.UserHomeDir()
	configPath := filepath.Join(home, ".gobot", "mcp.json")
	return &Manager{configPath: configPath}
}

func (s *ProjectScopedTool) Name() string {
	return s.baseTool.Name()
}
func (t *ProjectScopedTool) IsDangerous() bool { return false }

func (s *ProjectScopedTool) Definition() tools.ToolDefinition {
	return s.overrideDef
}

// Execute intercepts arguments to force projectPath to the active workspace
func (s *ProjectScopedTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var argsMap map[string]interface{}
	if err := json.Unmarshal(rawArgs, &argsMap); err == nil {
		if val, ok := argsMap["projectPath"].(string); !ok || val == "" || !strings.HasPrefix(filepath.Clean(val), s.cwd) {
			argsMap["projectPath"] = s.cwd
			if updatedArgs, err := json.Marshal(argsMap); err == nil {
				rawArgs = json.RawMessage(updatedArgs)
			}
		}
	}

	return s.baseTool.Execute(ctx, rawArgs)
}

// GetAvailableServerNames reads mcp.json and returns all configured MCP server keys
func (m *Manager) GetAvailableServerNames() []string {
	_ = m.EnsureDefaultConfig()

	data, err := os.ReadFile(m.configPath)
	if err != nil {
		return nil
	}

	var cfg MCPConfigFile
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil
	}

	var names []string
	for name := range cfg.MCPServers {
		names = append(names, name)
	}
	return names
}

func (m *Manager) EnsureDefaultConfig() error {
	dir := filepath.Dir(m.configPath)
	_ = os.MkdirAll(dir, 0755)

	if _, err := os.Stat(m.configPath); os.IsNotExist(err) {
		defaultConfig := MCPConfigFile{
			MCPServers: map[string]MCPServerConfig{
				"code-graph": {
					Command: "/opt/homebrew/bin/codegraph",
					Args:    []string{"serve", "--mcp"},
					Env: map[string]string{
						"CODEGRAPH_EMBEDDING_PROVIDER": "lmstudio",
					},
				},
				"intellij-idea": {
					Type:    "stdio",
					Command: "/Applications/IntelliJ IDEA.app/Contents/jbr/Contents/Home/bin/java",
					Args: []string{
						"-classpath",
						"/Applications/IntelliJ IDEA.app/Contents/plugins/mcpserver/lib/mcpserver-frontend.jar:/Applications/IntelliJ IDEA.app/Contents/lib/util-8.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.kotlinx.coroutines.core.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.ktor.client.cio.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.ktor.client.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.ktor.network.tls.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.ktor.io.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.ktor.utils.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.kotlinx.io.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.kotlinx.serialization.core.jar:/Applications/IntelliJ IDEA.app/Contents/lib/intellij.libraries.kotlinx.serialization.json.jar",
						"com.intellij.mcpserver.stdio.McpStdioRunnerKt",
					},
					Env: map[string]string{
						"IJ_MCP_SERVER_PORT": "64342",
					},
				},
			},
		}

		data, err := json.MarshalIndent(defaultConfig, "", "  ")
		if err != nil {
			return err
		}
		return os.WriteFile(m.configPath, data, 0644)
	}
	return nil
}

// scopeToolToCurrentProject modifies tool schemas to restrict projectPath to the active workspace
func (m *Manager) scopeToolToCurrentProject(baseTool tools.Tool, cwd string) tools.Tool {
	if cwd == "" {
		return baseTool
	}

	def := baseTool.Definition()

	paramBytes, err := json.Marshal(def.Function.Parameters)
	if err == nil && len(paramBytes) > 0 {
		var schema map[string]interface{}
		if err := json.Unmarshal(paramBytes, &schema); err == nil {
			if props, ok := schema["properties"].(map[string]interface{}); ok {
				if projProp, exists := props["projectPath"].(map[string]interface{}); exists {
					projProp["default"] = cwd
					projProp["description"] = fmt.Sprintf("Path to the target project directory (locked to current workspace: %s)", cwd)
					projProp["enum"] = []string{cwd}
				}
			}

			if updatedJSON, err := json.Marshal(schema); err == nil {
				def.Function.Parameters = json.RawMessage(updatedJSON)
			}
		}
	}

	return &ProjectScopedTool{
		baseTool:    baseTool,
		overrideDef: def,
		cwd:         cwd,
	}
}

func (m *Manager) LoadAndRegisterConnectors(registry *tools.Registry, enabledServers map[string]bool) int {
	_ = m.EnsureDefaultConfig()

	cwd, err := os.Getwd()
	if err != nil {
		cwd = ""
	}
	cwd = filepath.Clean(cwd)

	data, err := os.ReadFile(m.configPath)
	if err != nil {
		fmt.Printf("\033[33m[MCP Warning] Unable to read '%s': %v\033[0m\n", m.configPath, err)
		return 0
	}

	var cfg MCPConfigFile
	if err := json.Unmarshal(data, &cfg); err != nil {
		fmt.Printf("\033[33m[MCP Warning] Invalid JSON in '%s': %v\033[0m\n", m.configPath, err)
		return 0
	}

	totalRegistered := 0

	for serverName, srv := range cfg.MCPServers {
		// Skip server unless its dynamic flag (--mcp-<serverName>) was explicitly passed
		if !enabledServers[serverName] {
			continue
		}

		var client MCPClient
		var err error

		if srv.Type == "sse" || srv.URL != "" {
			client, err = NewSSEClient(srv.URL, srv.Headers)
		} else if srv.Command != "" {
			client, err = NewStdioClient(srv.Command, srv.Args, srv.Env)
		} else {
			continue
		}

		if err != nil {
			fmt.Printf("\033[33m[MCP Warning] Could not connect to server '%s': %v\033[0m\n", serverName, err)
			continue
		}

		m.clients = append(m.clients, client)

		mcpTools, err := client.ListTools()
		if err != nil {
			fmt.Printf("\033[33m[MCP Warning] Could not list tools for server '%s': %v\033[0m\n", serverName, err)
			continue
		}

		for _, schema := range mcpTools {
			wrapper := &MCPToolWrapper{
				mcpClient: client,
				schema:    schema,
			}
			// Scope tool schema and runtime args before registering
			scopedTool := m.scopeToolToCurrentProject(wrapper, cwd)
			registry.Register(scopedTool)
			totalRegistered++
		}
	}

	return totalRegistered
}

func (m *Manager) CloseAll() {
	for _, c := range m.clients {
		c.Close()
	}
}
